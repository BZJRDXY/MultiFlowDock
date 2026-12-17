"""Read actual global gradients and checkpoint changes without a network forward or optimizer step."""
import math, sys
from collections import Counter, defaultdict
from c2_common import sha, torch, OUT, DEST, read, frozen, db, rt
from c2_freeze import contract
from dsal_io import PARENT_MODEL


def labels(k):
    parts=k.split('.')
    out=['all']
    if parts[0]=='backbone':
        out.append('backbone')
        if parts[1]=='blocks':
            layer=f'L{int(parts[2])+1:02d}'
            out.extend((layer,layer+'.'+parts[3],'blocks.'+parts[3]))
        else:out.append('backbone.'+parts[1])
    elif parts[0].endswith('_head'):
        out.extend(('heads',parts[0],'.'.join(parts[:2])))
    else:out.extend(('inputs','inputs.'+parts[0]))
    return out


def unpack(c,total,steps):
    def ratio(a,b):return a/b if b else None
    return dict(n=c['n'],start=math.sqrt(c['start2']),end=math.sqrt(c['end2']),net=math.sqrt(c['net2']),
                from_parent=math.sqrt(c['from2']),relative=ratio(math.sqrt(c['from2']),math.sqrt(c['parent2'])),
                moved=c['moved'],after_decay=math.sqrt(c['adjusted2']),grad_norm_rms=math.sqrt(c['gsq']/steps),
                energy=ratio(c['gsq'],total),grad_rms=math.sqrt(c['gsq']/steps/max(c['n'],1)),
                dot_to_parent=ratio(c['dot'],math.sqrt(c['net2']*c['parent2'])))


def readck(d,ep):
    file=d/f'epoch{ep:02d}.pt';meta=read(file.with_suffix('.json'))
    assert meta['sha']==sha(file) and meta['plan']==sha(DEST/'full50.json') and meta['step']==ep*12
    saved=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
    assert saved['steps']==ep*12 and saved['epoch']==ep and saved['signature']==meta['signature']
    assert saved['signature']['model']==rt.checksum(saved['model'])
    assert saved['signature']['optimizer']==rt.checksum(saved['optimizer'])
    assert saved['parent']==db.CKHASH and saved['decoder']==db.DEC and saved['plan']==meta['plan']
    assert saved['next']==(contract()['batches'][ep*12] if ep<50 else None)
    return saved


def interval(root,ep,params,init,old,new):
    s0=(ep-5)*12;s1=ep*12;n=s1-s0
    rows=[read(root/f'fit/steps/{j:04d}.json') for j in range(s0+1,s1+1)]
    cfg=new['optimizer']['param_groups'][0];ids=cfg['params']
    assert ids==list(range(len(params))) and cfg['lr']==1e-5
    assert len(new['optimizer']['state'])==794 and set(old['optimizer']['state'])==set(new['optimizer']['state'])
    acc=defaultdict(Counter);tensors={};grad=Counter();active=Counter();maxerr=0.
    for idx,row in enumerate(rows,s0):
        assert row['step']==idx+1 and row['optimizer']==385676+idx and row['lr']==cfg['lr'] and row['seen']==6*(idx+1)
        assert [r['slot'] for r in row['rows']]==contract()['batches'][idx]
        for item in row['rows']:
            bind=contract()['sources'][item['slot']['p']]
            assert all(item[k]==bind[k] for k in ('uid','build','seed','i'))
        each={int(k):v*v for k,v in row['grad_postclip'].items()}
        grad.update(each);active.update(each.keys())
        clip=min(1.,1./(row['preclip']+1e-6))
        maxerr=max(maxerr,abs(sum(each.values())-(row['preclip']*clip)**2))
        for key,value in row['heads_preclip'].items():
            g=sum(v for j,v in each.items() if params[j]['name'].startswith(key+'_head.'))
            maxerr=max(maxerr,abs(g-(value*clip)**2))
        for key,value in row['rotation_postclip'].items():
            g=sum(v for j,v in each.items() if params[j]['name'].startswith('lig_rotation_head.'+key+'.'))
            maxerr=max(maxerr,abs(g-value**2))
    assert maxerr<1e-4,maxerr
    for j,info in enumerate(params):
        key=info['name'];a,b,c=[ck['model'][key].double() for ck in (init,old,new)]
        assert list(a.shape)==info['shape'] and a.shape==b.shape==c.shape and torch.isfinite(c).all()
        state=new['optimizer']['state'].get(j)
        if state:
            assert int(state['step'])==385675+s1 and active[j]==n
            assert state['exp_avg'].shape==state['exp_avg_sq'].shape==a.shape and info['trainable']
            assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
        else:assert torch.equal(a,c) and not active[j]
        diff=c-b;pure_decay=(1-cfg['lr']*cfg['weight_decay'])**active[j]
        t=Counter(n=a.numel(),start2=float(b.square().sum()),end2=float(c.square().sum()),parent2=float(a.square().sum()),
                  net2=float(diff.square().sum()),from2=float((c-a).square().sum()),gsq=grad[j],moved=int((c!=b).sum()),
                  adjusted2=float((c-b*pure_decay).square().sum()),dot=float((diff*a).sum()))
        tensors[key]=dict(active=active[j],trainable=info['trainable'],**unpack(t,sum(grad.values()),n))
        for name in labels(key):acc[name].update(t)
    assert acc['all']['n']==73441713
    groups={key:unpack(v,acc['all']['gsq'],n) for key,v in acc.items()}
    stats=dict(start=s0,end=s1,epoch=ep,groups=groups,check=maxerr,clipped=sum(x['preclip']>1 for x in rows),
               source=new['signature'],script=sha(__file__))
    frozen(root/f'tracking/tensors_{ep:02d}.json',tensors)
    frozen(root/f'tracking/modules_{ep:02d}.json',stats)
    print(ep,round(groups['all']['from_parent'],6),round(groups['backbone']['energy'],5),round(groups['lig_rotation_head']['energy'],5),maxerr)


def main():
    name=sys.argv[1];root=OUT/name;d=root/'fit'
    assert name.startswith('job') and name[3:].isdigit() and not torch.cuda.is_available()
    assert sha(db.CKPT)==db.CKHASH and read(d/'verified_first.json')['after']==385676
    init=torch.load(db.CKPT,map_location='cpu',weights_only=False,mmap=True)
    assert rt.checksum(init['model'])==PARENT_MODEL and init['global_step']==302020
    params=read(d/'parameters.json');names=[r['name'] for r in params]
    assert [k for k in init['model'] if k in set(names)]==names
    for ep in range(5,51,5):
        dst=root/f'tracking/modules_{ep:02d}.json'
        if dst.exists():
            assert read(dst)['script']==sha(__file__);continue
        if not (d/f'epoch{ep:02d}.json').exists():break
        interval(root,ep,params,init,init if ep==5 else readck(d,ep-5),readck(d,ep))


if __name__=='__main__':main()
