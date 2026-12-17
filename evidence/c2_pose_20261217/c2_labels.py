"""Quality-screened double-sided targets. CPU only. No network or optimizer."""
from c2_common import *
import c1bank as bank
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json, math, multiprocessing

def safe(test, ref, stay, final):
    # C1 identity guards plus a separate, strict check against doing nothing extra.
    if bank.risk(test,ref,stay,final): return False
    if any(x>y+.01 for x,y in zip(test.quality,stay.quality)):return False
    if (test.deep>stay.deep+.01).any():return False
    for k in ('pp','ll','angle'):
        cutoff=0. if k=='angle' else .6
        if any(v>cutoff and v>stay.ev[k].get(j,0.)+.01 for j,v in test.ev[k].items()):return False
    return True

def improved(t,old):
    return any(x<y-.001 for x,y in zip(t.quality,old.quality))

def verified_move(c,q,v,h):
    mid=bank.advance(c,q,v,h/2)
    end=bank.advance(c,q,v,h)
    if bank.state_error(bank.advance(c,mid,v,h/2),end)>=.0005:raise ArithmeticError('split')
    return end,bank.measure(c,end),bank.measure(c,mid)

def allocation(c,z,v,h,ref):
    """A new action may use an axis other than the disturbed one.
    Steepest descent in a dimensionless chart, projected step as the objective.
    Only for a newly worsened PL overlap; validate exact atoms after re-execution.
    """
    t=ref.prot_atom_pos;l=ref.lig_atom_pos
    gradvars=[torch.zeros_like(x,requires_grad=True) for x in v]
    unit=(.08,math.radians(2),math.radians(4),.02,math.radians(.5),math.radians(4))
    def action(d):
        return tuple(x+dx*(u/.05) for x,dx,u in zip(v,d,unit))
    a=bank.advance(c,z,action(gradvars),h)
    def gap(p,l):
        return (c.radii-1.-torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')).relu()
    over=(gap(a.prot_atom_pos,a.lig_atom_pos)-gap(t,l)).relu()
    if over.max().item()<.002:return
    score=over.square().sum()+over.max().square()
    grads=torch.autograd.grad(score,gradvars,allow_unused=True)
    masks=[torch.ones_like(c.masks['rot']), c.masks['rot'], c.masks['tor'],
        c.masks['frame']&(c.weights['target_res_frame_loss_weight']>0),
        c.masks['frame']&(c.weights['target_res_frame_loss_weight']>0),
        c.masks['chi']&(c.weights['target_chi_loss_weight']>0)]
    raw=[];ranked=[]
    for j,(d,mask) in enumerate(zip(grads,masks)):
        d=torch.zeros_like(v[j]) if d is None else d.detach()
        if not torch.isfinite(d).all():raise ArithmeticError('Jacobian')
        raw.append(torch.zeros_like(d))
        for n in mask.nonzero().flatten().tolist():
            mag=float(d[n].norm())
            if mag>1.e-7:ranked.append((mag,j,n))
    if not ranked:return
    ranked.sort(reverse=True)
    # Sparse joint support. Leave all unselected actions exactly as on the expert.
    for val,j,n in ranked[:6]:
        if val>=ranked[0][0]*.05:raw[j][n]=-grads[j][n]/ranked[0][0]
    for alpha in (1.,.35,.1):
        yield action([x*alpha for x in raw])

def decide(c,anchor,v,h,z,old,final,k,ref):
    right,r,m=ref
    ctrl=bank.advance(c,z,v,h);u=bank.measure(c,ctrl)
    half=bank.measure(c,bank.advance(c,z,v,h/2))
    def attempt(a,origin):
        q,end,mid=verified_move(c,z,a,h)
        if not safe(end,r,u,final) or not safe(mid,m,half,final):return
        if not improved(end,u):return
        err=bank.state_error(q,right)
        if k==19:
            if err>=.0005:return
        elif err>min(.5,bank.state_error(ctrl,right)+.01):return
        return tuple(w.detach() for w in a),dict(kind=origin,change=[x-y for x,y in zip(u.quality,end.quality)],err=err)
    # A safe side need not be driven back to the teacher.
    hold=(k!=19 and bank.state_error(ctrl,right)<=.50 and safe(u,r,r,final) and safe(half,m,m,final))
    if hold:return v,dict(kind='keep')
    best=attempt(old,'return')
    if best:return best
    if k not in (0,19) and float((u.deep-r.deep).max())>.002:
        for candidate in allocation(c,z,v,h,right):
            good=attempt(candidate,'redistribute')
            if good:return good
    return None,dict(kind='reject')

def build(p):
    assert not torch.cuda.is_initialized()
    dst=DEST/f'group_{p:02d}.pt';log=DEST/f'group_{p:02d}.json'
    hashes={n:v for n,v in code().items() if n in ['c2_common.py','c2_labels.py']}
    b=plan()['bank'][p]
    if log.exists():
        a=read(log);assert a['code']==hashes and a['sha']==sha(dst) and a['input']==b['sha']
        return a
    i,s=db.pairs()[p];c=bank.case(i,s)
    assert sha(Path(b['file']))==b['sha']
    data=rt.load_st(Path(b['file']))
    c.path=data['path'];c.contacts=data['geometry']['contacts']
    assert (c.uid,c.build,c.goal_id,c.old['initial'])==tuple(c.path[k] for k in ['uid','build','goal','source'])
    final=bank.measure(c,c.path['nodes'][-1]);updates={};logrows=[]
    for key,item in data['examples'].items():
        k=int(key.split('_')[-1]);h=.025 if k==0 else .05
        v=db.field(c.path['v'],k);anchor=bank.advance(c,c.path['nodes'][k],v,.05-h)
        right=c.path['nodes'][k+1]
        refs=right,bank.measure(c,right),bank.measure(c,bank.advance(c,anchor,v,h/2))
        answers=[decide(c,anchor,v,h,z,old,final,k,refs) for z,old in item['sides']]
        row=dict(key=key,old=item['axes'],sides=[d for _,d in answers],accepted=False)
        logrows.append(row)
        if any(a is None for a,_ in answers):continue
        one,two=[a for a,_ in answers];axes=[]
        for j,(x,y) in enumerate(zip(one,two)):
            for idx in range(len(x)):
                if (x[idx]-y[idx]).abs().max()>1.e-6:axes.append((j,idx))
        if not axes:continue
        row.update(accepted=True,new=axes,cross_axis=bool(set(axes)-set(map(tuple,item['axes']))))
        updates[key]=dict(axes=axes,targets=(one,two))
    digest=commit(dst,updates)
    out=dict(p=p,uid=c.uid,build=c.build,input=b['sha'],sha=digest,code=hashes,rows=logrows)
    frozen(log,out)
    print(c.tag,len(updates),len(logrows),flush=True)
    return out

def main():
    with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('fork')) as pool:
        allrows=list(pool.map(build,range(18)))
    rows=[r for a in allrows for r in a['rows']]
    kept=[r for r in rows if r['accepted']]
    assert len(rows)==len(set(r['key'] for r in rows))==714
    assert all(any(t['kind'] in ('return','redistribute') for t in r['sides']) for r in kept)
    changes=[m for r in kept for a in r['sides'] for m in a.get('change',[])]
    report=dict(before=len(rows),retained=len(kept),groups_replaced_by_clean=720-len(kept),
        cross_axis=sum(q['cross_axis'] for q in kept),sides=Counter(t['kind'] for r in kept for t in r['sides']),
        modified_both=sum(all(s['kind']!='keep' for s in r['sides']) for r in kept),
        joint=sum(len(set(x[0] for x in r['new']))>1 for r in kept),
        worst_component_increase=max(0.,-min(changes)),active=[r['key'] for r in kept],
        files=[a['sha'] for a in allrows],source=L.PLAN,code=allrows[0]['code'],updates=0)
    assert report['worst_component_increase']<=.010001
    frozen(DEST/'filtered.json',report)
    print({k:v for k,v in report.items() if k not in ['files','active','code']})

if __name__=='__main__':main()
