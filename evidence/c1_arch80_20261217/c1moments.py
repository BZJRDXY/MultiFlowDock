"""Per-tensor AdamW interval observations, outside of the training process."""
from c1core import *
import c1model as model
import fcntl,math,subprocess,traceback
from collections import Counter,defaultdict
from functools import lru_cache


def group_names(name):
    p=name.split('.');out=['all']
    if name.startswith('backbone.blocks.'):
        layer=int(p[2])+1
        out+=['backbone',f'L{layer:02d}',f'block.{p[3]}',f'L{layer:02d}.{p[3]}']
    elif p[0]=='backbone':out+=['backbone','other_backbone.'+p[1]]
    elif p[0]=='joint':
        out+=['joint','joint.'+p[1]]
        if p[1]=='rounds':out+=['.'.join(p[:3]),'.'.join(p[:4])]
        if p[1] in ('readout','cost'):out+=['.'.join(p[:3])]
    elif p[0].endswith('_head'):
        out+=['heads',p[0],'.'.join(p[:2])]
    else:out+=['inputs','inputs.'+p[0]]
    return out


def ratio(a,b):return a/b if b else None
def root(x):return math.sqrt(max(0.,x))


def summary(r,den):
    w=root(r['w2']);old=root(r['old2']);dw=root(r['d2']);grad=root(r['g2']);m=root(r['m2'])
    return dict(n=int(r['n']),active=int(r['active']),moved=int(r['moved']),frozen=int(r['frozen']),
                start=old,end=w,norm_delta=w-old,net=dw,net_rms=dw/root(r['n']),rel=ratio(dw,old),
                rms=w/root(r['n']),from_zero=root(r['initdiff2']),relative_to_init=ratio(root(r['initdiff2']),root(r['init2'])),
                grad_norm=grad,grad_rms=grad/root(r['n']),energy_share=ratio(r['g2'],den),
                recent_m_norm=m,alignment=ratio(-r['dot'],dw*m),wd_bound=root(r['decay2']),
                negative_roundoff=r['negative'],partial=int(r['partial']))


@lru_cache(maxsize=2)
def parameters(arm):
    m=model.create(arm,'cpu')
    params=[(name,list(p.shape),p.requires_grad) for name,p in m.named_parameters()]
    return params,rt.checksum(m.state_dict())


def map_ids(pkt,params):
    groups=pkt['optimizer']['param_groups'];assert len(groups)==1
    names=[name for name,_,enabled in params if enabled];ids=groups[0]['params']
    assert len(ids)==len(set(ids))==len(names) and tuple(groups[0]['betas'])==(.9,.999)
    return dict(zip(names,ids)),groups[0]


def load(f):return torch.load(f,map_location='cpu',weights_only=True,mmap=True)


def interval(job,arm,initial,prev,cur):
    init,old,new=map(load,(initial,prev,cur));params,h=parameters(arm)
    assert init['model_sha']==h and init['step']==0 and new['model_sha']==rt.checksum(new['model'])
    assert all(p['arm']==arm and p['plan']==init['plan'] for p in [old,new])
    baseline,t=old['step'],new['step'];length=t-baseline;assert length>0
    ids,cfg=map_ids(new,params);assert ids==map_ids(old,params)[0]
    a,beta=cfg['betas'];steps=[read(job/'train'/arm/'steps'/f'{s:03d}.json') for s in range(baseline+1,t+1)]
    assert all(s['step']==i for i,s in enumerate(steps,baseline+1))
    decay=1-math.prod(1-s['lr']*cfg['weight_decay'] for s in steps)
    acc=defaultdict(Counter);tensors={};steps_used=Counter();negative=0
    for name,shape,enabled in params:
        p=new['model'][name];q=old['model'][name];p0=init['model'][name]
        assert list(p.shape)==shape and p.shape==q.shape==p0.shape and torch.isfinite(p).all()
        st=new['optimizer']['state'].get(ids.get(name),{});prevst=old['optimizer']['state'].get(ids.get(name),{})
        n=int(st.get('step',0))-int(prevst.get('step',0));assert 0<=n<=length
        steps_used[n]+=1
        if st:assert st['exp_avg'].shape==st['exp_avg_sq'].shape==p.shape
        if n:
            # The two time constants differ. m is recent direction, v is interval gradient energy.
            gm=st['exp_avg'].double();v=st['exp_avg_sq'].double()
            if prevst:
                gm.add_(prevst['exp_avg'],alpha=-(a**n));v.add_(prevst['exp_avg_sq'],alpha=-(beta**n))
            gm.div_(1-a**n);v.div_(1-beta**n)
            assert torch.isfinite(v).all() and torch.isfinite(gm).all()
        else:
            assert torch.equal(p,q),name
            gm=v=None
        def stat(sl):
            y=p[sl].double();x=q[sl].double();z=p0[sl].double();diff=y-x;size=y.numel()
            r=dict(n=size,active=size if n else 0,frozen=size if not enabled else 0,partial=size if 0<n<length else 0,
                   old2=float(x.square().sum()),w2=float(y.square().sum()),d2=float(diff.square().sum()),
                   moved=int((diff!=0).sum()),init2=float(z.square().sum()),initdiff2=float((y-z).square().sum()),
                   decay2=float(x.square().sum())*decay**2 if n else 0.)
            if n:
                m=gm[sl];e=v[sl];neg=float(e.clamp_max(0).abs().sum())
                r.update(g2=float(e.clamp_min(0).sum()),m2=float(m.square().sum()),dot=float((m*diff).sum()),negative=neg)
            return Counter(r)
        r=stat(Ellipsis);negative+=r['negative']
        for group in group_names(name):acc[group].update(r)
        # Last row predicts the symmetric edge weight rather than a displacement.
        if name in ('joint.readout.2.weight','joint.readout.2.bias'):
            assert p.shape[0]==132
            for key,sl in [('request',slice(0,131)),('edge_price',slice(131,None))]:acc['joint.'+key].update(stat(sl))
        tensors[name]=dict(shape=shape,step_count=n,requires_grad=enabled,**summary(r,1.),max_abs=float(p.abs().max()) if p.numel() else 0.,
                           max_delta=float((p-q).abs().max()) if p.numel() else 0.)
    den=acc['all']['g2'];groups={name:summary(v,den) for name,v in acc.items()}
    for r in tensors.values():r['energy_share']/=den
    w=[(1-beta)*beta**i/(1-beta**length) for i in reversed(range(length))]
    def clip(s):return min(1.,1./(s['preclip']+1.e-6))
    def check(label,func):
        direct=sum(k*func(s)**2 for k,s in zip(w,steps));via=acc[label]['g2']
        return dict(direct=direct,reconstructed=via,abs_error=abs(via-direct),relative=ratio(abs(via-direct),direct))
    tests={'all':check('all',lambda s:s['preclip']*clip(s))}
    for k in db.TERMS:tests[k]=check(k+'_head',lambda s:s['heads'][k]*clip(s))
    if arm=='B':
        for k in steps[0]['branch']:tests['joint.'+k]=check('joint.'+k,lambda s:s['branch'].get(k,0.))
    error=max(x['abs_error'] for x in tests.values());peak=max(x['relative'] or 0 for x in tests.values() if x['direct']>1.e-8)
    print(arm,baseline,t,'n',len(params),'moments',dict(steps_used),'energy',den,'abs_error',error,'rel_error',peak,'negative',negative,flush=True)
    detail=dict(arm=arm,start=baseline,end=t,epoch=t//6,old=str(prev),new=str(cur),model=new['model_sha'],optimizer_steps=dict(steps_used),
                groups=groups,checks=tests,max_abs_error=error,max_rel_error=peak,roundoff=negative,coverage=(error<.001 and peak<.01),
                observed=time.time(),code=sha(Path(__file__)))
    out=job/'tracking'/arm
    if not (out/f'tensors_{t:03d}.json').exists():publish(out/f'tensors_{t:03d}.json',tensors)
    publish(out/f'modules_{t:03d}.json',detail)


def update(job):
    complete=True
    for arm in 'AB':
        d=job/'tracking'/arm;files={}
        for f in d.glob('snap_*.pt'):
            n=load(f)['step'];assert n not in files;files[n]=f
        assert 0 in files
        prev=0
        for n in sorted(files):
            if not n:continue
            o=d/f'modules_{n:03d}.json'
            if not o.exists():interval(job,arm,files[0],files[prev],files[n])
            else:assert read(o)['start']==prev
            prev=n
        complete&=(prev==600)
    return complete


def watch(job):
    with (job/'tracking/moments.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);t0=time.monotonic()
        while not update(job):
            if (job/'error.json').exists():return
            if time.monotonic()-t0>22200:raise TimeoutError('snapshot series incomplete')
            time.sleep(45)
        print('complete',time.time(),flush=True)


if __name__=='__main__':
    mode,name=sys.argv[1:];job=R/name
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and job.parent==R and (job/'tracking').is_dir()
    if mode=='start':
        with (job/f'moments_{time.time_ns()}.log').open('xb') as fp:
            proc=subprocess.Popen([sys.executable,'-Bu',str(P/'c1moments.py'),'watch',name],cwd=P,stdin=subprocess.DEVNULL,
                                  stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            print(proc.pid,fp.name)
    elif mode=='once':update(job)
    elif mode=='watch':watch(job)
    else:raise ValueError(mode)
