"""Audit one trainable first-layer tensor against the pure float32 decay recurrence."""
from c1moments import load,parameters,map_ids
from c1engine import L,m,predict
from c1core import *

KEY='backbone.blocks.0.ga.so2_linear_1.so2_m_linear.1.fc.weight'


def packet(job,arm,n):
    ref=read(job/'train'/arm/f'epoch{n//6}.json');f=Path(ref['file']);assert sha(f)==ref['digest']
    p=load(f);assert p['step']==n and p['arm']==arm and p['model_sha']==ref['model_sha'] and p['plan']==L.PLAN
    return p


def audit(job,arm,n):
    init=packet(job,arm,0);state=packet(job,arm,n);params,h=parameters(arm);ids,cfg=map_ids(state,params)
    assert h==init['model_sha'] and cfg['weight_decay']==.01
    u=state['optimizer']['state'][ids[KEY]];assert int(u['step'])==n
    x=init['model'][KEY];y=state['model'][KEY];temp=x.clone();assert x.dtype==torch.float32
    for s in range(1,n+1):
        lr=read(job/'train'/arm/'steps'/f'{s:03d}.json')['lr']
        temp.mul_(1.-lr*cfg['weight_decay'])
    return dict(step=n,arm=arm,shape=list(x.shape),model=state['model_sha'],m_nonzero=int(u['exp_avg'].count_nonzero()),
        v_nonzero=int(u['exp_avg_sq'].count_nonzero()),max_error=float((temp-y).abs().max()),
        different=int((temp!=y).sum()),moved=int((x!=y).sum()),net=float((x.double()-y.double()).norm()))


class EndProbe(Exception):pass


@torch.no_grad()
def record(job):
    a=L.plan();cache={};model=m.create('B','cpu');model.load_state_dict(packet(job,'B',150)['model'],strict=True)
    torch.set_num_threads(5);out=[];handles=[]
    def func(name):
        def pre(mod,args):
            x=args[0];out[-1]['inputs'][name]=dict(shape=list(x.shape),nonzero=int(x.count_nonzero()),peak=float(x.abs().max()))
            if name=='L02_m2':raise EndProbe()
        return pre
    for i in (0,1):
        for j in (0,1):
            key=KEY.replace('blocks.0',f'blocks.{i}').replace('linear.1.fc',f'linear.{j}.fc').rsplit('.',1)[0]
            handles.append(model.get_submodule(key).register_forward_pre_hook(func(f'L{i+1:02d}_m{j+1}')))
    try:
        for p,k in [(2,19),(9,10),(17,0)]:
            c=L.load(a,p,'cpu',cache);out.append(dict(i=c.i,p=p,k=k,inputs={}))
            try:predict(model,c,c.nodes[k],2026121700+p)
            except EndProbe:pass
            assert len(out[-1]['inputs'])==4
            print(out[-1],flush=True)
    finally:
        for handle in handles:handle.remove()
    return out


if __name__=='__main__':
    name,n=sys.argv[1:];job=R/name;n=int(n);assert job.parent==R and name.startswith('job') and not torch.cuda.is_available()
    assert n in [150,300,450,600]
    decays=[audit(job,arm,n) for arm in 'AB'];print(decays,flush=True)
    outputs=job/'tracking';source=outputs/'zero_150.json';code=sha(P/'c1zero.py')
    if n==150:inputs=record(job)
    else:
        old=read(source);assert old['code']==code;inputs=old['inputs']
    frozen(outputs/f'zero_{n}.json',dict(parameter=KEY,decay=decays,inputs=inputs,input_checkpoint=150,code=code))
