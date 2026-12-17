"""Zero-step contract checks. Does not execute a model optimizer."""
import dsal_runtime as rt
from dsal_runtime import db,torch,dist
from concurrent.futures import ProcessPoolExecutor
import os,time,sys,json,math,random,tempfile
from collections import Counter
from pathlib import Path
def one(key):
    i,s=key;device=torch.device('cpu')
    cache={};c=rt.bank(i,s,device,cache)
    trials=[q for e,j,t in rt.scheduled() for q in t if q['i']==i and q['s']==s]
    assert len(trials)==100 and len(set((a['k'],a['j']) for a in trials))==100
    assert Counter(t['k'] for t in trials)==Counter({j:5 for j in range(20)})
    hits=0;err=0.;perfect=0.;ncheck=0;terms=Counter();timing=[]
    for slot in trials:
        st=time.monotonic()
        g,t,_=rt.data(c,slot,'G');d,u,on=rt.data(c,slot,'D')
        if on:hits+=1
        assert (rt.k20.state_hash(g,torch)!=rt.k20.state_hash(d,torch))==on
        assert (rt.checksum(db.elt(t))!=rt.checksum(db.elt(u)))==on
        if on:
            for head,a,b in zip(db.TERMS,db.elt(t),db.elt(u)):
                if (a-b).abs().max()>1.e-5:terms[head]+=1
        for activation,q,target in ((False,g,t),(on,d,u)):
            pred=rt.sm.DynamicV2Output(*db.elt(target))
            loss,_=rt.dynamic_v2_flow_loss(pred,target,c.b['weights'],inputs=c.x,state=q)
            assert loss.item()==0.
            perfect+=1
            if activation or q is g:
                nxt=db.advance(c.x,q,db.elt(target),(slot['k']+1)/20-slot['t'],c.idx)
                ref=c.b['nodes'][slot['k']+1] if not activation else c.b['extra'][str(slot['k'])+'_'+str(slot['j'])]['next']
                err=max(err,*(float((getattr(ref,k)-getattr(nxt,k)).norm(dim=-1).max()) for k in ['prot_atom_pos','lig_atom_pos']))
                ncheck+=1
        timing.append(time.monotonic()-st)
    init=rt.init_inference(i,s,device,cache,train=True)
    assert init.q0==c.b['source'] and torch.equal(init.site,c.site) and torch.equal(init.idx,c.idx)
    assert hits==len(c.b['extra']) and err<.0005
    out=dict(i=i,s=s,hits=hits,max_error=err,zero=perfect,labels=ncheck,seconds=sum(timing),terms=terms)
    print('CPU',out,flush=True);return out
def checks():
    k=rt.scheduled();m=rt.plan();assert len(k)==200
    assert len(set(v['q0'] for v in m['evaluation'])|set(v['q0'] for v in m['rows'].values()))==52
    assert len(set(a for q in m['evaluation'] for a in q['tape']))==800
    for e in range(1,51):
        b=[a for j,z,g in k if j==e for a in g]
        assert len(b)==24 and Counter((q['i'],q['s']) for q in b)==Counter({t:2 for t in db.pairs()})
    for world in [1,2,3,4]:
        for _,_,group in k:
            z=[a for rank in range(world) for a in range(rank,len(group),world)]
            assert sorted(z)==list(range(6))
    with ProcessPoolExecutor(12) as pool:r=list(pool.map(one,db.pairs()))
    assert sum(a['hits'] for a in r)==124
    db.write(db.ROOT/'cpu_tests.json',dict(rows=r,world=[1,2,3,4],updates=0,plan=rt.PLANHASH))
def fake(rank,world,session):
    # Test ONLY the actual Gloo reduction primitive. Include an inactive parameter on one rank.
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,init_method=session.as_uri(),timeout=rt.timedelta(minutes=2))
    model=torch.nn.Module()
    for t in db.TERMS:
        p=torch.nn.Linear(2,1,bias=False)
        model.add_module(t+'_head',p)
        p.weight.grad=torch.full_like(p.weight,float(rank+1)/100.)
    q=getattr(model,db.TERMS[-1]+'_head').weight;q.grad=None if rank==0 else q.grad
    prev=rt.checksum(model.state_dict())
    h,n=rt.reduce(model,world)
    expected=sum(range(1,world+1))*.01
    for j,k in enumerate(db.TERMS):
        val=expected-(.01 if j==5 else 0.)
        assert abs(h[k]-math.sqrt(2)*val)<1.e-6
    assert prev==rt.checksum(model.state_dict())
    print('GLOO',world,rank,n,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':
    if len(sys.argv)>1:
        for world in (2,4):
            f=db.ROOT/('cpu_gloo_'+str(world)+'_'+str(os.getpid()))
            torch.multiprocessing.spawn(fake,args=(world,f),nprocs=world,join=True)
        print('REDUCTION_OK')
    else:checks()
