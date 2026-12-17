"""Final input contracts and evaluation. Shared by QA and later explicit convergence jobs."""
from dsal_engine import *
import json
import torch.distributed as dist
from datetime import timedelta
PLANHASH='51dd6cdd3ae1ec4d68165c993feb4d7e4dddcb2ea1d0c54a4f8610bd321461a6'
def plan():
    f=db.ROOT/'screened.json'
    db.require(db.digest(f)==PLANHASH,'final ledger changed')
    m=db.read(f)
    db.require(m['total']==124 and m['coverage_pass'] and m['original']==db.PACKHASH and m['decoder']==db.DEC,'unverified')
    db.require(all(db.digest(db.HERE/k)==v for k,v in m['preparation'].items()),'preparation code drift')
    return m
EDHASH='4b5140033393464be90bb056c4bf46bfd1a40b8ffb3d3023d000b15c91beecdf'
def direct():
    db.require(db.digest(db.ROOT/'direct.json')==EDHASH,'direct manifest')
    h=db.read(db.ROOT/'direct.json')
    db.require(h['plan']==PLANHASH and h['builder']==db.digest(db.HERE/'a_data.py') and h['dec']==db.DEC and h['source']==db.SOURCE,'direct identity')
    return h['rows']
def straight(c):
    key=db.tag(c.i,c.s)
    rec=direct()[key];f=db.ROOT/'Ed'/(key+'.pt')
    db.require(rec['sha']==db.digest(f),'straight data')
    b=load_st(f)
    db.require(not b['extra'] and b['source']==c.b['source']==rec['start'] and b['goal']==c.b['goal'] and b['uid']==c.b['uid'] and b['build']==c.b['build'],'direct UID')
    for k in ('masks','weights'):db.require(checksum(b[k])==checksum(c.b[k]),'different masks')
    db.require(torch.equal(b['idx'],c.b['idx']) and torch.equal(b['site'],c.b['site']),'topology')
    return SimpleNamespace(**{**vars(c),'b':b})
def scheduled():
    m=plan()
    db.require(json.loads(json.dumps(list(db.schedule())))==m['schedule'],'schedule drift')
    return m['schedule']
def bank(i,s,device,cache):
    row=plan()['rows'][db.tag(i,s)]
    f=db.ROOT/'bank'/db.tag(i,s)/'screened.pt'
    db.require(db.digest(f)==row['sha'],'screened data changed')
    c=case(i,s,device,cache)
    c.b=load_st(f)
    db.require(c.b['decoder']==db.DEC and c.b['source']==row['q0'] and c.b['uid']==row['uid'] and c.b['build']==row['build'],'identity')
    db.require(sorted(c.b['extra'])==row['ids'] and torch.equal(c.idx.cpu(),c.b['idx']) and torch.equal(links(c.xcpu),c.b['idx']),'slot mismatch')
    return c
def gradients(model):
    out={}
    for name in db.TERMS:
        grads=[p.grad for p in getattr(model,name+'_head').parameters() if p.grad is not None]
        out[name]=math.sqrt(sum(float(g.detach().float().square().sum()) for g in grads))
    return out
def reduce(model,world):
    # Per-state losses already divided by the actual global count. Never average twice.
    parameters=list(model.parameters())
    if world>1:
        valid=torch.tensor([int(p.grad is not None) for p in parameters],dtype=torch.int32)
        dist.all_reduce(valid,op=dist.ReduceOp.SUM)
        used=[p for ok,p in zip(valid,parameters) if int(ok)]
        pipe=[];size=0
        def commit():
            flat=torch.cat([p.grad.detach().flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in pipe]).cpu()
            dist.all_reduce(flat,op=dist.ReduceOp.SUM)
            for p,arr in zip(pipe,flat.split([q.numel() for q in pipe])):
                u=arr.to(p).view_as(p)
                if p.grad is None:p.grad=u
                else:p.grad.copy_(u)
        for p in used:
            pipe.append(p);size+=p.numel()
            if size>=8_000_000:commit();pipe=[];size=0
        if pipe:commit()
    heads=gradients(model)
    total=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    db.require(total>0 and math.isfinite(total),'zero or invalid gradient')
    return heads,total
def weighted(model,adam,cases,batch,arm,world=1,rank=0):
    db.require(len(batch)==6 and world in (1,2,3,4) and 0<=rank<world,'batch layout')
    model.train();adam.zero_grad(set_to_none=True)
    logs=[]
    for j,slot in enumerate(batch):
        if j%world!=rank:continue
        c=cases[slot['i'],slot['s']]
        loss,info=objective(model,c,slot,'G' if arm=='A' else arm)
        info['arm']=arm
        (loss/len(batch)).backward()
        logs.append(dict(position=j,**info))
        del loss
    h,n=reduce(model,world)
    if world>1:
        obj=[None]*world;dist.all_gather_object(obj,logs)
        logs=sorted(sum(obj,[]),key=lambda q:q['position'])
    db.require([r['position'] for r in logs]==list(range(6)),'partial update')
    return dict(samples=logs,heads=h,preclip=n)
def probe_state(model,c,slot,arm):
    q,t,active=data(c,slot,arm);seed(slot['rng'])
    pred=db.elt(forward(model,c,q))
    goal=db.elt(t)
    dt=(slot['k']+1)*.05-slot['t']
    nextp=db.advance(c.x,q,pred,dt,c.idx)
    target=db.advance(c.x,q,goal,dt,c.idx)
    def rms(a,b):return float((a.float()-b.float()).square().sum(-1).mean().sqrt())
    return pred,goal,dict(prot=rms(nextp.prot_atom_pos,target.prot_atom_pos),lig=rms(nextp.lig_atom_pos,target.lig_atom_pos),active=active)
@torch.no_grad()
def response(model,cases,groups,limit=None):
    was=model.training;model.eval();results=[]
    selected=[(q,slot) for e,b,batch in groups for slot in batch for q in [cases[slot['i'],slot['s']]] if f"{slot['k']}_{slot['j']}" in q.b['extra']]
    for c,slot in selected[:limit]:
        g,a,eg=probe_state(model,c,slot,'G');r,b,ed=probe_state(model,c,slot,'D')
        diffs={}
        for name,u,v,x,y in zip(db.TERMS,g,r,a,b):
            truth=(y-x).float().reshape(-1);pred=(v.float()-u.float()).reshape(-1)
            mask=truth.abs()>1.e-5
            if not mask.any():continue
            diffs[name]=dict(count=int(mask.sum()),cos=float(torch.nn.functional.cosine_similarity(truth[mask],pred[mask],dim=0)),relative=float((pred[mask]-truth[mask]).norm()/truth[mask].norm()),target=float(truth[mask].norm()),common=float((.5*((u.float()-x)+(v.float()-y))).reshape(-1)[mask].norm()))
        results.append(dict(slot=slot,clean=eg,perturbed=ed,heads=diffs))
    model.train(was)
    return results
def test_series(model,cases,folder,epoch,rank,world,groups):
    mine=[(e,b,batch[rank::world]) for e,b,batch in groups]
    rows=response(model,cases,mine)
    db.write(folder/f'response_{epoch}_{rank}.json',rows)
def evaluate(model,arm,experiment,rank,world):
    # No truth loader. Only streams declared as evaluation are allowed here.
    cache={};name=experiment+'_'+arm
    d=db.ROOT/'testing'/name;d.mkdir(exist_ok=True,parents=True)
    from a_io import weights
    expected,step,stored=weights(experiment,arm)
    db.require(checksum(model.state_dict())==expected,'inference model mismatch')
    rows=plan()['evaluation']
    for m in rows[rank::world]:
        i=m['i'];s=m['seed'];c=init_inference(i,m['number'],torch.device('cuda:0'),cache)
        db.require(c.q0==m['q0'] and c.tape==m['tape'] and c.s==s,'holdout binding')
        packet=generate(model,c,True)
        packet.update(checkpoint=expected,arm=arm,training_step=step,checkpoint_file=stored)
        key=db.tag(i,s)+'_oxygen';f=d/(key+'.pt')
        with f.open('xb') as fp:torch.save(packet,fp)
        db.write(d/(key+'.json'),dict(key=key,path=f.name,digest=db.digest(f),seed=s,uid=c.uid,input_hash=c.q0,decoder=db.DEC,arm=arm,checkpoint=packet['checkpoint'],checkpoint_file=stored,tape=c.tape,build=c.build))
    if world>1:dist.barrier()
    if rank==0:
        db.require(len(list(d.glob('*_oxygen.json')))==40,'K10 incomplete')
        db.write(d/'exit.json',dict(exit=0,total=40,step=0 if arm=='parent' else 200))
