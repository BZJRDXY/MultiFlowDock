"""Explicit separate zero-update and training paths. No automatic transitions."""
import a_runtime as rt
from a_runtime import db,torch,dist
import os,sys,math,json,time
from pathlib import Path
import a_io as io
io.patch()
def model_signature(m,o):
    return dict(model=rt.checksum(m.state_dict()),optimizer=rt.checksum(o.state_dict()),steps=sorted(set(int(t['step']) for t in o.state.values())))
def agree(x,world):
    if world>1:
        reports=[None]*world;dist.all_gather_object(reports,x)
        db.require(all(a==reports[0] for a in reports),'ranks disagree')
def seal(path,payload):
    scratch=path.with_suffix('.writing')
    with scratch.open('xb') as stream:torch.save(payload,stream)
    db.require(not path.exists(),'would overwrite snapshot')
    scratch.rename(path)
    return db.digest(path)
def run_qa(arm,model,opt,cases,device,world,rank,d,groups):
    # Make stepping unreachable even if optimization code is accidentally introduced.
    def blocked(*a,**kw):raise RuntimeError('no stepping in QA')
    opt.step=blocked
    before=model_signature(model,opt)
    agree(before,world)
    db.require(before==dict(model='484e564657262d7e9f6b50fe7a19f252cfe5f0954f99cba3ef684a7071233fe0',optimizer='fb3afd3bfb29ba5aac14272f116d805efee1ae2038a15b77351935c9ece9d722',steps=[385675]),'parent mismatch')
    active=lambda z:f"{z['k']}_{z['j']}" in cases[z['i'],z['s']].b['extra']
    seq=sorted(groups,key=lambda t:(-sum(active(z) for z in t[2]),-sum(len(cases[z['i'],z['s']].idx) for z in t[2])))
    mixed=next(t for t in seq if 0<sum(active(z) for z in t[2])<6 and any(q['i']==1054 and active(q) for q in t[2]))
    trials=[];start=time.monotonic()
    for name in ('G','D'):
        obj=rt.weighted(model,opt,cases,mixed[2],name,world,rank)
        db.require(all(n>0 for n in obj['heads'].values()),'dead head')
        obj['gradient_hash']=rt.checksum({k:p.grad for k,p in model.named_parameters() if p.grad is not None})
        agree(obj,world)
        opt.zero_grad(set_to_none=True);trials.append(obj)
    for a,b in zip(trials[0]['samples'],trials[1]['samples']):
        db.require(a['active']==False and b['active']==(a['inputs']!=b['inputs'])==(a['labels']!=b['labels']),'wrong replacement')
    straight={key:rt.straight(c) for key,c in cases.items()}
    direct=rt.weighted(model,opt,straight,mixed[2],'A',world,rank)
    agree(direct,world)
    for a,b in zip(direct['samples'],trials[0]['samples']):
        db.require(not a['active'] and a['labels']!=b['labels'],'A not Ed')
    opt.zero_grad(set_to_none=True)
    probes=rt.response(model,cases,groups,limit=2)
    db.require(len(probes)==2 and all(z['heads'] for z in probes),'paired diagnostics')
    effect=[]
    for i in db.PANEL:
        c=cases[i,101];orig=c.b['nodes'][19]
        v=tuple(a[19].to(device) for a in c.b['v'])
        left=db.map_state(orig,device)
        old=db.advance(c.x,left,v,.05,c.idx,False)
        new=db.advance(c.x,left,v,.05,c.idx,True)
        delta=(old.prot_atom_pos-new.prot_atom_pos).norm(dim=-1)
        deficit=float((new.prot_atom_pos-c.b['nodes'][-1].prot_atom_pos.to(device)).norm(dim=-1).max())
        db.require(float(delta.max())>1. and deficit<.0005 and torch.equal(new.lig_atom_pos,old.lig_atom_pos),'positive decoder control')
        db.require(torch.isin(torch.where(delta>.0005)[0],c.idx[:,3]).all(),'non oxygen edit')
        effect.append(dict(i=i,changed=int((delta>.0005).sum()),max_A=float(delta.max()),error_A=deficit))
    after=model_signature(model,opt)
    db.require(before==after,'model or optimizer modified')
    agree(after,world)
    db.write(d/f'qualification_{rank}.json',dict(mode='QA',initial=before,final=after,device=os.environ['CUDA_VISIBLE_DEVICES'],real_batch=mixed,logs=trials,direct=direct,
             paired=probes,decoder_positive=effect,world=world,updates=0,peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start))
    print('QA_OK',rank,world,before['steps'],flush=True)
def watchset(groups):
    # Take one frozen recovery input per training origin for low-cost periodic diagnostics.
    seen=set();items=[]
    for e,b,batch in groups:
        active=rt.plan()['rows']
        for q in batch:
            k=db.tag(q['i'],q['s'])
            if k not in seen and f"{q['k']}_{q['j']}" in active[k]['ids']:
                seen.add(k);items.append(q)
        if len(seen)==12:break
    db.require(len(items)==12,'probe coverage missing')
    return [(0,0,items)]
def train(arm,model,opt,cases,device,world,rank,d,groups):
    db.require(arm=='A' and world==2,'A only')
    identical_control=cases
    cases={key:rt.straight(c) for key,c in cases.items()}
    fingerprint=model_signature(model,opt);agree(fingerprint,world)
    db.require(fingerprint==db.read(d.parent/'admission.json')['initial'],'unexpected initial state')
    probes=watchset(groups)
    rt.test_series(model,identical_control,d,0,rank,world,probes)
    dist.barrier()
    n=0;recovered=0
    expected=rt.direct()
    db.write(d/f'parent_{rank}.json',fingerprint)
    for step,(epoch,j,batch) in enumerate(groups,1):
        if (d.parent/'STOP').exists():raise RuntimeError('operator stop before update')
        st=time.monotonic()
        obs=rt.weighted(model,opt,cases,batch,arm,world,rank)
        changes=sum(r['active'] for r in obs['samples'])
        for log,q in zip(obs['samples'],batch,strict=True):
            row=expected[db.tag(q['i'],q['s'])]
            db.require(all(log[k]==q[k] for k in ['i','s','k','j','t']) and
                not log['active'] and log['inputs']==row['h'][f"{q['k']}_{q['j']}"],'schedule or arm contamination')
        db.require(changes==0,'artificial recovery in A')
        pointer=model.lig_translation_head.channel_mix.weight
        old=pointer.detach().clone();counter=int(opt.state[pointer]['step'])
        opt.step()
        delta=float((pointer-old).norm().detach())
        db.require(math.isfinite(delta) and int(opt.state[pointer]['step'])==counter+1 and (step>1 or delta>0),'no committed update')
        n+=len(batch);recovered+=changes
        if rank==0:db.write(d/'steps'/f'{step:03d}.json',dict(step=step,epoch=epoch,substep=j,delta=delta,optimizer=counter+1,seen=n,recovery_count=recovered,wall=time.monotonic()-st,**obs))
        if step==1:
            record=model_signature(model,opt)
            agree(record,world)
            db.require(counter==385675 and record['model']!=fingerprint['model'] and record['optimizer']!=fingerprint['optimizer'],'bad commit')
            db.write(d/f'first_{rank}.json',dict(state=record,rank=rank,arm=arm,card=os.environ['CUDA_VISIBLE_DEVICES'],update=1,from_step=counter,after_step=counter+1,delta=delta))
            limit=time.monotonic()+240
            while not (d.parent/'paired_first.json').exists():
                if time.monotonic()>limit or (d.parent/'STOP').exists():raise TimeoutError('first comparison')
                time.sleep(.5)
        if j==3 and epoch in (10,25,50):
            agree(model_signature(model,opt),world)
            rt.test_series(model,identical_control,d,epoch,rank,world,probes)
            if rank==0:
                path=d/f'step{step:03d}.pt'
                digest=seal(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,step=step,seen=n,arm=arm,recovered=recovered,plan=rt.PLANHASH,parent=db.CKHASH,decoder=db.DEC,experiment_only=True))
                db.write(d/f'epoch{epoch}.json',dict(digest=digest,step=step,path=path.name,model=rt.checksum(model.state_dict())))
            dist.barrier()
    db.require(n==1200 and step==200 and recovered==0,'coverage')
    if rank==0:db.write(d/'complete.json',dict(arm=arm,updates=step,seen=n,recovered=recovered,model=rt.checksum(model.state_dict())))
    dist.barrier()
def main():
    mode,arm,name=sys.argv[1:]
    root=db.ROOT/'runs'/name;d=root/arm
    m=db.read(root/'launch.json')
    db.require(mode==m['mode'] and m['plan']==rt.PLANHASH and m['code']==db.versions(),'invalid execution manifest')
    rank=int(os.environ['DSAL_RANK']);world=len(m['cards'][arm]);card=m['cards'][arm][rank]
    db.require(os.environ['CUDA_VISIBLE_DEVICES']==rt.CARDS[card] and torch.cuda.device_count()==1,'device mismatch')
    device=torch.device('cuda:0')
    if world>1:dist.init_process_group('gloo',rank=rank,world_size=world,init_method=(d/'sync').as_uri(),timeout=rt.timedelta(minutes=12))
    try:
        model,opt=rt.create(device,optimizer=(mode!='evaluate'))
        if mode=='evaluate':
            if arm!='parent':
                path=db.ROOT/'runs'/m['source']/arm
                summary=db.read(path/'epoch50.json')
                ck=path/summary['path']
                db.require(ck==path/'step200.pt' and summary['step']==200,'wrong snapshot')
                db.require(db.digest(ck)==summary['digest'],'evaluation weight changed')
                payload=rt.load_st(ck)
                db.require(payload['epoch']==50 and payload['parent']==db.CKHASH and payload['step']==200 and payload['arm']==arm and payload['plan']==rt.PLANHASH and payload['decoder']==db.DEC,'bad weight')
                model.load_state_dict(payload['model'],strict=True)
                db.require(rt.checksum(model.state_dict())==db.read(path/'complete.json')['model'],'stale weights')
            return rt.evaluate(model,arm,name,rank,world)
        groups=rt.scheduled()
        cache={}
        cases={key:rt.bank(*key,device,cache) for key in db.pairs()}
        if mode=='qa':
            return run_qa(arm,model,opt,cases,device,world,rank,d,groups)
        db.require(mode=='train' and m['training'] is True,'train mode required')
        train(arm,model,opt,cases,device,world,rank,d,groups)
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
