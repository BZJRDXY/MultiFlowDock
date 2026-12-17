"""Only this bounded, optimizer-step-disabled test may use physical GPU 6."""
import os,sys,subprocess,contextlib,sys,time,math,traceback,json
from pathlib import Path
import dsal_base as db
CARD='GPU-0ce287a3-21a1-1535-a3bf-3b123e7ad031'
def wrap(task,tag):
    from cross import PATHS
    from common import locks,CARDS
    db.require(task in ['qa','baseline','small','repeat'] and CARDS[6]==CARD,'GPU 6 only')
    d=db.ROOT/'testing'/tag
    d.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARD,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='20260912',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    path=db.HERE/'dsal_test6.py'
    with contextlib.ExitStack() as stack:
        fds=locks(stack,[6])
        db.write(d/'start.json',dict(card=6,uuid=CARD,task=task,mode='ZERO_UPDATE',pid=os.getpid(),start=time.time(),code=db.versions(),bank=db.digest(db.ROOT/'locked.json')))
        proc=subprocess.run([sys.executable,'-B',str(path),'--child',task,tag],env=env,pass_fds=fds)
        code=proc.returncode
    db.write(d/'exit.json',dict(task=task,exit=code,time=time.time(),lock_released=True))
    sys.exit(code)
def child(task,tag):
    import dsal_engine as en
    t=en.torch
    db.require(os.environ['CUDA_VISIBLE_DEVICES']==CARD and t.cuda.device_count()==1,'isolation')
    d=db.ROOT/'testing'/tag;dev=t.device('cuda:0')
    db.require(db.read(d/'start.json')['uuid']==CARD,'launch missing')
    def forbid(*args,**kwargs):raise RuntimeError('optimizer updates are forbidden in this test')
    t.optim.AdamW.step=forbid
    mode=task in ['qa','small','repeat']
    model,adam=en.create(dev,mode)
    manifest=db.read(db.ROOT/'locked.json')
    span=time.monotonic()
    def signature():
        return dict(model=en.checksum(model.state_dict()),optimizer=en.checksum(adam.state_dict()) if adam else None,
                    steps=sorted(set(int(x['step']) for x in adam.state.values())) if adam else [])
    initial=signature();cache={}
    db.require(initial['model']=='484e564657262d7e9f6b50fe7a19f252cfe5f0954f99cba3ef684a7071233fe0','weight drift')
    print('INPUT',task,CARD,initial,flush=True)
    stats=[]
    if mode:
        slots=[a for e,j,g in db.schedule() for a in g]
        def choose(i,active=True):
            opts=[q for q in slots if q['i']==i and (f"{q['k']}_{q['j']}" in manifest['rows'][db.tag(i,q['s'])]['ids'])==active]
            if not active:return next(q for q in opts if q['k']==q['j']==0)
            return min(opts,key=lambda z:abs(z['k']-9))
        sel=[choose(1054),choose(1003),choose(1015),choose(1087),choose(1054,False),choose(1003,False)]
        if task=='small':sel=sel[:1]
        if task=='repeat':sel=sel[4:]
        for arm in ['G','D']:
            model.train();adam.zero_grad(set_to_none=True);records=[]
            for z in sel:
                c=en.case(z['i'],z['s'],dev,cache)
                db.require(t.equal(c.idx.cpu(),en.links(c.xcpu)),'topology')
                loss,info=en.objective(model,c,z,arm)
                (loss/len(sel)).backward();del loss
                info.update(peak_MiB=t.cuda.max_memory_allocated()/2**20,secs=time.monotonic()-span)
                records.append(info);print('BACKWARD',arm,z['i'],info['active'],info['loss'],round(info['peak_MiB']),flush=True)
                del c
            head={}
            for name in db.TERMS:
                g=[p.grad for p in getattr(model,name+'_head').parameters() if p.grad is not None]
                head[name]=math.sqrt(sum(float(x.detach().float().square().sum()) for x in g))
            total=float(t.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            db.require(total>0 and all(math.isfinite(a) and a>0 for a in head.values()),'dead or nonfinite head')
            stats.append(dict(arm=arm,inputs=records,head_grad=head,total=total))
            adam.zero_grad(set_to_none=True)
        for a,b in zip(stats[0]['inputs'],stats[1]['inputs']):
            if not b['active']:
                db.require(a['inputs']==b['inputs'] and a['labels']==b['labels'],'clean mismatch')
            else:
                db.require(a['inputs']!=b['inputs'] and a['labels']!=b['labels'],'recovery not applied')
    else:
        # Only training starts, no test-set inspection.
        for i,s in sorted(db.pairs(),key=lambda k:-manifest['rows'][db.tag(*k)]['nprot']):
            c=en.init_inference(i,s,dev,cache,train=True)
            db.require(c.q0==manifest['rows'][db.tag(i,s)]['q0'],'parent origin')
            for new in (False,True):
                key=db.tag(i,s)+('_oxygen' if new else '_original')
                f=d/(key+'.pt');st=time.monotonic()
                packet=en.generate(model,c,new)
                t.save(packet,f)
                info=dict(key=key,path=f.name,digest=db.digest(f),secs=time.monotonic()-st,nodes=len(packet['states']),seed=s,uid=c.uid,input_hash=c.q0,decoder=packet['decoder'])
                db.write(d/(key+'.json'),info);stats.append(info)
                print('PROBE',key,len(stats),round(info['secs'],2),flush=True)
    final=signature()
    db.write(d/'test.json',dict(device=CARD,torch=str(t.__version__),peak_MiB=t.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-span,initial=initial,final=final,updates=0,stats=stats))
    db.require(initial==final,'test changed model or moments')
    print('VERIFIED',task,'updates',0,round(time.monotonic()-span),flush=True)
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--child':child(*sys.argv[2:])
    else:wrap(*sys.argv[1:])
