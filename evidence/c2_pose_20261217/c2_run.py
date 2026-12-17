"""Worker functions for ZAPI's exclusive device owner. No auto-start."""
from c2_engine import *
from c1core import publish

def agree(d,world):
    if world>1:
        all_ranks=[None]*world
        dist.all_gather_object(all_ranks,d)
        if any(v!=d for v in all_ranks):raise RuntimeError('replica disagreement')
    return d

def check_run(folder,rank,world):
    assert os.environ.get('C2_RUN_MODE')=='qa' and world in (3,4)
    a,m,opt,cases=open_training('cuda')
    before=signature(m,opt)
    def blocked(*args,**kwargs):raise ArithmeticError('QA may not update')
    opt.step=blocked
    logs=[]
    for batch in [a['batches'][0],next(v for v in a['batches'] if any(r['k']==19 for r in v))]:
        test=dict(a,batches=[batch])
        out=batch_backward(m,opt,cases,test,0,rank,world)
        assert all(v>0 for v in out['heads_preclip'].values())
        out['postclip_sha']=rt.checksum({k:p.grad for k,p in m.named_parameters() if p.grad is not None})
        logs.append(agree(out,world))
    after=signature(m,opt)
    assert before==after and before['model']==dsal_io.PARENT_MODEL and before['steps']==[385675]
    publish(folder/f'qa_{rank}.json',dict(steps=0,initial=before,final=after,logs=logs,
        plan=sha(DEST/'full50.json'),peak=torch.cuda.max_memory_allocated()))

def fit(folder,rank,world,resume_path=None):
    assert os.environ.get('C2_RUN_MODE')=='fit' and world in (3,4)
    a,m,opt,cases=open_training('cuda')
    base=agree(signature(m,opt),world)
    phase=sha(DEST/'full50.json');first=0
    if resume_path is not None:
        x=rt.load_st(resume_path)
        assert x['plan']==phase and x['parent']==db.CKHASH
        first=x['steps'];assert 0<first<len(a['batches']) and x['next']==a['batches'][first]
        m.load_state_dict(x['model'],strict=True);opt.load_state_dict(x['optimizer'])
        assert optimizer_steps(opt)=={385675+first} and agree(signature(m,opt),world)==x['signature']
        del x
    if rank==0:
        publish(folder/'initial.json',dict(initial=base,plan=phase,cursor=first,lr=a['lr'],world=world))
        publish(folder/'parameters.json',[dict(name=k,shape=list(v.shape),trainable=v.requires_grad)
                                          for k,v in m.named_parameters()])
    for s in range(first,len(a['batches'])):
        if any((p/'STOP').exists() for p in (folder,folder.parent,OUT)):raise InterruptedError('stop')
        log=train_step(m,opt,cases,a,s,rank,world)
        done=s+1;epoch=log['epoch']
        if s==first:
            sig=agree(signature(m,opt),world)
            assert sig['steps']==[385675+done] and sig['model']!=dsal_io.PARENT_MODEL
            publish(folder/f'first_{rank}.json',dict(cursor=s,signature=sig,plan=phase))
        if rank==0:
            # The global gradient is still available after AdamW. Keep missing gradients distinct from zeros.
            active=[(j,p.grad) for j,p in enumerate(m.parameters()) if p.grad is not None]
            norms=torch.stack([g.detach().float().norm() for j,g in active]).tolist()
            log['grad_postclip']={str(j):n for (j,g),n in zip(active,norms,strict=True)}
            log['peak']=torch.cuda.max_memory_allocated()
            publish(folder/'steps'/f'{done:04d}.json',log)
        if done%(len(cases)//3)==0 and epoch%5==0:
            sig=agree(signature(m,opt),world)
            if rank==0:
                data=dict(parent=db.CKHASH,plan=phase,steps=done,epoch=epoch,signature=sig,
                    model=m.state_dict(),optimizer=opt.state_dict(),rng='per-slot',decoder=db.DEC,
                    next=a['batches'][done] if done<len(a['batches']) else None)
                file=folder/f'epoch{epoch:02d}.pt'
                digest=commit(file,data)
                publish(file.with_suffix('.json'),dict(step=done,epoch=epoch,signature=sig,sha=digest,file=str(file),plan=phase))
                del data
            if world>1:dist.barrier()
    if rank==0:publish(folder/'complete.json',dict(epochs=50,steps=len(a['batches']),seen=6*len(a['batches']),plan=phase,signature=sig))

def infer(folder,rank,world,fit_folder=None):
    phase='parent' if fit_folder is None else 'tuned'
    assert os.environ.get('C2_RUN_MODE')==phase
    m,_=rt.create('cuda',optimizer=False)
    model_sha=rt.checksum(m.state_dict());source=db.CKHASH
    assert model_sha==dsal_io.PARENT_MODEL
    if fit_folder is not None:
        row=read(fit_folder/'epoch50.json')
        assert row['plan']==read(OUT/'sealed50.json')['sha'] and row['step']==read(OUT/'sealed50.json')['updates']
        source=sha(Path(row['file']));assert source==row['sha']
        state=rt.load_st(Path(row['file']))
        assert state['steps']==row['step'] and state['plan']==row['plan'] and state['epoch']==50
        m.load_state_dict(state['model'],strict=True);model_sha=rt.checksum(m.state_dict())
        assert model_sha==row['signature']['model']
        del state
    cache={}
    for j in range(rank,60,world):
        if any((p/'STOP').exists() for p in (folder,folder.parent,OUT)):raise InterruptedError('stop')
        started=time.monotonic()
        packet=generate_one(m,j,'cuda',cache)
        packet.update(arm=phase,model=model_sha,source=source)
        digest=commit(folder/f'{j:02d}.pt',packet)
        meta={k:v for k,v in packet.items() if k not in ['states','v']}
        publish(folder/'cases'/f'{j:02d}.json',dict(sha=digest,**meta,wall=time.monotonic()-started))
    publish(folder/f'done_{rank}.json',dict(arm=phase,model=model_sha,indices=list(range(rank,60,world))))
