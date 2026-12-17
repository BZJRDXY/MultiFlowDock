"""Single owner of Pro5000 release, qualification, paired training, K10 and Trunk handback."""
import sys,os,json,signal,time,subprocess,fcntl,contextlib,traceback,shutil,math
from pathlib import Path
import a_io as io
io.patch()
import a_runtime as rt
from a_runtime import db
from common import run,CARDS,locks
R=db.ROOT;P=db.HERE;T='trunk_joint_fullpt38598_gpu457_extend70_20261213_2325'
TR=R.parents[1]/T
OWNER={g:CARDS[g] for g in (4,5,7)}
run.GPUS=OWNER;run.TRUNK=TR;run.LAUNCH=P.parent/T/'launch.py';run.ROOT=P;run.OUT=R
arms={'A':[4,5]}
prior=R.parent/'dsal_fit4_20261216'
evalcards={k:[4,5,6,7] for k in ['A']}
read=db.read;write=db.write;req=db.require
QA=R/'runs/pairedQA';FIT=R/'runs/fit50';EV=R/'runs/k10'
def tick(stage,**extra):
    run.write(R/'progress.json',dict(stage=stage,time=time.time(),**extra))
def preflight():
    req(sys.flags.optimize==0 and not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU controller')
    req(io.hashfile(run.LAUNCH)=='8cae1d64e998d28b5c43a6d2b6929d77db0f24469952ca0b88a54507442d09d4','Trunk launch mismatch')
    mod=run.import_launch();ct=read(TR/'contract.json');mod.validate_contract(ct)
    req(mod.GPUS==OWNER and mod.EPOCHS==70 and io.hashfile(run.LAUNCH.parent/'worker.py')==ct['worker_sha256'],'trunk target')
    req(io.hashfile(Path(ct['population_entry']))==ct['rows_sha256'],'trunk population changed')
    req(io.hashfile(db.CKPT)==db.CKHASH and rt.plan()['total']==124 and len(rt.scheduled())==200,'bank/ckpt')
    req(io.hashfile(db.PRIOR/'paths_final.tar.gz')==db.PACKHASH and io.hashfile(rt.sm.__file__)==db.SOURCE,'frozen runtime')
    prev=R.parent/'dsal_joint4_20261216'
    req(read(prev/'runs/finalQA/test/qualification_0.json')['final']==io.PARENT and read(prev/'runs/finalQA/exit.json')['ok'],'original QA state')
    for f in ['locked.json','screened.json','cpu_tests.json']:req(io.hashfile(prev/f)==io.hashfile(R/f),'QA inputs')
    cache={}
    for i,s in db.pairs():rt.straight(rt.bank(i,s,rt.torch.device('cpu'),cache))
    req(io.hashfile(R/'direct.json')==rt.EDHASH,'changed Ed')
    req(read(prior/'runs/fit50/launch.json')['cards']['G']==arms['A'],'device mapping')
    req(read(prior/'runs/fit50/G/parent_0.json')==io.PARENT,'G parent')
    req(io.hashfile(prior/'screened.json')==rt.PLANHASH,'historical sampling')
    import a_bridge
    for t in a_bridge.bind():a_bridge.get(t)
    req(not rt.torch.cuda.is_initialized() and shutil.disk_usage(R).free>35*1024**3,'resources')
    req(not any(d.exists() for d in (QA,FIT,EV,R/'gpu_done.json',R/'trunk_stop_intent.json')),'prior run')
    for cmd in Path('/proc').glob('[0-9]*/cmdline'):
        try:tokens=cmd.read_bytes().split(b'\x00')
        except OSError:continue
        if any(z.endswith((b'/a_worker.py',b'/a_bridge.py',b'/dsal_worker.py',b'/dsal_launch.py',b'/dsal_test6.py')) or z in (b'dsal_worker.py',b'dsal_launch.py',b'dsal_test6.py') for z in tokens):raise RuntimeError(('other run',str(cmd)))
    job=read(TR/'job.json')
    dev,apps=run.snapshot(mod)
    if (TR/'completion.json').exists():
        done=read(TR/'completion.json')
        req(done['epoch']==70 and done['reason']!='USER_STOP' and not run.live(job['torchrun_pid']) and not run.live(job['supervisor_pid']),'uncertain Trunk stop')
        job=None
    else:
        run.owner(mod,job,apps)
        req(all(not (TR/k).exists() for k in ['graceful_stop.request','controller_completion.json']),'conflicting pause')
        req(all(Path(f'/proc/{pid}').owner()==Path.home().owner() for g in OWNER for pid in apps[g]),'foreign job')
        req(read(TR/'state.json')['status']=='TRAINING','Trunk state')
    return mod,ct,job
def verify(stopped):
    r=read(R/'trunk_resumed.json');first=r['first_update'];b=stopped['boundary']
    ct=read(TR/'contract.json');f=Path(ct['population_entry']);req(io.hashfile(f)==ct['rows_sha256'],'rows digest')
    a=read(f);e=b['epoch'];slot=b['slot']
    rng=rt.torch.Generator().manual_seed(ct['recipe']['seed']+ct['sampler_epoch_base']+e)
    ix=rt.torch.randperm(len(a),generator=rng).tolist()[slot:slot+3]
    keys=('UID','id','build_uid')
    expected=[{k:a[t][k] for k in keys} for t in ix]
    req(first['update']==b['new_updates']+1 and first['epoch']==e+1 and first['first_slot']==slot,'cursor displacement')
    req(len(expected)==3 and expected==[{k:z[k] for k in keys} for z in first['samples']],'recovery identities')
    req([z['gpu'] for z in first['samples']]==[4,5,7] and not any(z['fault'] for z in first['samples']) and first['new_skips']==b['new_skips'],'fault/skip')
    req(read(TR/'resume_acceptance.json')['ranks']==3,'ranks')
    write(R/'verified_resume.json',dict(stop=b,first=first,expected=expected,job=r['job'],at=time.time(),target=70))
def crossqa():
    qa=[read(root/f'qualification_{j}.json') for root in (QA/'A',prior/'runs/pairedQA/G') for j in (0,1)]
    for x,g in zip(qa,[4,5,4,5]):
        req(x['initial']==x['final']==io.PARENT and x['world']==2 and x['updates']==0 and x['device']==CARDS[g],'qualification inputs')
        req(x['real_batch']==qa[0]['real_batch'],'different QA batches')
    req(qa[0]['logs']==qa[1]['logs'] and qa[2]['logs']==qa[3]['logs'],'rank mismatch')
    req(qa[0]['direct']==qa[1]['direct'],'Ed reduction')
    stats=[]
    for a,b in zip(qa[0]['logs'],qa[2]['logs']):
        values=[]
        for x,y in zip(a['samples'],b['samples'],strict=True):
            req(all(x[k]==y[k] for k in ('position','i','s','inputs','labels','active','k','j','t','arm')),'group inputs')
            req(set(x['heads'])==set(y['heads'])==set(db.TERMS),'loss terms')
            values.extend([(x['heads'][k],y['heads'][k]) for k in db.TERMS])
        values+=list((a['heads'][k],b['heads'][k]) for k in db.TERMS)+[(a['preclip'],b['preclip'])]
        req(all(math.isclose(m,n,rel_tol=1e-5,abs_tol=1.e-7) for m,n in values),'cross-group numeric mismatch')
        req(a['gradient_hash']==b['gradient_hash'],'gradient mismatch')
        stats.append(dict(arm=a['samples'][0]['arm'],max_diff=max(abs(m-n) for m,n in values),grad=a['gradient_hash'],total=a['preclip']))
    write(R/'qualified.json',dict(initial=io.PARENT,batch=qa[0]['real_batch'],compare=stats,code=db.versions(),maxmem=max(r['peak_MiB'] for r in qa)))
def firstcheck():
    f=FIT/'paired_first.json'
    if f.exists() or not all((FIT/'A'/f'first_{j}.json').exists() for j in (0,1)):return
    a,b=[read(FIT/'A'/f'first_{j}.json') for j in (0,1)]
    req(a['state']==b['state'] and a['from_step']==385675 and a['after_step']==385676 and a['delta']>0,'first step')
    original=read(prior/'runs/fit50/G/steps/001.json')
    out=read(FIT/'A/steps/001.json')
    for x,y in zip(out['samples'],original['samples'],strict=True):
        req(all(x[k]==y[k]for k in ['i','s','k','j','t','position']) and not x['active'],'first order')
    write(f,dict(first=a,rank1=b,at=time.time()))
def validate_fit():
    d=FIT/'A';before=prior/'runs/fit50/G';changed=0;inputs=0
    for n,(e,z,batch)in enumerate(rt.scheduled(),1):
        a=read(d/'steps'/f'{n:03d}.json');g=read(before/'steps'/f'{n:03d}.json')
        req(a['seen']==g['seen']==6*n and a['optimizer']==g['optimizer']==385675+n,'counter mismatch')
        for q,x,y in zip(batch,a['samples'],g['samples'],strict=True):
            req(all(x[k]==q[k]==y[k]for k in ('i','s','k','j','t')) and not x['active'] and not y['active'],'order mismatch')
            changed+=int(x['labels']!=y['labels']);inputs+=int(x['inputs']!=y['inputs'])
            if q['t']==0:req(x['inputs']==y['inputs'],'origin changed')
    req(changed==sum(v['different'] for v in rt.direct().values()),'Ed labels')
    z=read(d/'complete.json')
    req(z['updates']==200 and z['seen']==1200 and z['arm']=='A','training incomplete')
    for e in [0,10,25,50]:
        for rank in (0,1):
            t=read(d/f'response_{e}_{rank}.json');u=read(before/f'response_{e}_{rank}.json')
            req(len(t)==6 and [x['slot'] for x in t]==[x['slot'] for x in u],'probes')
    req(io.hashfile(d/'step200.pt')==read(d/'epoch50.json')['digest'],'weight digest')
    write(R/'fit_verified.json',dict(updates=200,seen=1200,input_changes=inputs,label_changes=changed,at=time.time()))
def progress(mode,d,which):
    if mode=='qa':return [len(list((d/a).glob('qualification_*.json'))) for a in which]
    if mode=='train':return [len(list((d/a/'steps').glob('*.json'))) for a in which]
    return [len(list((R/'testing'/('k10_'+a)).glob('*_oxygen.json'))) for a in which]
def worker_group(mode,d,cards,which,fd,limit,stall):
    procs=[];start=last=time.monotonic();old=None
    try:
        for a in which:
            (d/a).mkdir()
            for j,g in enumerate(cards[a]):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[g],DSAL_RANK=str(j),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='20260912',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                procs.append(run.launch([sys.executable,'-B',P/'a_worker.py',mode,a,d.name],d/a/f'rank{j}.log',env,(fd[g],)))
        write(d/('pids_'+'_'.join(which)+'.json'),dict(pids=[t.pid for t in procs],arms=which))
        while True:
            run.check_stop()
            check_bridges()
            if (R/'STOP').exists() or (d/'STOP').exists():raise InterruptedError('operator stop')
            codes=[q.poll() for q in procs]
            if any(x not in [0,None] for x in codes):raise RuntimeError([d.name,which,codes])
            if mode=='train':firstcheck()
            path=progress(mode,d,which);now=time.monotonic()
            if path!=old:last=now;old=path
            tick(mode,arms=which,count=path,elapsed=now-start,codes=codes)
            if all(x==0 for x in codes):break
            if now-start>limit or now-last>stall:raise TimeoutError((mode,which,path))
            time.sleep(2)
    finally:
        run.clean_children([(t,None) for t in procs if t.poll() is None])
        req(all(t.poll() is not None and not run.group_exists(t.pid) for t in procs),'workers still running')
def bridge_group(fd):
    d=R/'runs/bridges';(d/'B').mkdir(parents=True)
    ps=[]
    try:
        for j,g in enumerate([6,7]):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[g],DSAL_RANK=str(j),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='20260912',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            ps.append(run.launch([sys.executable,'-B',P/'a_bridge.py','bridge','B','bridges'],d/f'rank{j}.log',env,(fd[g],)))
        write(d/'workers.json',dict(pids=[t.pid for t in ps],devices=[6,7]))
        return ps
    except BaseException:
        run.clean_children([(p,None)for p in ps]);raise
def dispatch(fd,version):
    global frozen
    frozen=bridge_group(fd)
    try:training(fd,version)
    finally:run.clean_children([(t,None)for t in frozen if t.poll() is None])
def check_bridges():
    if not frozen or (R/'bridges_exit.json').exists():return
    codes=[p.poll() for p in frozen]
    if all(x is not None for x in codes):
        write(R/'bridges_exit.json',dict(codes=codes,at=time.time()))
        print('BRIDGES',codes,flush=True)
def training(fd,version):
    for mode,d,cards,budget,stall in [('qa',QA,arms,720,600),('train',FIT,arms,7200,650),('evaluate',EV,evalcards,2400,480)]:
        if mode=='evaluate':
            limit=time.monotonic()+300
            while any(x.poll() is None for x in frozen) and time.monotonic()<limit:time.sleep(3)
            run.clean_children([(t,None) for t in frozen if t.poll() is None])
            check_bridges()
        req(db.versions()==version and rt.plan()['total']==124,'frozen assets changed')
        d.mkdir(parents=True)
        write(d/'launch.json',dict(mode=mode,cards=cards,source=FIT.name if mode=='evaluate' else QA.name if mode=='train' else None,
              plan=rt.PLANHASH,ed=rt.EDHASH,code=version,training=mode=='train',started=time.time()))
        if mode=='train':
            admission=read(R/'qualified.json');req(admission['code']==version,'stale QA')
            write(d/'admission.json',admission)
        for which in ([[a] for a in cards] if mode=='evaluate' else [list(cards)]):
            worker_group(mode,d,cards,which,fd,budget,stall)
            if mode=='evaluate':
                req(read(R/'testing'/('k10_'+which[0])/'exit.json')['total']==40,'incomplete evaluation')
        if mode=='qa':crossqa()
        if mode=='train':validate_fit()
        write(d/'exit.json',dict(ok=True,at=time.time()))
        print('FINISHED',mode,time.time(),flush=True)
    write(R/'gpu_done.json',dict(count=40,at=time.time(),status='all workers exited'))
def execute():
    with (R/'control.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mod,ct,job=preflight();version=db.versions()
        write(R/'preflight.json',dict(job=job,before=read(TR/'state.json'),sha=version,plan=rt.PLANHASH,at=time.time(),pid=os.getpid()))
        stopped=None;request=TR/'graceful_stop.request'
        for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,run.request_stop)
        try:
            with contextlib.ExitStack() as stack:
                sixth=locks(stack,[6])[0]
                if job is not None:
                    req(job==read(TR/'job.json'),'owner changed')
                    tick('stopping_trunk')
                    stopped=run.halt(mod,ct)
                    print('STOPPED',stopped['boundary'],flush=True)
                fds={g:mod.lock(stack,g,time.monotonic()+120).fileno() for g in OWNER}
                fds[6]=sixth
                run.wait_idle(mod,120)
                dispatch(fds,version)
        except BaseException:
            write(R/'error.json',dict(trace=traceback.format_exc(),at=time.time()))
            raise
        finally:
            for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,signal.SIG_IGN)
            try:
                if stopped is None and job and request.exists() and request.read_text().strip()==P.name:
                    stopped=read(R/'trunk_stopped.json') if (R/'trunk_stopped.json').exists() else run.confirm_halt(mod,ct,job)
                if stopped:
                    tick('return_trunk')
                    run.resume(mod,stopped)
                    verify(stopped)
                    print('RESTORED',read(R/'verified_resume.json')['first']['update'],flush=True)
                if job is None:write(R/'natural_completion.json',dict(at=time.time()))
                tick('gpu_returned',success=(R/'gpu_done.json').is_file())
            except BaseException:
                write(R/'restore_error.json',dict(trace=traceback.format_exc(),at=time.time()))
                raise
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        mod,ct,job=preflight()
        with contextlib.ExitStack() as stack:locks(stack,[6])
        print('OWNER',job and job['torchrun_pid'],read(TR/'state.json'))
    elif sys.argv[1:]==['go']:execute()
    else:raise ValueError('use check or go')
