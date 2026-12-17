"""Single C2 owner, using the verified Trunk stop, recovery and next-sample checks."""
import contextlib, fcntl, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from c2_freeze import contract
from c2_common import HERE, OUT, DEST, L, db, rt, sha, read, torch, plan, CASES
from c1core import publish
import dsal_control as ctrl
from common import run, locks, CARDS

PLAN='9d025973f5094979f33ac644241e51161de272dccd7b2e66f86d1573f443b836'
EVAL='38788b81383531450bc8ff76075122c4e6304e5058edbd6ff0f3a04b0c443e10'
TR=ctrl.TR
old_versions=db.versions


def versions():
    files=[L.P/f for f in old_versions()]
    files.extend(L.P/f'c1{x}.py' for x in ('core','loss','schedule','score','turn','paths','bank'))
    files.extend(HERE/f'c2_{x}.py' for x in ('common','freeze','training','run','engine','entry','owner','grade','eval','starts'))
    files.extend([Path(run.__file__),Path(rt.sm.__file__),run.LAUNCH])
    return {str(f):sha(f) for f in files}


def stop(folder):
    run.check_stop()
    if any((d/'STOP').exists() for d in (OUT,ctrl.R,folder)):raise InterruptedError('operator stop')


def validate_inputs():
    seal=read(OUT/'sealed50.json');check=read(OUT/'cpu_labels.json');qa=read(OUT/'cpu_backprop.json')
    assert seal['sha']==check['sha']==PLAN==sha(DEST/'full50.json')
    assert seal['evaluation']==EVAL==sha(DEST/'k10.json')
    assert check['tests']==108 and check['updates']==0 and check['maxerr']<.0005
    assert check['code']==sha(HERE/'c2_check.py') and qa['code']==sha(HERE/'c2_training.py')
    assert qa['initial']==qa['final']==ctrl.io.PARENT and not qa['updates']
    assert min([*qa['heads'].values(),*qa['rotation'].values()])>0
    a=contract();prior=plan();test=read(DEST/'k10.json')
    assert a['lr']==1e-5 and a['step0']==385675 and len(a['batches'])==600
    assert a['kind']=='complete_paths_only' and a['architecture']=='A' and a['epochs']==50
    assert len(a['sources'])==36 and len(test)==60 and len({v['q0'] for v in a['sources']+test})==96
    assert sha(db.CKPT)==db.CKHASH==seal['parent'] and sha(rt.sm.__file__)==db.SOURCE
    for x in a['sources']:
        row=x['record'] or prior['bank'][x['base']]
        assert row['sha']==x['digest']==sha(Path(row.get('path') or row['file']))
    for i in CASES:
        train=[v for v in a['sources'] if v['i']==i];ev=[v for v in test if v['i']==i]
        assert len(train)==6 and len(ev)==10 and len({v['goal'] for v in train})==1
        assert len({(v['uid'],v['build']) for v in train+ev})==1
        assert all(len(v['tape'])==20 for v in ev)
    assert all(sha(Path(k))==h for k,h in read(L.R/'bound.json')['digests'].items())


def owned_lock(path,pid):
    stat=path.stat()
    for link in Path(f'/proc/{pid}/fd').iterdir():
        try:
            x=link.stat()
            if (x.st_dev,x.st_ino)!=(stat.st_dev,stat.st_ino):continue
            info=Path(f'/proc/{pid}/fdinfo/{link.name}').read_text()
            if 'FLOCK' in info and 'WRITE' in info:return True
        except FileNotFoundError:pass
    return False


def preflight():
    stop(ctrl.R)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
    assert sha(Path(ctrl.__file__))=='3ccaa7fefae3aaecfbe8193e0a2450ec16edf8c8e4aa0d53e96e1665f079b692'
    assert sha(Path(run.__file__))=='596595696a756295eac9bd4c0f81816e8508e36acc0616b41d07afe97b62a244'
    assert sha(run.LAUNCH)=='8cae1d64e998d28b5c43a6d2b6929d77db0f24469952ca0b88a54507442d09d4'
    assert not (ctrl.R/'preflight.json').exists() and shutil.disk_usage(OUT).free>40*1024**3
    for d in OUT.glob('job[0-9]*'):
        if d!=ctrl.R and (d/'preflight.json').exists():raise RuntimeError(('prior transaction',d))
    validate_inputs()
    mod=run.import_launch();ct=read(TR/'contract.json');mod.validate_contract(ct)
    assert mod.GPUS==ctrl.OWNER and mod.EPOCHS==70 and mod.GPU_LOCKS==run.LOCKS
    assert sha(run.LAUNCH.parent/'worker.py')==ct['worker_sha256'] and sha(ct['population_entry'])==ct['rows_sha256']
    job=read(TR/'job.json');dev,apps=run.snapshot(mod)
    if (TR/'completion.json').exists():
        done=read(TR/'completion.json')
        assert done['epoch']==70 and done['reason']!='USER_STOP' and not any(run.live(job[k]) for k in ('torchrun_pid','supervisor_pid'))
        assert all(mod.idle(dev,apps,g) for g in ctrl.OWNER)
        return mod,ct,None
    run.owner(mod,job,apps)
    assert all(not (TR/k).exists() for k in ('graceful_stop.request','controller_completion.json'))
    assert all(Path(f'/proc/{p}').stat().st_uid==os.getuid() for g in ctrl.OWNER for p in apps[g])
    assert owned_lock(mod.AUDIT/'writer.lock',job['supervisor_pid'])
    assert all(owned_lock(run.LOCKS/f'gpu{g}.lock',job['supervisor_pid']) for g in ctrl.OWNER)
    assert read(TR/'state.json')['status']=='TRAINING'
    assert os.path.samefile(TR/'training_state_latest.pt',mod.PROTECTED/'training_state_latest.pt')
    return mod,ct,job


def sixth(stack,cards):
    # Never wait for or disturb an occupied optional GPU. Three ranks still sum six states.
    assert cards==[6]
    with contextlib.ExitStack() as attempt:
        try:fds=locks(attempt,cards)
        except (BlockingIOError,RuntimeError):return (None,)
        stack.enter_context(attempt.pop_all())
        return fds


def cpu(mode):
    return run.launch([sys.executable,'-Bu',HERE/'c2_eval.py',mode,ctrl.R.name],
                      ctrl.R/f'{mode}.log',os.environ.copy())


def verify_first(d,world):
    rec=[read(d/f'first_{r}.json') for r in range(world)]
    assert all(v==rec[0] for v in rec) and rec[0]['cursor']==0 and rec[0]['plan']==PLAN
    sig=rec[0]['signature'];log=read(d/'steps/0001.json')
    assert log['first_state']==sig and sig['steps']==[385676] and log['optimizer']==385676
    assert sig['model']!=ctrl.io.PARENT_MODEL and sig['optimizer']!=read(d/'initial.json')['initial']['optimizer']
    assert [e['slot'] for e in log['rows']]==contract()['batches'][0]
    assert log['preclip']>0 and sum(log['rotation_delta'].values())>0
    publish(d/'verified_first.json',dict(before=385675,after=385676,signature=sig,world=world,at=time.time()))


def group(mode,fds,version):
    assert versions()==version and sha(DEST/'full50.json')==PLAN and sha(DEST/'k10.json')==EVAL
    d=ctrl.R/mode;d.mkdir();stop(d)
    cards=sorted(fds);world=len(cards);workers=[]
    spec=dict(mode=mode,cards=cards,world=world,versions=version,plan=PLAN,eval=EVAL,started=time.time(),
              parent=db.CKHASH,decoder=db.DEC,batch=6,lr=1e-5,precision='BF16',reduce='Gloo SUM',clip=1.,
              steps=600 if mode=='fit' else 0,skip=False,coeff=contract()['coef'])
    publish(d/'launch.json',spec)
    last=t0=time.monotonic();prev=None
    try:
        for rank,g in enumerate(cards):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[g],C2_RUN_MODE=mode,CUBLAS_WORKSPACE_CONFIG=':4096:8',
                     PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONUNBUFFERED='1')
            workers.append(run.launch([sys.executable,'-Bu',HERE/'c2_entry.py',d,rank],d/f'rank{rank}.log',env,(fds[g],)))
        pids=[p.pid for p in workers]
        publish(d/'pids.json',dict(pids=pids,at=time.time()))
        while True:
            stop(d);codes=[p.poll() for p in workers];now=time.monotonic()
            if any(x not in (None,0) for x in codes):raise RuntimeError((mode,codes))
            if mode=='fit':
                n=len(list((d/'steps').glob('*.json')))
                if n and not (d/'verified_first.json').exists() and all((d/f'first_{r}.json').exists() for r in range(world)):
                    verify_first(d,world)
            elif mode=='qa':n=len(list(d.glob('qa_*.json')))
            else:n=len(list((d/'cases').glob('*.json')))
            if n!=prev:
                last=now;prev=n;ctrl.tick(mode,count=n,elapsed=now-t0,cards=cards,codes=codes)
            if all(x==0 for x in codes):break
            if now-last>840 or now-t0>(21600 if mode=='fit' else 5400):raise TimeoutError((mode,n))
            if shutil.disk_usage(OUT).free<20*1024**3:raise RuntimeError('low disk')
            time.sleep(2)
    finally:
        run.clean_children([(p,None) for p in workers if p.poll() is None or run.group_exists(p.pid)])
        assert all(p.poll() is not None and not run.group_exists(p.pid) for p in workers)
    assert all(read(d/f'rank{r}.json')['pid']==pids[r] for r in range(world))
    if mode=='qa':
        qa=[read(d/f'qa_{r}.json') for r in range(world)]
        assert all(q['steps']==0 and q['initial']==q['final']==qa[0]['initial'] and q['plan']==PLAN
                   and q['logs']==qa[0]['logs'] and len(q['logs'])==2 for q in qa)
        assert any(row['end_count'] for row in qa[0]['logs'])
        model=qa[0]['initial']['model'];assert model==ctrl.io.PARENT_MODEL
    elif mode=='fit':
        done=read(d/'complete.json');assert n==done['steps']==600 and done['epochs']==50 and done['seen']==3600
        assert read(d/'verified_first.json')['world']==world and done['signature']['steps']==[386275]
        assert read(d/'initial.json')['initial']==read(ctrl.R/'qa/qa_0.json')['initial']
        meta=read(d/'epoch50.json');assert meta['sha']==sha(d/'epoch50.pt') and meta['signature']==done['signature']
        assert all((d/f'epoch{ep:02d}.json').exists() for ep in range(5,51,5))
        model=done['signature']['model']
    else:
        model=ctrl.io.PARENT_MODEL if mode=='parent' else read(ctrl.R/'fit/exit.json')['model']
        assert n==60 and sorted(j for r in range(world) for j in read(d/f'done_{r}.json')['indices'])==list(range(60))
        for j,t in enumerate(read(DEST/'k10.json')):
            row=read(d/f'cases/{j:02d}.json')
            assert all(row[k]==v for k,v in t.items()) and row['model']==model and row['arm']==mode
            assert row['sha']==sha(d/f'{j:02d}.pt') and row['decoder']==db.DEC
    publish(d/'exit.json',dict(ok=True,at=time.time(),model=model,count=n,codes=codes,world=world))
    print('FINISHED',mode,n,time.time(),flush=True)


def dispatch(fds,version):
    fds={g:f for g,f in fds.items() if f is not None}
    assert sorted(fds) in ([4,5,7],[4,5,6,7])
    publish(ctrl.R/'devices.json',dict(cards=sorted(fds),time=time.time(),optional6=6 in fds))
    group('parent',fds,version)
    ctrl.tick('quick_gate');p=cpu('quick')
    try:
        end=time.monotonic()+900
        while p.poll() is None:
            stop(ctrl.R)
            if time.monotonic()>end:raise TimeoutError('parent gate')
            time.sleep(2)
        assert p.returncode==0
    finally:
        if p.poll() is None:run.clean_children([(p,None)])
    gate=read(ctrl.R/'gate.json');assert gate['n']==60
    if gate['proceed']:
        for mode in ('qa','fit','tuned'):group(mode,fds,version)
    publish(ctrl.R/'gpu_done.json',dict(count=120 if gate['proceed'] else 60,at=time.time(),cards=sorted(fds),
                                       trained=gate['proceed'],status='all workers exited'))


def guarded_resume(mod,stopped):
    if (ctrl.R/'NO_RESUME').exists() or (OUT/'NO_RESUME').exists():
        raise InterruptedError('superseding stop: Trunk remains stopped')
    assert read(TR/'job.json')==stopped['job'] and not run.live(stopped['job']['supervisor_pid'])
    assert (TR/'graceful_stop.request').read_text().strip()==HERE.name
    assert sha(stopped['checkpoint'])==stopped['sha256']
    resume_trunk(mod,stopped)


resume_trunk=run.resume


def main():
    mode,name=sys.argv[1:]
    assert name.startswith('job') and name[3:].isdigit() and Path.cwd()==HERE
    ctrl.R=run.OUT=OUT/name;ctrl.P=run.ROOT=HERE
    ctrl.preflight=preflight;ctrl.dispatch=dispatch;ctrl.locks=sixth
    run.resume=guarded_resume;db.versions=versions;rt.PLANHASH=PLAN
    if mode=='check':
        mod,ct,job=preflight()
        with contextlib.ExitStack() as stack:
            optional=sixth(stack,[6])[0] is not None
        print(dict(trunk=job and job['torchrun_pid'],sixth_idle=optional,state=read(TR/'state.json'),
                   files=len(versions()),free_GiB=shutil.disk_usage(OUT).free//1024**3,plan=PLAN))
    elif mode=='start':
        preflight();ctrl.R.mkdir()
        p=run.launch([sys.executable,'-Bu',Path(__file__),'own',name],ctrl.R/'controller.log',os.environ.copy())
        print('controller',p.pid,ctrl.R)
    elif mode=='own':
        try:
            with (OUT/'owner.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                ctrl.execute()
                assert (ctrl.R/'verified_resume.json').exists() or (ctrl.R/'natural_completion.json').exists()
                p=cpu('full');publish(ctrl.R/'cpu_started.json',dict(pid=p.pid,at=time.time()))
                result=p.wait()
                publish(ctrl.R/'cpu_exit.json',dict(code=result,at=time.time()))
                assert result==0
        except BaseException:
            publish(ctrl.R/'owner_error.json',dict(at=time.time(),trace=traceback.format_exc()))
            raise
    else:raise ValueError(mode)


if __name__=='__main__':main()
