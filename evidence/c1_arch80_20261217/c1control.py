"""Use the existing Trunk transaction, with an independent C1 job and receipts."""
import contextlib,fcntl,shutil,subprocess,traceback
from c1core import *
import c1loss as L
import c1worker
import dsal_control as ctrl
from common import locks,CARDS,run

CARDS_BY_ARM={'A':[4,5],'B':[6,7]}
TR=ctrl.TR
QA=R/'qa_1797441310638887145.json'
base_versions=db.versions


def versions():
    return {**base_versions(),**{name:sha(P/name) for name in [
        'c1core.py','c1schedule.py','c1solve.py','c1graph.py','c1model.py','c1loss.py','c1engine.py','c1worker.py','c1control.py']}}


def preflight():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
    assert sha(run.LAUNCH)=='8cae1d64e998d28b5c43a6d2b6929d77db0f24469952ca0b88a54507442d09d4'
    mod=run.import_launch();ct=read(TR/'contract.json');mod.validate_contract(ct)
    assert mod.GPUS==ctrl.OWNER and mod.EPOCHS==70 and sha(run.LAUNCH.parent/'worker.py')==ct['worker_sha256']
    assert sha(Path(ct['population_entry']))==ct['rows_sha256'] and shutil.disk_usage(R).free>35*1024**3
    assert not (R/'STOP').exists() and not (ctrl.R/'preflight.json').exists()
    qa=read(QA);assert qa['updates']==0 and qa['model']==75143670 and len(qa['tests'])==4
    assert qa['init']==read(R/'cpu_model.json')['common']
    assert all(v['norm']>0 and max(v['rec'] or [0])<=1.e-5 for v in qa['tests'])
    a=L.plan();assert len(a['batches'])==600 and len(a['active'])==714
    assert all(sha(Path(r['file']))==r['sha'] for r in a['bank'])
    assert all(sha(Path(k))==h for k,h in read(R/'bound.json')['digests'].items())
    for prev in R.glob('job*'):
        if prev==ctrl.R:continue
        if (prev/'gpu_done.json').exists():raise RuntimeError('completed run exists')
        if (prev/'trunk_stop_intent.json').exists():assert (prev/'verified_resume.json').exists()
    job=read(TR/'job.json');dev,apps=run.snapshot(mod)
    if (TR/'completion.json').exists():
        done=read(TR/'completion.json')
        assert done['epoch']==70 and done['reason']!='USER_STOP' and not any(run.live(job[k]) for k in ('torchrun_pid','supervisor_pid'))
        job=None
    else:
        run.owner(mod,job,apps)
        assert all(not (TR/k).exists() for k in ['graceful_stop.request','controller_completion.json'])
        assert all(Path(f'/proc/{pid}').owner()==Path.home().owner() for g in ctrl.OWNER for pid in apps[g])
        assert read(TR/'state.json')['status']=='TRAINING'
    return mod,ct,job


def workers(mode,folder,fd,version):
    folder.mkdir();a=L.plan();procs=[];t0=last=time.monotonic();old=None
    meta=dict(mode=mode,cards=CARDS_BY_ARM,plan=L.PLAN,shared=read(QA)['init'],code=version,
              eval=a['evaluation'],inputs=a['inputs'],fit={k:str(ctrl.R/'train'/k) for k in 'AB'},
              from_scratch=True,batch=6,world=2,steps=600,epochs=100,optimizer='AdamW',lr=.0001,wd=.01,
              clip=1,warmup=20,coeff=L.COEFF,dropout=False,precision='autocast_bf16_backbone_fp32_adapter',
              skip_allowed=False,training=mode=='train',at=time.time())
    if source:
        meta['from']=source;meta['from_scratch']=False
    publish(folder/'launch.json',meta)
    assert versions()==version
    try:
        for arm,cards in CARDS_BY_ARM.items():
            d=folder/arm;d.mkdir()
            for rank,g in enumerate(cards):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[g],C1_RANK=str(rank),CUBLAS_WORKSPACE_CONFIG=':4096:8',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
                procs.append(run.launch([sys.executable,'-B',P/'c1worker.py',mode,arm,folder],d/f'rank{rank}.log',env,(fd[g],)))
        publish(folder/'pids.json',dict(pids=[p.pid for p in procs],at=time.time()))
        unit='steps' if mode=='train' else 'cases'
        while True:
            run.check_stop()
            if any((u/'STOP').exists() for u in (folder,R,ctrl.R)):raise InterruptedError('operator stop')
            codes=[t.poll() for t in procs];now=time.monotonic()
            if any(x not in (0,None) for x in codes):raise RuntimeError((mode,codes))
            sizes={arm:len(list((folder/arm/unit).glob('*.json'))) for arm in CARDS_BY_ARM}
            if sizes!=old:
                old=sizes;last=now
                ctrl.tick(mode,count=sizes,elapsed=now-t0,codes=codes)
            if all(x==0 for x in codes):break
            if now-last>840 or now-t0>(21600 if mode=='train' else 5400):raise TimeoutError((mode,sizes))
            time.sleep(3)
    finally:
        run.clean_children([(t,None) for t in procs if t.poll() is None])
        assert all(t.poll() is not None and not run.group_exists(t.pid) for t in procs)
    for arm in CARDS_BY_ARM:
        d=folder/arm
        if mode=='train':
            assert read(d/'complete.json')['steps']==600
            assert read(d/'first_0.json')['model']==read(d/'first_1.json')['model']
            assert read(d/'steps/600.json')['seen']==3600
            assert read(d/'epoch100.json')['digest']==sha(d/'step600.pt')
        else:
            assert sorted(sum((read(d/f'finished_{r}.json')['done'] for r in (0,1)),[]))==list(range(60))
            for j,rec in enumerate(read(D/'evaluation.json')):
                row=read(d/'cases'/f'{j:02d}.json')
                assert all(row[k]==v for k,v in rec.items()) and row['arm']==arm
    publish(folder/'exit.json',dict(ok=True,at=time.time(),count=sizes))


def dispatch(fd,version):
    for mode in ['train','infer']:
        workers(mode,ctrl.R/mode,fd,version);print('FINISHED',mode,time.time(),flush=True)
    publish(ctrl.R/'gpu_done.json',dict(count=120,at=time.time(),status='all workers exited'))


def configure(name):
    assert name.startswith('job') and name[3:].isdigit();ctrl.R=R/name;run.OUT=ctrl.R
    ctrl.preflight=preflight;ctrl.dispatch=dispatch;db.versions=versions;rt.PLANHASH=L.PLAN


def latest(prev):
    assert prev.startswith('job') and prev[3:].isdigit()
    result={}
    for arm in 'AB':
        d=R/prev/'train'/arm;files=[*d.glob('step*.pt'),*d.glob('resume.pt')]
        assert files;f=max(files,key=lambda x:x.stat().st_mtime_ns);state=rt.load_st(f)
        assert state['arm']==arm and state['step']<600 and state['plan']==L.PLAN
        result[arm]=str(f)
    return result


if __name__=='__main__':
    mode,name,*prev=sys.argv[1:];configure(name);source=latest(prev[0]) if prev else {}
    if mode=='check':
        mod,ct,job=preflight()
        with contextlib.ExitStack() as stack:locks(stack,[6])
        print('ready',job and job['torchrun_pid'],read(TR/'state.json'),versions()['c1worker.py'])
    elif mode=='start':
        ctrl.R.mkdir();cmd=[sys.executable,'-Bu',Path(__file__),'run',name,*prev]
        proc=run.launch(cmd,ctrl.R/'controller.log',os.environ.copy());print('controller',proc.pid,ctrl.R)
    elif mode=='run':
        with (R/'owner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ctrl.execute()
    else:raise ValueError(mode)
