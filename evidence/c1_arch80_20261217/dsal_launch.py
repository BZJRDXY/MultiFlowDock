"""Explicit QA / paired run / evaluation launcher. No automatic training. Fail if any device is busy."""
import dsal_base as db
import sys,os,re,contextlib,argparse,time,subprocess,signal
from cross import PATHS
from common import CARDS,locks
from pathlib import Path
def valid(n):
    db.require(bool(re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,39}',n)),'invalid run name')
    return n
def layout(mode):
    if mode=='qa':return {'test':[6]}
    if mode in ['qualify','train']:return {'G':[4,5],'D':[6,7]}
    db.require(mode=='evaluate','invalid mode')
    return {'parent':[4,5,6,7],'G':[4,5,6,7],'D':[4,5,6,7]}
def run(mode,name,prior=None):
    from dsal_runtime import PLANHASH,plan
    db.require(mode in ('qa','qualify','train','evaluate'),'unknown mode')
    train=mode=='train'
    root=db.ROOT/'runs'/valid(name)
    execution='qa' if mode=='qualify' else mode
    cards=layout(mode);devices=sorted(set(sum(cards.values(),[])))
    needed=plan()
    db.require(needed['coverage_pass'] and db.read(db.ROOT/'cpu_tests.json')['updates']==0,'missing bank tests')
    first=None
    if mode in ['train','evaluate']:
        source=db.ROOT/'runs'/valid(prior)
        earlier=db.read(source/'launch.json')
        db.require(earlier['code']==db.versions() and earlier['plan']==PLANHASH and earlier['cards']==layout('train') and db.read(source/'exit.json')['ok'],'stale/missing qualification')
        if train:
            db.require(earlier['mode']=='qa','need multi-device dry-run')
            qa=[db.read(source/k/f'qualification_{j}.json') for k in 'GD' for j in (0,1)]
            first=qa[0]['initial']
            db.require(all(t['initial']==first==t['final'] and t['updates']==0 for t in qa),'dry run changed weights')
        else:
            db.require(earlier['mode']=='train' and all(db.read(source/a/'complete.json')['updates']==200 for a in 'GD'),'missing fitted arms')
    with contextlib.ExitStack() as stack:
        fds=locks(stack,devices)
        root.mkdir(parents=True,exist_ok=False)
        db.write(root/'launch.json',dict(mode=execution,cards=cards,source=prior,plan=PLANHASH,code=db.versions(),training=train,started=time.time()))
        if train:db.write(root/'admission.json',dict(initial=first,qualifier=prior))
        def group(arms):
            procs=[]
            try:
                for a in arms:
                    dest=root/a;dest.mkdir()
                    for rank,card in enumerate(cards[a]):
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[card],DSAL_RANK=str(rank),CUBLAS_WORKSPACE_CONFIG=':4096:8',
                              PYTHONHASHSEED='20260912',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                        out=stack.enter_context((dest/f'rank{rank}.log').open('xb',buffering=0))
                        procs.append(subprocess.Popen([sys.executable,'-B',str(db.HERE/'dsal_worker.py'),execution,a,name],env=env,stdout=out,stderr=subprocess.STDOUT,pass_fds=fds))
                while any(p.poll() is None for p in procs):
                    if any(p.poll() not in (0,None) for p in procs) or (root/'STOP').exists():raise RuntimeError('failed worker or operator stop')
                    time.sleep(2)
                db.require(all(p.returncode==0 for p in procs),'worker exit')
            finally:
                for p in procs:
                    if p.poll() is None:p.terminate()
                for p in procs:
                    try:p.wait(timeout=20)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
        ok=False
        try:
            if mode=='evaluate':
                for arm in cards:group([arm])
            else:group(list(cards))
            ok=True
        finally:db.write(root/'exit.json',dict(ok=ok,ended=time.time(),mode=execution))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['qa','qualify','train','evaluate'])
    p.add_argument('name')
    p.add_argument('--source')
    args=p.parse_args()
    run(args.mode,args.name,args.source)
