"""Pin committed research checkpoints by inode before the worker rotates resume.pt."""
import fcntl,json,os,subprocess,sys,time,shutil
from pathlib import Path
R=Path(os.environ['TMPDIR']).parent;P=Path(__file__).resolve().parent


def pin(job,arm):
    src=job/'train'/arm;folder=job/'tracking'/arm;folder.mkdir(exist_ok=True,parents=True)
    for f in [src/'first_seen.pt',*sorted(src.glob('step*.pt')),src/'resume.pt']:
        if not f.is_file():continue
        fd=os.open(f,os.O_RDONLY)
        try:
            stat=os.fstat(fd);dest=folder/f'snap_{stat.st_ino}.pt'
            if dest.exists():continue
            if shutil.disk_usage(R).free<75*1024**3:raise RuntimeError('storage guard')
            if f.stat().st_ino!=stat.st_ino:continue
            os.link(f,dest);assert dest.stat().st_ino==stat.st_ino
            print('pinned',arm,f.name,dest.name,stat.st_size,time.time(),flush=True)
        finally:os.close(fd)


def collect(job):
    root=job/'tracking';root.mkdir(exist_ok=True)
    with (root/'pin.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        while True:
            for arm in 'AB':pin(job,arm)
            if (job/'train/exit.json').exists() or (job/'error.json').exists():break
            if time.monotonic()-start>22000:raise TimeoutError('no exit receipt')
            time.sleep(15)
        print('finished',time.time(),flush=True)


if __name__=='__main__':
    mode,name=sys.argv[1:];job=R/name
    assert job.parent==R and name.startswith('job') and (job/'preflight.json').exists() and not os.environ['CUDA_VISIBLE_DEVICES']
    if mode=='start':
        with (job/f'track_{time.time_ns()}.log').open('xb') as fp:
            proc=subprocess.Popen([sys.executable,'-Bu',str(P/'c1trace.py'),'watch',name],cwd=P,stdin=subprocess.DEVNULL,
                                  stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            print(proc.pid,fp.name)
    elif mode=='watch':collect(job)
    else:raise ValueError(mode)
