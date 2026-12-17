"""Read-only observation of the job, including any failure and handback."""
import json, os, shutil, sys, time
from pathlib import Path
from statistics import mean

base=Path('/data/exp/users/wuzheyu/outputs')
root=base/'evaluations'/Path(__file__).resolve().parent.name/sys.argv[1]
tr=base/'trunk_joint_fullpt38598_gpu457_extend70_20261213_2325'
assert root.name.startswith('job') and root.name[3:].isdigit()


def read(p):return json.loads(p.read_bytes())
def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def snapshot():
    p=read(root/'progress.json');stage=p['stage'];folder=root/stage
    out=dict(stage=stage,n=p.get('count'),age=round(time.time()-p['time']),owner=live(read(root/'preflight.json')['pid']),
             free_GiB=shutil.disk_usage(root).free//1024**3,clock=time.strftime('%H:%M:%S'))
    for e in ['error','restore_error','owner_error']:
        if (root/f'{e}.json').exists():out[e]=read(root/f'{e}.json')['trace'][-500:]
    if (folder/'pids.json').exists():out['workers']=[live(v) for v in read(folder/'pids.json')['pids']]
    if (root/'gate.json').exists():
        g=read(root/'gate.json');out['gate']={k:g[k] for k in ('position','gap','proceed')}
    if stage=='fit':
        paths=sorted((folder/'steps').glob('*.json'))
        if paths:
            rr=[read(v) for v in paths[-12:]];last=rr[-1]
            rows=[r for v in rr for r in v['rows']];end=[v for v in rows if v['slot']['k']==19]
            out.update(n=last['step'],opt=last['optimizer'],completed_epochs=last['step']//12,
                       clip=sum(r['preclip']>1 for r in rr),loss=round(mean(r['total'] for r in rows),5),
                       turn=round(mean(r['turn'] for r in rows),5),end=round(mean(r['end'] for r in end),5) if end else None,
                       secs=round(mean(v['seconds'] for v in rr),2),saved=len(list(folder.glob('epoch*.json'))))
    if (root/'verified_resume.json').exists():
        out.update(resumed=read(root/'verified_resume.json')['first']['update'],trunk=read(tr/'state.json'))
    if (root/'cpu_started.json').exists():
        out.update(scored=len(list((root/'scores').glob('*/*.json'))),errors=len(list((root/'score_errors').glob('*.json'))))
    if (root/'cpu_exit.json').exists():out.update(cpu_exit=read(root/'cpu_exit.json')['code'])
    return out


limit=time.monotonic()+(int(sys.argv[2]) if len(sys.argv)>2 else 0)
initial=read(root/'progress.json')['stage']
while True:
    s=snapshot()
    if (s['stage']!=initial or not s['owner'] or time.monotonic()>=limit or 'cpu_exit' in s or
        any(k.endswith('error') for k in s) or (s.get('n') and len(sys.argv)>3 and s['n']>=int(sys.argv[3]))):break
    time.sleep(4)
print(json.dumps(s))
