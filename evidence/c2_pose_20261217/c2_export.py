"""Export CPU-readable C2 receipts, not training inputs, official weights or raw coordinates."""
from pathlib import Path
import hashlib, json, os, sys, time, zipfile

here=Path(__file__).resolve().parent
out=Path('/data/exp/users/wuzheyu/outputs/evaluations')/here.name


def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())


def export(job):
    root=out/job
    assert job.startswith('job') and job[3:].isdigit() and read(root/'cpu_exit.json')['code']==0
    assert (root/'verified_resume.json').exists() or (root/'natural_completion.json').exists()
    gate=read(root/'gate.json');n=120 if gate['proceed'] else 60
    assert read(root/'scored.json')['n']==read(root/'gpu_done.json')['count']==n
    assert (root/'results.json').exists() and len(list((root/'scores').glob('*/*.json')))==n
    if gate['proceed']:
        assert len(list((root/'fit/steps').glob('*.json')))==600
        assert all((root/f'tracking/{kind}_{ep:02d}.json').exists() for kind in ('tensors','modules') for ep in range(5,51,5))
        assert (root/'fit_report.json').exists() and len(read(root/'paired.json'))==60
    files={p.relative_to(out).as_posix():p for p in root.rglob('*.json') if p.name!='progress.json'}
    for f in ('sealed50.json','cpu_labels.json','cpu_backprop.json'):files[f]=out/f
    for f,h in read(root/'preflight.json')['sha'].items():
        path=Path(f);assert digest(path)==h
        if path.parent==here:files['src/'+path.name]=path
    for f in ['c2_params.py','c2_summary.py','c2_status.py','c2_export.py','handoff_6b65a756.py.orig']:
        files['src/'+f]=here/f
    for key,path in list(files.items()):
        assert path.is_file() and not path.is_symlink() and '..' not in key and not key.startswith('/')
    sums={k:digest(f) for k,f in files.items()}
    tar=out/f'{job}_evidence.zip';tmp=out/f'.{tar.name}.{time.time_ns()}'
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for key,p in sorted(files.items()):z.write(p,key)
        z.writestr('digests.json',json.dumps(sums,sort_keys=True,indent=1))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(key)).hexdigest()==h for key,h in sums.items())
    os.link(tmp,tar);tmp.unlink()
    print(len(files),tar.stat().st_size,digest(tar))


if __name__=='__main__':export(sys.argv[1])
