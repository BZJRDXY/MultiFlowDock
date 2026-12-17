"""Fresh CPU process for either the parent gate or post-generation official scoring."""
import fcntl, multiprocessing, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import c2_grade as grade
from c1core import publish
from dsal_io import PARENT_MODEL
from c2_common import CASES, OUT, DEST, read, sha, torch


def one(job):
    root,phase,index,model,full=job
    target=root/('scores' if full else 'quick')/phase/f'{index:02d}.json'
    if target.exists():
        row=read(target)
        assert row['model']==model and row['sha']==sha(root/phase/f'{index:02d}.pt')
        return row
    for trial in range(1,4):
        failure=root/'score_errors'/f'{phase}_{index:02d}_{trial}_{int(full)}.json'
        if failure.exists():continue
        try:
            row=grade.score(root/phase,phase,index,model,trial=trial,full=full)
            if full:
                assert not row['problems'] and row['pb'] is not None and row['f1'] is not None
                assert row['path']['replay']<.0005
                for key,events in grade.original.b.native(Path(row['directory'])).items():
                    added=[v for v in events.values() if v['new']]
                    row[key+'_zones']={r:sum(t['absolute'] for t in added if t['region']==r)
                                      for r in {'R5','boundary',*(t['region'] for t in added)}}
            publish(target,row)
            print(phase,index,round(row['pose'],3),row.get('joint'),flush=True)
            return row
        except Exception:
            publish(failure,dict(trace=traceback.format_exc(),at=time.time()))
            if trial==3 or not full:raise
    raise RuntimeError(str(target))


def main():
    mode,name=sys.argv[1:];root=OUT/name
    assert name.startswith('job') and name[3:].isdigit() and root.parent==OUT
    assert not torch.cuda.is_initialized() and grade.original.b.folder(1014)==OUT/'s1014'
    if mode=='check':
        assert len(read(DEST/'k10.json'))==60
        print('CPU scorer ready');return
    assert mode in ('quick','full')
    full=mode=='full';phase_models={'parent':PARENT_MODEL}
    if full:
        receipt=read(root/'gpu_done.json')
        if receipt['count']==120:phase_models['tuned']=read(root/'fit/complete.json')['signature']['model']
        else:assert receipt['count']==60 and not read(root/'gate.json')['proceed']
    for phase,model in phase_models.items():
        assert read(root/phase/'exit.json')['model']==model
    jobs=[(root,phase,j,model,full) for phase,model in phase_models.items() for j in range(60)]
    with (root/f'{mode}.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork')) as pool:
            rows=list(pool.map(one,jobs))
        assert len(rows)==len(jobs) and not torch.cuda.is_initialized()
        if full:
            publish(root/'scored.json',dict(models=phase_models,n=len(rows),at=time.time()))
            return
        def group(rr):
            return dict(n=len(rr),position=sum(r['pose']<2 for r in rr),gap=sum(r['orientation_gap'] for r in rr),
                        turn_gain=mean(r['turn']['improvement'] for r in rr),pose=mean(r['pose'] for r in rr))
        gate=group(rows)
        gate.update(systems={name:group([r for r in rows if r['i']==i]) for i,name in CASES.items()},
                    proceed=not (gate['position']==60 and gate['gap']==0),at=time.time())
        publish(root/'gate.json',gate);print(gate)


if __name__=='__main__':main()
