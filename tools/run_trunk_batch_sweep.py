"""Sequential GPU3-only bounded batch/memory sweep; no long training."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fp32-oom-retry',action='store_true')
    p.add_argument('--ids',nargs='+');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[1]
    population=Path('/data/exp/users/wuzheyu/datasets/cache/trunk_all_multichain_20261117')
    panels={'small':['3bxe','4n8q','5n1z','3tnh'],
            'medium':['2tsr','1jlx','1rhu','3jzf'],
            'large':['5i94','4p02','1z6q','1dub']}
    cases=[]
    for kind,ids in panels.items():
        cases.append(dict(name=kind+'_B1_bf16',ids=ids,batch=1,precision='bf16'))
        for batch in (1,2,4):cases.append(dict(name=kind+f'_B{batch}_fp32',ids=ids,batch=batch,precision='fp32'))
    # Each extreme is included, never excluded on account of denoiser history.
    for sample in ('3cf1','3gxz','2br8','4kmu','4kn7'):
        cases.append(dict(name=sample+'_B1_bf16',ids=[sample],batch=1,precision='bf16'))
    for sample in ('4kmu','4kn7'):
        cases.append(dict(name=sample+'_B1_bf16_offload',ids=[sample],batch=1,precision='bf16',offload=True,recompute=True))
    if a.fp32_oom_retry:
        cases=[dict(name=name+'_fp32_retry',ids=[name],batch=1,precision='fp32',oom_retry=True,regularized=True)
            for name in ('1p2g','2br8','1orw','3gxz','4kmu','4kn7','3cf1')]
        if a.ids:
            if not set(a.ids).issubset({c['ids'][0] for c in cases}):raise ValueError('UNKNOWN_BOUNDARY_ID')
            cases=[c for c in cases if c['ids'][0] in a.ids]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-d4cec2ba-5995-0bef-cbb2-228c9ebb3521',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    results=[]
    for case in cases:
        out=a.output/case['name']
        command=[sys.executable,'-u',str(source/'tools/benchmark_retained_true_batch.py'),
            '--population',str(population),'--output',str(out),'--ids',*case['ids'],
            '--batch',str(case['batch']),'--precision',case['precision'],'--iterations','1' if a.fp32_oom_retry else '2']
        for flag in ('offload','recompute','oom_retry','regularized'):
            if case.get(flag):command.append('--'+flag.replace('_','-'))
        (a.output/'state.json').write_text(json.dumps(dict(status='RUNNING',case=case,completed=len(results))))
        with (a.output/(case['name']+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
            rc=child.wait()
        path=out/('completion.json' if rc==0 else 'failure.json')
        result=json.loads(path.read_text()) if path.exists() else dict(status='NO_RECEIPT',returncode=rc)
        results.append(dict(case=case,result=result));(a.output/'results.json').write_text(json.dumps(results,indent=2))
        if rc and not any(x in str(result.get('error','')) for x in ('OutOfMemoryError','out of memory')):
            (a.output/'failure.json').write_text(json.dumps(dict(case=case,error=result),indent=2));return rc
    (a.output/'completion.json').write_text(json.dumps(dict(status='BATCH_SWEEP_COMPLETE',cases=len(results),formal_updates=0),indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
