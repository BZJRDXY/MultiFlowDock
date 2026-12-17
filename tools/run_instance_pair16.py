"""Bounded matched 16-case experiment; two independent arms, common scoring.

Requires prepared version-bound recipes. No data mutation, tuning or retries.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]


def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False));t.replace(p)


def evaluate(root,gpu=0,problem_count=9):
    # CPU construction followed by an explicitly leased evaluation GPU0.
    import fcntl
    from train_retained_fit100_ddp import GPU_UUIDS
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUIDS[gpu]
    import torch
    from train_retained_fit100_ddp import load_model,summary
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_retained_multi_reference import loss_for
    from multiflowdock.train.static_dp53 import DP53LossWeights
    from static_trunk_v5_audit_utils import autocast_context
    device=torch.device('cuda:0');torch.set_num_threads(1)
    with ExitStack() as stack:
        lock=stack.enter_context(Path(f'/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks/gpu{gpu}.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        observed=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        uuid,memory,utilization=[x.strip() for x in observed.split(',')]
        if uuid!=GPU_UUIDS[gpu] or float(memory)>128 or float(utilization)!=0:raise RuntimeError('EVALUATION_GPU_NOT_IDLE')
        recipe=json.loads((root/'B_recipe.json').read_text())
        rows=json.loads(Path(recipe['panel']).read_text())['training']
        model,cfg,_=load_model(recipe,device)
        data=InstanceReferenceData(rows,device,cfg,workers=4,cache_entries=16,equivalent_samples={},instance_reference_policies=recipe['instance_reference_policies'])
        outputs={}
        try:
            for arm in ('A','B'):
                saved=torch.load(root/arm/'training/training_state_latest.pt',map_location='cpu',mmap=True,weights_only=False)
                if saved['updates']!=recipe['epochs']*len(rows) or saved['epoch']!=recipe['epochs']:raise RuntimeError('ARM_NOT_COMPLETE')
                model.load_state_dict(saved['model'],strict=True);del saved
                model.set_phase('joint');model.eval();results=[]
                for i,row in enumerate(rows):
                    kwargs,_=data.forward_inputs(i)
                    with torch.no_grad(),autocast_context(device):
                        pred=model(**kwargs,seed_generator=torch.Generator(device=device).manual_seed(20261112+i))
                    legacy,x,y=data.loss_inputs(i)
                    with torch.no_grad():
                        _,_,metrics,_=loss_for(pred,x,y,DP53LossWeights(1,1,1,1),legacy=legacy,cfg=cfg)
                        queries=[]
                        for name,seed in data.diagnostic_seeds(i,pred.seed_index):
                            with autocast_context(device):alternative=model(**kwargs,instance_seed_index=seed)
                            _,_,other,_=loss_for(alternative,x,y,DP53LossWeights(1,1,1,1),legacy=legacy,cfg=cfg)
                            other.update(id=name,raw_changed=not torch.equal(pred.pocket_res_mask,alternative.pocket_res_mask),
                                predicted_indices=alternative.pocket_res_mask.nonzero().flatten().tolist())
                            queries.append(other)
                    metrics['queries']=queries
                    results.append(dict(id=row['id'],UID=row['UID'],metrics=metrics,
                        predicted_indices=pred.pocket_res_mask.nonzero().flatten().tolist()))
                    put(root/f'matched_{arm}.json',results)
                outputs[arm]=dict(all=summary(results),problem=summary(results[:problem_count]),control=summary(results[problem_count:]))
            put(root/'matched_summary.json',outputs)
        finally:data._executor.shutdown(wait=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--train-gpus',nargs=2,type=int,default=[2,3],choices=(2,3,4))
    p.add_argument('--eval-gpu',type=int,default=0,choices=(0,1,2,3,4))
    p.add_argument('--problem-count',type=int,default=9);a=p.parse_args();root=a.root
    if len(set(a.train_gpus))!=2:raise ValueError('TWO_DISTINCT_TRAIN_GPUS_REQUIRED')
    recipe=json.loads((root/'B_recipe.json').read_text());n=len(json.loads(Path(recipe['panel']).read_text())['training'])
    if not 0<a.problem_count<n:raise ValueError('PROBLEM_CONTROL_COUNTS_INVALID')
    expected_updates=recipe['epochs']*n
    import fcntl
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'launch.json').exists():raise ValueError('ONE_SHOT_ALREADY_LAUNCHED')
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        put(root/'launch.json',dict(pid=os.getpid(),source=str(ROOT),start=time.time(),epochs=recipe['epochs'],updates_per_arm=expected_updates,train_gpus=a.train_gpus,eval_gpu=a.eval_gpu,problem_count=a.problem_count))
        children=[]
        try:
            for arm in ('A','B'):(root/arm).mkdir()
            with (root/'qualification.log').open('w') as log:
                q=subprocess.run([sys.executable,'-u',str(ROOT/'tools/check_dp53_course_gpu2.py'),'--recipe',str(root/'B_recipe.json'),'--device','gpu'+str(a.train_gpus[0])],env=env,stdout=log,stderr=subprocess.STDOUT)
            if q.returncode:raise RuntimeError('GPU_QUALIFICATION_FAILED')
            with ExitStack() as stack:
                for arm,gpu in zip(('A','B'),('gpu'+str(i) for i in a.train_gpus)):
                    log=stack.enter_context((root/f'{arm}.log').open('w'))
                    children.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/train_static_dp53.py'),
                        '--recipe',str(root/f'{arm}_recipe.json'),'--device',gpu],env=env,stdout=log,stderr=subprocess.STDOUT))
                put(root/'state.json',dict(status='TRAINING',pids=[c.pid for c in children]))
                while any(c.poll() is None for c in children):
                    if any(c.poll() not in (None,0) for c in children):raise RuntimeError('ARM_FAILED')
                    time.sleep(3)
            for arm in ('A','B'):
                c=json.loads((root/arm/'training/completion.json').read_text())
                if c['updates']!=expected_updates or c.get('pending_evaluation') is not None:raise RuntimeError('ARM_BUDGET_NOT_COMPLETED')
            put(root/'state.json',dict(status='MATCHED_EVALUATION'))
            evaluate(root,a.eval_gpu,a.problem_count)
            put(root/'completion.json',dict(status='COMPLETE',arms_exited=True,summary=json.loads((root/'matched_summary.json').read_text())))
            put(root/'state.json',dict(status='COMPLETE'))
        except Exception as exc:
            for child in children:
                if child.poll() is None:child.terminate()
            for child in children:
                try:child.wait(timeout=120)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            put(root/'failure.json',dict(error=repr(exc),returncodes=[c.returncode for c in children]));raise


if __name__=='__main__':main()
