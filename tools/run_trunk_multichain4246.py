"""One frozen latest-Trunk evaluation of all 4,246 measured multichain UIDs.

No training, denoising, new start poses, source/PT edits or diagnostic NN arms.
Reuse the already-qualified INPUT-only predictor; old 1152 call limits remain
unchanged in their original entry. Save every result/NA, no silent retries.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
import argparse
from collections import Counter
from contextlib import contextmanager
import gc,hashlib,json,signal,sys,time,traceback
from pathlib import Path


def put(path,value):
    temp=path.with_suffix('.pending');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)


def classify_failure(error,capture_exists):
    name=type(error).__name__;text=str(error)
    if 'NONFINITE' in text.upper():return 'NUMERICAL_FAILURE'
    if 'OutOfMemory' in name or 'out of memory' in text.lower():
        return 'INFERRED_SCORING_OOM' if capture_exists else 'TRUNK_FORWARD_OOM'
    return 'INFERRED_REFERENCE_OR_SCORING_GAP' if capture_exists else 'INPUT_OR_FORWARD_GAP'


def qualify_order(rows,exposed):
    selected=[];seen=set()
    for name in ('6h9v','2xys','3uex'):
        choices=[r for r in rows if r['id']==name and r['UID'] in exposed]
        if choices:selected.append(choices[0]);seen.add(choices[0]['UID'])
    for r in sorted((r for r in rows if r['UID'] in exposed and r['UID'] not in seen),key=lambda r:(r['n_res']*r['ligand_heavy_atoms'],r['UID'])):
        if len(selected)>=4:break
        selected.append(r);seen.add(r['UID'])
    if len(selected)!=4:raise ValueError('FOUR_FROZEN_REPLAY_CASES_REQUIRED')
    return selected+sorted((r for r in rows if r['UID'] not in seen),key=lambda r:r['UID'])


def trim_fit(value):
    for branch in value.get('geometry',{}).values():branch.pop('pair_ids',None)
    return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--census',type=Path,required=True);parser.add_argument('--fit-root',type=Path,required=True)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args();run=args.run;run.mkdir(exist_ok=True,parents=True)
    source=args.source.resolve();checkpoint=args.checkpoint.resolve();start=time.time();stop=False
    def request_stop(*unused):
        nonlocal stop
        stop=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,request_stop)
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(source/'tools'),str(source),str(source/'scripts')]
    from pro_trunk_gpu3_runtime import GPU_UUID,lease
    if not run.resolve().is_relative_to(Path('/data/exp/users/wuzheyu/outputs/evaluations/trunk_information_development_20261108_1000')):
        raise ValueError('SCOPE_OUTSIDE_APPROVED_TRUNK_WORKSPACE')
    os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID,TRUNK_AUDIT_GPU='3',TRUNK_AUDIT_SOURCE=str(source))
    import torch
    torch.set_num_threads(1)
    ckpt_stat=checkpoint.stat();signature=(ckpt_stat.st_ino,ckpt_stat.st_size,ckpt_stat.st_mtime_ns)
    h=hashlib.sha256()
    with checkpoint.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    checksum=h.hexdigest()
    fit_panel=json.loads((args.fit_root/'panel100.json').read_text())['training'];exposed={r['UID'] for r in fit_panel}
    previous=json.loads((args.fit_root/'fit_evaluation_epoch256/summary.json').read_text())
    if previous['checkpoint_SHA256']!=checksum:raise ValueError('PINNED_LATEST_CHECKPOINT_NOT_THE_QUALIFIED_FINAL256')
    if not args.resume:
        if (run/'panel.json').exists():raise FileExistsError('EXISTING_RUN_REQUIRES_EXPLICIT_RESUME')
        raw=[json.loads(line) for line in (args.census/'full_census/cases.jsonl').open()]
        if len(raw)!=4246 or len({r['sample_uid'] for r in raw})!=4246:raise ValueError('POPULATION_NOT_FIXED4246')
        rows=[dict(UID=r['sample_uid'],id=r['id'],root=r['root'],input_index=r['index'],family=r['family'],
            n_res=r['n_res'],ligand_heavy_atoms=r['reference_ligand_heavy_atoms'],actual_chain_n=r['actual_chain_n'],
            sequence_composition=r['sequence_composition'],pocket_geography=r['pocket_geography'],
            mapping_alert=r['mapping_alert'],symmetry_risk=r['symmetry_risk'],
            conservative_reference_subset=r['conservative_reference_subset'],additional_fit100_exposure=r['sample_uid'] in exposed) for r in raw]
        rows=qualify_order(rows,exposed)
        for i,row in enumerate(rows):row.update(index=i,cohort='multichain4246_latest_J100256',deep64=False)
        put(run/'panel.json',dict(rows=rows))
        put(run/'recipe.json',dict(checkpoint=str(checkpoint),checkpoint_SHA256=checksum,source=str(source),
            population=4246,physical_GPU=3,GPU_UUID=GPU_UUID,precision='original BF16 autocast; no fallback',
            max_scientific_Trunk_attempts=4246,max_materialization_forwards=2,GPU_seconds_limit=14400,
            qualification='first4 are part of4246, match previous same-checkpoint captures: logits max1e-5, center1e-4A, Broad exact',
            inference='original INPUT_ONLY no-grad/eval, original routing/decoder; TARGET opened only after saved prediction',
            additional_fit100_overlap=sum(r['additional_fit100_exposure'] for r in rows),
            other_cases_not_claimed_unseen_to_parent318353=True,Dynamic_forwards=0,optimizer_updates=0,
            diagnostic_bins=dict(center_error_A=[1,2,4,6,12],Broad_recall=[.5,.8,.95],Global_inrange_MAE_A=[1,2,5,10]),
            mode_description=dict(exclusive_mass_min=.15,union_mass_min=.5,separation_min_A=12,nearest_known_mode_min_A=6),
            statement='Latest saved100-case capacity checkpoint, not promoted formal model; no metric/data/weight change. Technical gaps stay in denominator; no automatic rerun.'))
        for name in ('results','predictions','deep_cache','errors','control'):(run/name).mkdir(exist_ok=False)
        put(run/'control/state.json',dict(status='CPU_PREPARED_GPU_NOT_STARTED',total=4246,unix=time.time()))
    else:
        recipe=json.loads((run/'recipe.json').read_text())
        if recipe['checkpoint_SHA256']!=checksum or recipe['source']!=str(source):raise ValueError('RESUME_SOURCE_OR_WEIGHT_CHANGE')
        rows=json.loads((run/'panel.json').read_text())['rows']
    # Engine import sets numeric CUDA visibility; restore exact UUID before CUDA init.
    import run_trunk_utility_audit as engine
    if torch.cuda.is_initialized():raise RuntimeError('UNEXPECTED_CUDA_INITIALIZATION_DURING_IMPORT')
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
    from trunk_fit_metrics import add_fit_metrics
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    expected={x['UID']:x for p in (args.fit_root/'fit_evaluation_epoch256/results').glob('*.json') if (x:=json.loads(p.read_text()))}
    completed={};counts=Counter();qualification=[];old_elapsed=0.
    for row in rows:
        f=run/'results'/f'{row["index"]:04d}.json'
        if f.exists():
            result=json.loads(f.read_text())
            if result['UID']!=row['UID']:raise ValueError('RESUME_RESULT_UID_MISMATCH')
            completed[row['UID']]=result;counts[result['status']]+=1
    if len(completed)==4246:
        print('ALL4246_ALREADY_RECORDED_NO_GPU_RESTART',flush=True);return
    if (run/'control/usage.json').exists():old_elapsed=json.loads((run/'control/usage.json').read_text())['GPU_seconds']
    gpu_start=None;a=None
    @contextmanager
    def active_lease():
        with lease(run,cpu_count=4,gpus=(3,)) as allocation:
            try:yield allocation
            finally:
                # Keep cooperative GPU ownership until model tensors are cleared.
                if a is not None:
                    if a.hook_handle:a.hook_handle.remove();a.hook_handle=None
                    a.model=None;a.center_kwargs=None;a.il.clear();a.tl.clear();gc.collect()
                    if torch.cuda.is_initialized():torch.cuda.empty_cache();torch.cuda.synchronize()
    class ScopedAudit(engine.Audit):
        def tick(self,kind):
            if kind not in ('base','loading'):raise RuntimeError('ONLY_BASELINE_INFERENCE_AUTHORIZED')
            if stop or (run/'stop.request').exists():raise InterruptedError('USER_STOP')
            if old_elapsed+time.time()-gpu_start>=14400:raise TimeoutError('FROZEN4H_GPU_BUDGET')
            import psutil
            if psutil.virtual_memory().available<96*2**30:raise RuntimeError('MEMORY_HEADROOM')
            if self.ledger[kind]>=(4246 if kind=='base' else 2):raise RuntimeError('CALL_LIMIT_'+kind)
            self.ledger[kind]+=1;put(run/'calls.json',self.ledger)
    try:
        with active_lease() as allocation:
            gpu_start=time.time();put(run/'control/resources.json',allocation)
            a=ScopedAudit(run,'multichain4246');a.ckpt=checkpoint;a.ckpt_sha=checksum;a.gpu_start=gpu_start
            if (run/'calls.json').exists():a.ledger=json.loads((run/'calls.json').read_text())
            original_scores=engine.scores
            def scores(output,sample,device,center):
                result=original_scores(output,sample,device,center)
                try:result['fit']=trim_fit(add_fit_metrics(output,sample,device,a.cfg,result));result['fit_status']='MEASURED'
                except Exception as error:
                    if 'NONFINITE' in str(error).upper():raise
                    result['fit_status']='REFERENCE_OR_FIT_SCORING_GAP';result['fit_error']=type(error).__name__+':'+str(error)
                return result
            engine.scores=scores
            consecutive_forward_gaps=0
            for row in rows:
                if row['UID'] in completed:continue
                pred_file=run/'predictions'/f'{row["index"]:04d}.pt';before=a.ledger['base']
                if pred_file.exists():
                    saved=torch.load(pred_file,map_location='cpu',weights_only=False)
                    if saved['UID']!=row['UID']:raise ValueError('EXISTING_CAPTURE_UID_MISMATCH')
                    result=dict(index=row['index'],UID=row['UID'],id=row['id'],status='INFERRED_CAPTURE_ONLY_SCORING_PENDING',
                        scientific_Trunk_forwards=1,Dynamic_forwards=0,optimizer_updates=0)
                else:
                    try:
                        result=engine.predict(a,row)
                        if row['index']<4:
                            old=expected[row['UID']];reference=torch.load(args.fit_root/'fit_evaluation_epoch256/predictions'/f'{old["index"]:04d}.pt',map_location='cpu',weights_only=False)
                            current=torch.load(pred_file,map_location='cpu',weights_only=False)
                            logits=float((current['center_logits'].float()-reference['center_logits'].float()).abs().max())
                            center=float((current['learned_center']-reference['learned_center']).norm())
                            broad=bool(torch.equal(current['broad'],reference['broad']))
                            gate=dict(UID=row['UID'],id=row['id'],logits_max_delta=logits,center_delta_A=center,Broad_exact=broad)
                            if logits>1e-5 or center>1e-4 or not broad:raise RuntimeError('FIRST4_SAME_WEIGHT_FORWARD_MISMATCH:'+str(gate))
                            qualification.append(gate);put(run/'control/qualification.json',dict(status='PASS' if len(qualification)==4 else 'IN_PROGRESS',cases=qualification,included_in4246=True))
                        consecutive_forward_gaps=0
                    except (InterruptedError,TimeoutError):raise
                    except Exception as error:
                        if str(error).startswith(('FIRST4_','MEMORY_HEADROOM','CALL_LIMIT_')):raise
                        message=traceback.format_exc();status=classify_failure(error,pred_file.exists())
                        result=dict(index=row['index'],UID=row['UID'],id=row['id'],status=status,error=type(error).__name__+':'+str(error),
                            scientific_Trunk_attempts=a.ledger['base']-before,has_saved_prediction=pred_file.exists(),Dynamic_forwards=0,optimizer_updates=0)
                        with (run/'errors'/f'{row["index"]:04d}.txt').open('x') as f:f.write(message)
                        a.center_kwargs=None;gc.collect();torch.cuda.empty_cache()
                        if row['index']<4:raise RuntimeError('FIRST4_TECHNICAL_GATE_FAILED') from error
                        if not pred_file.exists():consecutive_forward_gaps+=1
                        if consecutive_forward_gaps>=5:raise RuntimeError('FIVE_CONSECUTIVE_FORWARD_GAPS') from error
                put(run/'results'/f'{row["index"]:04d}.json',result);completed[row['UID']]=result;counts[result['status']]+=1
                elapsed=old_elapsed+time.time()-gpu_start
                put(run/'control/state.json',dict(status='RUNNING',completed=len(completed),total=4246,counts=dict(counts),
                    last_id=row['id'],last_index=row['index'],calls=a.ledger,GPU_seconds=elapsed,pid=os.getpid(),unix=time.time()))
                put(run/'control/usage.json',dict(GPU_seconds=elapsed))
                print('PROGRESS',len(completed),4246,dict(counts),row['id'],flush=True)
            put(run/'control/completion.json',dict(status='ALL4246_INFERENCE_RECORDS_COMPLETE_ANALYSIS_PENDING',n=4246,counts=dict(counts),
                calls=a.ledger,GPU_seconds=old_elapsed+time.time()-gpu_start,Dynamic_forwards=0,optimizer_updates=0,unix=time.time()))
    except BaseException:
        put(run/'control/failure.json',dict(status='TECHNICAL_OR_BUDGET_PAUSE',completed=len(completed),counts=dict(counts),error=traceback.format_exc(),unix=time.time()))
        raise
    finally:
        if gpu_start is not None:put(run/'control/usage.json',dict(GPU_seconds=old_elapsed+time.time()-gpu_start))
        s=checkpoint.stat()
        if (s.st_ino,s.st_size,s.st_mtime_ns)!=signature:raise RuntimeError('PINNED_CHECKPOINT_CHANGED_DURING_EVALUATION')
    put(run/'control/state.json',dict(status='INFERENCE_STOPPED_GPU_RELEASED_ANALYSIS_PENDING',n=len(completed),counts=dict(counts),unix=time.time()))
    print('INFERENCE_COMPLETE',dict(counts),flush=True)


if __name__=='__main__':main()
