"""Explicit single-rank DP53 training entry. No default run or automatic launch.

Requires a JSON recipe with parent, panel, output, epochs, warmup_epochs,
seconds, seed, evaluate_every, optimizer and loss; batch1/accum1 only.
GPU execution is restricted to the previously designated Pro physical GPU2,
with its cooperative locks and idle admission. This entry is NOT GPU-qualified.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import random
import signal
import sys
import time


def configure_precision(precision):
    import torch
    if precision not in ('bf16', 'fp32'):
        raise ValueError('UNSUPPORTED_TRAINING_PRECISION:' + str(precision))
    if precision == 'fp32':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dict(precision=precision, matmul_precision=torch.get_float32_matmul_precision(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def precision_context(device, precision):
    from contextlib import nullcontext
    from static_trunk_v5_audit_utils import autocast_context
    return autocast_context(device) if precision == 'bf16' else nullcontext()


def sample_with_oom_retry(attempt, cleanup):
    """Only pre-optimizer F/B is retried. No failed graph escapes this frame."""
    import torch
    errors = []
    for offload in (False, True):
        try:
            return attempt(offload), offload, errors
        except torch.OutOfMemoryError as error:
            errors.append(str(error))
        # Outside except: its traceback/failed graph has been released.
        cleanup()
    return None, True, errors


def evaluation_due(epoch, phase, recipe):
    if recipe.get('global_only_no_evaluation'):
        return False
    if phase == 'global':
        return (epoch % recipe.get('global_evaluate_every', 1) == 0
                or epoch >= recipe['global_curriculum']['max_epochs']
                or epoch == recipe['epochs'])
    return epoch % recipe['evaluate_every'] == 0 or epoch == recipe['epochs']


def validate_resume_contract(saved, current, *, allow_eval_reschedule=False, allow_global_only=False):
    """Permit only an explicitly requested deferral, never data/loss/LR drift."""
    if saved == current:
        return None
    if allow_global_only:
        expected_recipe = {**saved['recipe'], 'global_only_no_evaluation': True}
        if (saved['recipe'].get('global_only_no_evaluation') or not saved['recipe'].get('global_curriculum')
                or current != {**saved, 'recipe': expected_recipe}):
            raise ValueError('GLOBAL_ONLY_RESUME_CHANGED_NON_EVALUATION_CONTRACT')
        return dict(resume_kind='full_state_continuation_global_only_no_evaluation',
                    global_only_no_evaluation=True)
    if not allow_eval_reschedule:
        raise ValueError('DP53_RESUME_CONTRACT_CHANGED')
    normalized=[];settings=[]
    for contract in (saved,current):
        contract=dict(contract);recipe=dict(contract['recipe'])
        rule=dict(recipe['global_curriculum'])
        settings.append(dict(min_epochs=rule.pop('min_epochs'),
                             every=recipe.pop('global_evaluate_every',1)))
        recipe['global_curriculum']=rule;contract['recipe']=recipe
        normalized.append(contract)
    if normalized[0] != normalized[1]:
        raise ValueError('EVALUATION_RESCHEDULE_CHANGED_NON_EVALUATION_CONTRACT')
    if (settings[1]['min_epochs'] < settings[0]['min_epochs']
            or settings[1]['every'] < settings[0]['every']):
        raise ValueError('EVALUATION_RESCHEDULE_MUST_DEFER_NOT_ACCELERATE')
    return dict(previous=settings[0],current=settings[1],
                resume_kind='full_state_continuation_with_user_requested_evaluation_deferral')


def global_gate(records, population, rule):
    if len(records) != population: return False
    passed = sum(r['metrics'].get('conditional_target_available', True)
        and r['metrics'].get('true_positive') is not None
        and r['metrics']['true_positive'] / max(1, r['metrics']['target_residues']) >= rule['recall']
        and r['metrics']['predicted_residues'] / r['metrics']['receptor_residues'] <= rule['max_fraction']
        for r in records)
    return passed >= rule['required_passes']

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tools")]


def reconcile_metrics(path, updates, last_metric=None):
    """Keep committed prefix; archive, never discard, an interrupted tail."""
    raw=path.read_bytes() if path.exists() else b''
    records=[];changed=False
    for line in raw.splitlines():
        try:row=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            changed=True;break
        if len(records)>=updates:
            changed=True;break
        if row.get('update')!=len(records)+1:
            raise ValueError('TRAINING_JOURNAL_COMMITTED_PREFIX_NOT_CONTIGUOUS')
        records.append(row)
    if len(records)==updates-1 and last_metric is not None and last_metric.get('update')==updates:
        records.append(last_metric);changed=True
    if len(records)!=updates:
        raise ValueError('TRAINING_JOURNAL_MISSING_COMMITTED_RECORDS_NO_RECEIPT')
    if changed or (raw and not raw.endswith(b'\n')):
        if path.exists():path.rename(path.with_name(path.name+'.before_reconcile_'+str(time.time_ns())))
        temporary=path.with_name(path.name+'.reconciled')
        temporary.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
        temporary.replace(path)
    return records[-1] if records else None


@contextmanager
def resources(output, gpu):
    """Locks are held for the whole run, including serialization and evaluation."""
    import fcntl
    from pro_sc53_gpu2_runtime import CPU_LOCK
    import subprocess
    from train_retained_fit100_ddp import GPU_UUIDS
    allowed = Path('/data/exp/users/wuzheyu/outputs/evaluations').resolve()
    formal_root=Path('/data/exp/users/wuzheyu/outputs')
    formal_multichain=(output.resolve().parent.parent==formal_root and output.name=='training'
        and output.parent.name.startswith('trunk_all_multichain20_'))
    if not output.resolve().is_relative_to(allowed) and not formal_multichain:
        raise ValueError('DP53_PRO_OUTPUT_MUST_BE_IN_EVALUATIONS')
    with ExitStack() as stack:
        locks = [(CPU_LOCK, fcntl.LOCK_SH), (output/'writer.lock', fcntl.LOCK_EX)]
        if gpu:
            selected=[i for i in (2,3,4) if os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUIDS[i]]
            if len(selected)!=1:raise ValueError('DP53_EXPLICIT_GPU2_OR3_BINDING_REQUIRED')
            index=selected[0]
            locks.append((Path('/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks')/f'gpu{index}.lock',fcntl.LOCK_EX))
        for path, mode in locks:
            fd = stack.enter_context(path.open('a'))
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        if gpu:
            row=subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            uuid,memory,utilization=[v.strip() for v in row.split(',')]
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            if uuid!=GPU_UUIDS[index] or float(memory)>128 or float(utilization)!=0 or uuid in apps:
                raise ValueError('REQUESTED_GPU_NOT_IDLE')
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'gpu2','gpu3','gpu4'), default='cpu')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--reschedule-global-evaluation',action='store_true')
    p.add_argument('--continue-global-no-eval',action='store_true')
    p.add_argument('--maintenance-seconds',type=float,default=0.)
    a = p.parse_args()
    if a.reschedule_global_evaluation and not a.resume:
        raise ValueError('EVALUATION_RESCHEDULE_REQUIRES_RESUME')
    if a.continue_global_no_eval and (not a.resume or a.reschedule_global_evaluation):
        raise ValueError('GLOBAL_ONLY_REQUIRES_EXPLICIT_RESUME_WITHOUT_OTHER_TRANSITION')
    import math
    if not math.isfinite(a.maintenance_seconds) or a.maintenance_seconds<0 or (a.maintenance_seconds and not a.resume):
        raise ValueError('INVALID_RESUME_MAINTENANCE_TIME')
    recipe = json.loads(a.recipe.read_text(encoding='utf-8'))
    required = {'parent', 'panel', 'output', 'epochs', 'warmup_epochs', 'seconds',
                'seed', 'evaluate_every', 'optimizer', 'loss', 'batch_size', 'grad_accum_steps'}
    if not required.issubset(recipe) or set(recipe) - required - {'save_every_updates','global_curriculum','capacity_profile','lr_schedule','prior_seconds','instance_conditioned','equivalent_samples','pocket_first_v2','full_residue','fr50_loss','retained_instance','diagnostic_uids','fixed_seed_diagnostics','qualification_ids','without_center','max_updates','instance_reference_policies','warm_start_component','data_workers','cache_entries','cpu_threads','offload_pair_threshold','offload_residue_threshold','recompute_global_messages','component_checkpoint_root','precision','oom_retry_skip','evaluate_initial','global_evaluate_every','global_only_no_evaluation'}:
        raise ValueError('DP53_RECIPE_FIELDS:' + str(sorted(required ^ set(recipe))))
    recipe.setdefault('save_every_updates', 100)
    if recipe.get('max_updates') is not None and (not isinstance(recipe['max_updates'],int) or recipe['max_updates']<1):
        raise ValueError('TRAINING_UPDATE_LIMIT_INVALID')
    curriculum = recipe.get('global_curriculum')
    global_only = recipe.get('global_only_no_evaluation', False)
    if (type(global_only) is not bool or (a.continue_global_no_eval and not global_only)
            or (global_only and (not a.resume or not curriculum or recipe.get('max_updates') is not None))):
        raise ValueError('INVALID_GLOBAL_ONLY_CONTINUATION')
    if (not isinstance(recipe.get('global_evaluate_every',1),int)
            or recipe.get('global_evaluate_every',1)<1
            or ('global_evaluate_every' in recipe and not curriculum)):
        raise ValueError('INVALID_GLOBAL_EVALUATION_INTERVAL')
    if curriculum and (recipe['warmup_epochs'] != 0 or (not global_only and not 1 <= curriculum['min_epochs'] <= curriculum['max_epochs'] < recipe['epochs'])):
        raise ValueError('DP53_GLOBAL_COURSE_INVALID_OR_CONFLICTING_WARMUP')
    if recipe['save_every_updates'] is not None and (not isinstance(recipe['save_every_updates'], int) or recipe['save_every_updates'] < 1):
        raise ValueError('DP53_INVALID_SAVE_INTERVAL')
    if recipe['batch_size'] != 1 or recipe['grad_accum_steps'] != 1:
        raise ValueError('DP53_ENTRY_SINGLE_RANK_BATCH1_ACCUM1_ONLY')
    if (recipe['epochs'] <= 0 or not 0 <= recipe['warmup_epochs'] < recipe['epochs']
            or (recipe['seconds'] is not None and recipe['seconds'] <= 0) or recipe['evaluate_every'] <= 0):
        raise ValueError('DP53_INVALID_SCHEDULE')
    gpu = a.device != 'cpu'
    from train_retained_fit100_ddp import GPU_UUIDS
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUIDS[int(a.device[-1])] if gpu else ''
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import numpy as np
    from multiflowdock.models.static_dp53 import ARCHITECTURE_ID, migrate_parent
    from multiflowdock.train.static_dp53 import DP53LossWeights, make_optimizer, loss_for, OBJECTIVE_ID
    from multiflowdock.train.static_dp53_data import BoundedDP53Data
    if recipe.get('instance_conditioned', False):
        from multiflowdock.models.static_dp53_conditional import ARCHITECTURE_ID, migrate_parent
        from multiflowdock.train.static_dp53_conditional import loss_for, OBJECTIVE_ID
        from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    if recipe.get('pocket_first_v2',False):
        if not recipe.get('instance_conditioned',False):
            raise ValueError('POCKET_V2_REQUIRES_INSTANCE_CONTRACT')
        from multiflowdock.models.static_dp53_pocket_v2 import ARCHITECTURE_ID, migrate_parent
        from multiflowdock.train.static_dp53_pocket_v2 import loss_for, OBJECTIVE_ID
    if recipe.get('full_residue',False):
        if (not recipe.get('instance_conditioned',False) or recipe.get('pocket_first_v2',False)
            or recipe['warmup_epochs'] or any(v!=1 for v in recipe['loss'].values())):
            raise ValueError('FR50_REQUIRES_OWN_OBJECTIVE_AND_GLOBAL_JOINT_COURSE')
        from multiflowdock.models.static_full_residue import ARCHITECTURE_ID, migrate_parent
        from multiflowdock.train.static_full_residue import training_loss, OBJECTIVE_ID
    if recipe.get('retained_instance',False):
        if (not recipe.get('instance_conditioned',False) or recipe.get('full_residue',False)
            or recipe.get('pocket_first_v2',False) or recipe['warmup_epochs']
            or any(v!=1 for v in recipe['loss'].values())):
            raise ValueError('RETAINED_INSTANCE_EXCLUSIVE_FIXED_OBJECTIVE_REQUIRED')
        from multiflowdock.models.static_retained_instance import ARCHITECTURE_ID,migrate_parent
        from multiflowdock.train.static_retained_instance import loss_for,OBJECTIVE_ID
    if recipe.get('without_center',False):
        if not recipe.get('retained_instance',False):raise ValueError('NO_CENTER_REQUIRES_RETAINED_MODEL')
        from multiflowdock.train.static_retained_no_center import loss_for,OBJECTIVE_ID
    if 'instance_reference_policies' in recipe:
        if not recipe.get('retained_instance') or not recipe.get('without_center') or recipe.get('equivalent_samples'):
            raise ValueError('GENERAL_INSTANCES_REQUIRE_RETAINED_NO_CENTER_NO_LEGACY_WHITELIST')
        from multiflowdock.train.static_retained_multi_reference import loss_for,OBJECTIVE_ID
        from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.dynamic_v2.recovery import capture_rng_state, restore_rng_state
    from static_trunk_v5_audit_utils import checkpoint_static_state, static_trunk_from_checkpoint_cfg, autocast_context
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from train_static_sc53 import atomic_save, append_json, write_json

    for option in ('data_workers','cache_entries','cpu_threads'):
        if recipe.get(option,1)<1:raise ValueError('INVALID_PIPELINE_OPTION:'+option)
    torch.set_num_threads(recipe.get('cpu_threads',1))
    torch.use_deterministic_algorithms(True)
    random.seed(recipe['seed']); np.random.seed(recipe['seed']); torch.manual_seed(recipe['seed'])
    device = torch.device('cuda:0' if gpu else 'cpu')
    precision = recipe.get('precision', 'bf16' if gpu else 'fp32')
    precision_policy = configure_precision(precision)
    output = Path(recipe['output'])
    if not a.resume: output.mkdir(parents=True, exist_ok=False)
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    with resources(output, gpu):
        checkpoint, state = checkpoint_static_state(Path(recipe['parent']))
        if checkpoint.get('step', checkpoint.get('global_step')) != 318353:
            raise ValueError('DP53_REQUIRES_PARENT318353')
        parent = static_trunk_from_checkpoint_cfg(checkpoint)
        parent.load_state_dict(state, strict=True)
        model, migration = migrate_parent(parent)
        del parent, state
        if recipe.get('warm_start_component'):
            if not recipe.get('retained_instance'):raise ValueError('WARM_COMPONENT_REQUIRES_RETAINED')
            initial=torch.load(recipe['warm_start_component'],map_location='cpu',mmap=True,weights_only=False)
            if initial.get('architecture_id')!=ARCHITECTURE_ID:raise ValueError('WARM_COMPONENT_ARCHITECTURE_MISMATCH')
            model.load_state_dict(initial['model'],strict=True)
            migration.update(warm_start_component=recipe['warm_start_component'],optimizer='fresh',exact_resume=False)
            del initial
        model.to(device)
        if recipe.get('recompute_global_messages',False):
            for module in model.modules():
                if hasattr(module,'recompute_messages'):module.recompute_messages=True
        if recipe.get('full_residue',False):
            loss_for=training_loss(model,**recipe['fr50_loss'])
        optimizer = make_optimizer(model, **recipe['optimizer'])
        for group in optimizer.param_groups: group['base_lr'] = group['lr']
        weights = DP53LossWeights(**recipe['loss'])
        if weights.center <= 0 or weights.auxiliary <= 0:
            raise ValueError('DP53_FULL_TRAIN_REQUIRES_CENTER_AND_LEGACY_AUXILIARY_LOSSES')
        rows = json.loads(Path(recipe['panel']).read_text(encoding='utf-8'))['training']
        if not rows or len({r['UID'] for r in rows}) != len(rows):
            raise ValueError('DP53_PANEL_EMPTY_OR_DUPLICATE_UID')
        contract = dict(architecture_id=ARCHITECTURE_ID, objective_id=OBJECTIVE_ID,
                        recovery_protocol='dp53-curriculum-evaluation-v3', recipe=recipe, rows=rows,
                        device=a.device, precision=precision)
        epoch = slot = updates = 0
        last_metric=None
        oom_skips=[]
        inherited_seconds = recipe.get('prior_seconds',0.)
        pending_evaluation = None
        global_complete = not bool(curriculum)
        evaluation_phase = 'joint'
        recovery = output/'training_state_latest.pt'
        evaluation_reschedule=None
        if a.resume:
            saved = torch.load(recovery, map_location='cpu', weights_only=False)
            evaluation_reschedule=validate_resume_contract(saved['contract'],contract,
                allow_eval_reschedule=a.reschedule_global_evaluation,allow_global_only=a.continue_global_no_eval)
            if global_only and (saved['global_complete'] or saved['evaluation_phase'] != 'global'
                    or (saved['updates']>0 and (saved.get('last_metric') or {}).get('phase') != 'global')
                    or (saved['pending_evaluation'] is not None and type(saved['pending_evaluation']) is not int)):
                raise ValueError('GLOBAL_ONLY_REQUIRES_EXISTING_GLOBAL_STATE')
            model.load_state_dict(saved['model'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            epoch, slot, updates = saved['epoch'], saved['slot'], saved['updates']
            inherited_seconds = saved['elapsed_seconds']+a.maintenance_seconds
            last_metric=reconcile_metrics(output/'metrics.jsonl',updates,saved.get('last_metric'))
            oom_skips=saved.get('oom_skips',[])
            pending_evaluation = saved['pending_evaluation']
            global_complete = saved['global_complete']
            evaluation_phase = saved['evaluation_phase']
            if evaluation_reschedule:
                evaluation_reschedule.update(epoch=epoch,slot=slot,updates=updates,
                    previous_pending_evaluation=pending_evaluation)
                if epoch < curriculum['min_epochs']:global_complete=False
                if (isinstance(pending_evaluation,int) and evaluation_phase=='global'
                        and not evaluation_due(pending_evaluation,'global',recipe)):
                    pending_evaluation=None
                evaluation_reschedule['remaining_pending_evaluation']=pending_evaluation
            restore_rng_state(saved['rng'], device)
            # A completed/failed receipt from a previous invocation must not
            # masquerade as the status of this explicit resume attempt.
            for name in ('completion.json', 'failure.json'):
                path = output/name
                if path.exists():
                    retained = output / (name + '.before_resume_' + str(time.time_ns()))
                    path.rename(retained)
        else:
            write_json(output/'contract.json', contract)
            write_json(output/'migration.json', migration)
        write_json(output/'precision_policy.json',precision_policy)
        pipeline=dict(workers=recipe.get('data_workers',2),cache_entries=recipe.get('cache_entries',2))
        data = (InstanceReferenceData(rows,device,checkpoint_cfg_ns(checkpoint),**pipeline,
                equivalent_samples={},instance_reference_policies=recipe['instance_reference_policies'])
                if 'instance_reference_policies' in recipe else
                ConditionalDP53Data(rows, device, checkpoint_cfg_ns(checkpoint), **pipeline,
                equivalent_samples=recipe['equivalent_samples']) if recipe.get('instance_conditioned', False)
                else BoundedDP53Data(rows, device, checkpoint_cfg_ns(checkpoint), **pipeline))
        elapsed = lambda: inherited_seconds + time.monotonic() - started
        deadline_reached = lambda: recipe['seconds'] is not None and elapsed() >= recipe['seconds']
        def save(ep, cursor, *, publish_component=True):
            atomic_save(recovery, dict(contract=contract, model=model.state_dict(),
                optimizer=optimizer.state_dict(), rng=capture_rng_state(device),
                epoch=ep, slot=cursor, updates=updates, elapsed_seconds=elapsed(),
                pending_evaluation=pending_evaluation, global_complete=global_complete,
                evaluation_phase=evaluation_phase,last_metric=last_metric,oom_skips=oom_skips))
            if recipe.get('component_checkpoint_root'):
                import shutil
                protected=Path(recipe['component_checkpoint_root'])
                if protected.parent!=Path('/data/exp/users/wuzheyu/outputs/ckpt/trunk') or protected.name!=output.parent.name:
                    raise ValueError('FORMAL_TRUNK_COMPONENT_SCOPE')
                protected.mkdir(parents=True,exist_ok=True)
                temporary=protected/'training_state_latest.pt.pending'
                shutil.copyfile(recovery,temporary);temporary.replace(protected/'training_state_latest.pt')
                if publish_component and cursor==0 and ep>0:
                    atomic_save(protected/f'epoch{ep:04d}.pt',dict(component='static_trunk',
                        architecture_id=ARCHITECTURE_ID,model=model.state_dict(),
                        cfg=vars(checkpoint_cfg_ns(checkpoint)),global_step=updates,
                        epoch=ep,run=str(output.parent),phase=evaluation_phase,
                        parent=recipe['parent'],objective_id=OBJECTIVE_ID))
        def evaluate(ep):
            model.set_phase(evaluation_phase)
            model.eval()
            label=f'epoch{ep:04d}' if isinstance(ep,int) else ep
            eval_seed_index=ep if isinstance(ep,int) else int(ep.removeprefix('update'))
            path = output/f'evaluation_{label}.jsonl'
            done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            if len(done) > len(rows) or any(x['UID'] != rows[i]['UID'] or x['epoch'] != ep
                                          for i, x in enumerate(done)):
                raise ValueError('DP53_EVALUATION_JOURNAL_MISMATCH')
            for i in range(len(done), len(rows)):
                row = rows[i]
                if stopped or deadline_reached(): return False
                kwargs, _ = data.forward_inputs(i)
                # Evaluation tie choices have a separate reproducible tape;
                # they must not advance the optimizer's training RNG stream.
                generator = torch.Generator(device=device).manual_seed(recipe['seed']+eval_seed_index*len(rows)+i)
                def evaluation_attempt(use_offload):
                    if recipe.get('recompute_global_messages',False):
                        for module in model.modules():
                            if hasattr(module,'recompute_messages'):module.recompute_messages=use_offload
                    with torch.no_grad(), precision_context(device,precision):
                        result = model(**kwargs, seed_generator=generator)
                        partner = None
                        if kwargs.get('instance_permutation') is not None:
                            partner = model(**kwargs, instance_seed_index=int(kwargs['instance_permutation'][result.seed_index]))
                        fixed_result=None
                        if recipe.get('fixed_seed_diagnostics',False):
                            seed_path=output/'diagnostic_fixed_seeds.json'
                            seeds=json.loads(seed_path.read_text()) if seed_path.exists() else {}
                            if row['UID'] not in seeds:
                                seeds[row['UID']]=result.seed_index
                                write_json(seed_path,seeds)
                            fixed_result=model(**kwargs,instance_seed_index=seeds[row['UID']])
                    return result,partner,fixed_result
                if recipe.get('oom_retry_skip',False) and gpu:
                    generator_state=generator.get_state()
                    def evaluation_cleanup():
                        import gc
                        gc.collect();torch.cuda.empty_cache()
                        generator.set_state(generator_state)
                    outcome,_,eval_errors=sample_with_oom_retry(evaluation_attempt,evaluation_cleanup)
                    if outcome is None:
                        append_json(path,dict(epoch=ep,UID=row['UID'],objective=None,
                            status='MEASUREMENT_SKIPPED_OOM',metrics=dict(conditional_target_available=False,
                            true_positive=None),errors=eval_errors,auxiliary=None))
                        continue
                    result,partner,fixed_result=outcome
                    del outcome
                else:result,partner,fixed_result=evaluation_attempt(False)
                legacy, x, y = data.loss_inputs(i)  # TARGET opens after forward.
                with torch.no_grad():
                    total, terms, stats, aux = loss_for(result, x, y, weights, legacy=legacy, cfg=data.cfg)
                    if partner is not None:
                        _, _, paired, _ = loss_for(partner, x, y, weights, legacy=legacy, cfg=data.cfg)
                        mapped = partner.pocket_res_mask[kwargs['instance_permutation']]
                        paired['permutation_mask_jaccard'] = float((mapped & result.pocket_res_mask).sum()/
                            (mapped | result.pocket_res_mask).sum().clamp_min(1))
                        paired['predicted_indices'] = partner.pocket_res_mask.nonzero().flatten().tolist()
                        raw_union=(partner.pocket_res_mask|result.pocket_res_mask).sum().clamp_min(1)
                        paired['raw_mask_jaccard']=float((partner.pocket_res_mask&result.pocket_res_mask).sum()/raw_union)
                        paired['raw_masks_differ']=not torch.equal(partner.pocket_res_mask,result.pocket_res_mask)
                        paired['center_displacement_A']=(float((partner.center-result.center).norm())
                            if partner.valid and result.valid else None)
                        paired['both_known_exact']=bool(stats.get('false_positive')==0 and stats.get('false_negative')==0
                            and paired.get('false_positive')==0 and paired.get('false_negative')==0)
                        paired['complete_instance_witness']=bool(paired['raw_masks_differ'] and paired['both_known_exact']
                            and stats.get('unknown_predicted_residues')==0 and paired.get('unknown_predicted_residues')==0)
                        stats['predicted_indices'] = result.pocket_res_mask.nonzero().flatten().tolist()
                        stats['paired_seed_diagnostic'] = paired
                    stats['model_forward_calls'] = 2 if partner is not None else 1
                    if fixed_result is not None:
                        _,_,fixed_stats,_=loss_for(fixed_result,x,y,weights,legacy=legacy,cfg=data.cfg)
                        stats['fixed_seed_diagnostic']=fixed_stats
                        stats['model_forward_calls']+=1
                    if 'instance_reference_policies' in recipe and not result.global_only:
                        stats['complete_instance_queries']=[]
                        for reference_id,seed in data.diagnostic_seeds(i,result.seed_index):
                            with torch.no_grad(),precision_context(device,precision):
                                alternative=model(**kwargs,instance_seed_index=seed)
                            with torch.no_grad():
                                _,_,other,_=loss_for(alternative,x,y,weights,legacy=legacy,cfg=data.cfg)
                            other.update(query_map_id=reference_id,
                                raw_masks_differ=not torch.equal(result.pocket_res_mask,alternative.pocket_res_mask))
                            stats['complete_instance_queries'].append(other)
                            stats['model_forward_calls']+=1
                append_json(path, dict(epoch=ep, UID=row['UID'],
                    objective=float(total), metrics=stats, auxiliary=aux))
            return True
        def accept_global(ep):
            nonlocal global_complete
            if not curriculum or evaluation_phase != 'global': return True
            records = [json.loads(s) for s in (output/f'evaluation_epoch{ep:04d}.jsonl').read_text().splitlines()]
            global_complete = ep >= curriculum['min_epochs'] and global_gate(records, len(rows), curriculum)
            write_json(output/'global_gate.json',dict(epoch=ep, passed=global_complete, rule=curriculum,
                population=len(records), training_panel_only=True))
            return global_complete or ep < curriculum['max_epochs']
        reason = 'MAX_EPOCHS_NOT_A_CONVERGENCE_CLAIM'
        try:
            if evaluation_reschedule:
                stamp=str(time.time_ns())
                old_contract_path=output/'contract.json'
                if old_contract_path.exists():
                    old_contract_path.rename(output/('contract.before_evaluation_reschedule_'+stamp+'.json'))
                write_json(output/'contract.json',contract)
                write_json(output/('evaluation_reschedule_'+stamp+'.json'),evaluation_reschedule)
                save(epoch,slot,publish_component=not global_only)
            if not a.resume:
                if curriculum and recipe.get('evaluate_initial',True):
                    pending_evaluation=0; evaluation_phase='global'
                save(0, 0)
            if pending_evaluation is not None:
                if not evaluate(pending_evaluation):
                    save(epoch, slot)
                    write_json(output/'completion.json', dict(reason='USER_STOP' if stopped else 'TIME_LIMIT',
                        updates=updates, pending_evaluation=pending_evaluation, elapsed_seconds=elapsed()))
                    return
                pending_evaluation = None
                if not accept_global(epoch):
                    save(epoch,slot)
                    write_json(output/'completion.json',dict(reason='GLOBAL_GATE_NOT_MET',updates=updates,
                        elapsed_seconds=elapsed()))
                    return
                save(epoch, slot)
            for ep in range(epoch, recipe['epochs']):
                phase = ('global' if not global_complete else
                         'warmup' if ep < recipe['warmup_epochs'] else 'joint')
                model.set_phase(phase)
                if recipe.get('capacity_profile',False):
                    for module in model.modules():
                        if isinstance(module,torch.nn.Dropout): module.p=0.
                        if hasattr(module,'ligand_geometry_dropout'): module.ligand_geometry_dropout=0.
                model.train()
                order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(recipe['seed']+ep)).tolist()
                for cursor in range(slot if ep == epoch else 0, len(rows)):
                    if recipe.get('max_updates') is not None and updates>=recipe['max_updates']:
                        reason='MATCHED_UPDATE_LIMIT';evaluation_phase=phase
                        pending_evaluation=f'update{updates:06d}';save(ep,cursor);break
                    if stopped or deadline_reached():
                        reason = 'USER_STOP' if stopped else 'TIME_LIMIT'; save(ep, cursor); break
                    i = order[cursor]
                    data.prefetch_inputs(order[cursor:cursor+max(2,recipe.get('data_workers',2))])
                    rng = capture_rng_state(device)
                    optimizer.zero_grad(set_to_none=True)
                    schedule=recipe.get('lr_schedule')
                    if schedule:
                        import math
                        lr_step,horizon=updates,recipe['epochs']*len(rows)
                        ramp=min(1.,(lr_step+1)/schedule['warmup_updates'])
                        fraction=max(0.,(lr_step-schedule['decay_start_updates'])/
                            max(1,horizon-schedule['decay_start_updates']))
                        scale=ramp*(.1+.9*(1+math.cos(math.pi*min(1.,fraction)))/2)
                        for group in optimizer.param_groups: group['lr']=group['base_lr']*scale
                    kwargs, _ = data.forward_inputs(i)
                    write_json(output/'state.json',dict(status='TRAINING',epoch=ep+1,slot=cursor,
                        phase=phase,updates=updates,id=rows[i].get('id',rows[i]['UID']),elapsed_seconds=elapsed()))
                    tick=time.perf_counter()
                    pair_n=len(kwargs['atom_batch'])*len(kwargs['res_batch'])
                    offload=bool(gpu and ((recipe.get('offload_pair_threshold',0)>0
                        and pair_n>=recipe['offload_pair_threshold']) or
                        (recipe.get('offload_residue_threshold',0)>0
                         and len(kwargs['res_batch'])>=recipe['offload_residue_threshold'])))
                    def attempt(use_offload):
                        from contextlib import nullcontext
                        if recipe.get('recompute_global_messages',False):
                            for module in model.modules():
                                if hasattr(module,'recompute_messages'):module.recompute_messages=use_offload
                        memory_context=(torch.autograd.graph.save_on_cpu(pin_memory=not recipe.get('oom_retry_skip',False))
                            if use_offload else nullcontext())
                        with memory_context:
                            with precision_context(device,precision): result = model(**kwargs)
                            legacy, x, y = data.loss_inputs(i)
                            total, terms, stats, aux = loss_for(result, x, y, weights, legacy=legacy, cfg=data.cfg)
                            if rows[i]['UID'] in recipe.get('diagnostic_uids',[]) and phase=='joint':
                                params=[p for n,p in model.named_parameters() if p.requires_grad and
                                        n.startswith(('instance_adapter.','center_head.transitions.','center_head.gates.'))]
                                vectors={}
                                for name,component in terms.items():
                                    if name not in ('instance_pocket','center','aux_distance'):continue
                                    gradients=torch.autograd.grad(component,params,retain_graph=True,allow_unused=True)
                                    vectors[name]=torch.cat([(g.detach().float() if g is not None else torch.zeros_like(p)).reshape(-1)
                                                             for p,g in zip(params,gradients)])
                                gradient_stats={'scope':'instance_adapter_center_transitions_gates',
                                    'norms':{k:float(v.norm()) for k,v in vectors.items()},'cosines':{}}
                                names=list(vectors)
                                for ia,left in enumerate(names):
                                    for right in names[ia+1:]:
                                        a0,b0=vectors[left],vectors[right];den=a0.norm()*b0.norm()
                                        gradient_stats['cosines'][left+'__'+right]=float(torch.dot(a0,b0)/den) if float(den)>0 else None
                                stats['gradient_diagnostic']=gradient_stats
                            total.backward()
                        return total,terms,stats,aux
                    if recipe.get('oom_retry_skip',False) and gpu:
                        def cleanup():
                            import gc
                            optimizer.zero_grad(set_to_none=True)
                            gc.collect();torch.cuda.empty_cache()
                            restore_rng_state(rng,device)
                        result,offload,oom_errors=sample_with_oom_retry(attempt,cleanup)
                        if oom_errors:
                            event=dict(epoch=ep+1,slot=cursor,UID=rows[i]['UID'],id=rows[i].get('id'),
                                status='SKIPPED_AFTER_RETRY' if result is None else 'RETRY_SUCCEEDED',
                                updates=updates,errors=oom_errors,elapsed_seconds=elapsed())
                            append_json(output/'oom_events.jsonl',event)
                        if result is None:
                            oom_skips.append(event)
                            if cursor+1==len(rows):
                                evaluation_phase=phase
                                pending_evaluation=ep+1 if evaluation_due(ep+1,phase,recipe) else None
                                save(ep+1,0)
                            continue
                        total,terms,stats,aux=result
                        del result
                    else:total,terms,stats,aux=attempt(offload)
                    if stopped:
                        optimizer.zero_grad(set_to_none=True); restore_rng_state(rng, device)
                        reason = 'USER_STOP'; save(ep, cursor); break
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step(); updates += 1
                    last_metric=dict(epoch=ep+1,UID=rows[i]['UID'],update=updates,phase=model.dp53_phase,
                        loss=float(total.detach()),losses={k:float(v.detach()) for k,v in terms.items()},metrics=stats,
                        grad_norm=float(norm),auxiliary=aux,elapsed_seconds=elapsed(),
                        compute_wall_seconds=time.perf_counter()-tick,
                        activation_cpu_offload=offload,input_pair_count=pair_n,precision=precision)
                    append_json(output/'metrics.jsonl',last_metric)
                    if cursor+1 == len(rows):
                        evaluation_phase = phase
                        pending_evaluation = ep+1 if evaluation_due(ep+1,phase,recipe) else None
                        save(ep+1, 0)
                    elif recipe['save_every_updates'] is not None and updates % recipe['save_every_updates'] == 0:
                        save(ep, cursor+1)
                else:
                    slot = 0
                    if pending_evaluation is not None:
                        if not evaluate(ep+1):
                            reason = 'USER_STOP' if stopped else 'TIME_LIMIT'; save(ep+1, 0); break
                        pending_evaluation = None
                        if not accept_global(ep+1):
                            reason='GLOBAL_GATE_NOT_MET';save(ep+1,0);break
                        save(ep+1, 0)
                    continue
                break
            if reason=='MATCHED_UPDATE_LIMIT':
                if evaluate(pending_evaluation):pending_evaluation=None
                save(ep,cursor)
            write_json(output/'completion.json', dict(reason=reason, updates=updates,
                elapsed_seconds=elapsed(), pending_evaluation=pending_evaluation,
                oom_skipped_exposures=len(oom_skips),complete_no_skip=len(oom_skips)==0,
                trained_successfully_not_claimed=True))
        except Exception as exc:
            write_json(output/'failure.json', dict(error=repr(exc), updates=updates,
                       recovery=str(recovery), elapsed_seconds=elapsed()))
            raise
        finally:
            data._executor.shutdown(wait=True)


if __name__ == '__main__':
    main()
