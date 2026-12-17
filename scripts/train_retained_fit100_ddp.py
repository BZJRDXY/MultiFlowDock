"""Fixed-panel retained Trunk: DDP training and separate GPU evaluation.

No scientific loss/model changes: reuse the verified no-center per-UID loss.
The controller holds cooperative leases; torchrun workers must not be started
independently. Natural epochs have no dropped or positive-weight padded UID.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'tools')]
GPU_UUIDS = {
    0: 'GPU-8d872a9f-d9cc-b6be-b5f7-042b7c509612',
    1: 'GPU-2ff06ccb-2f0b-1ea8-07d9-3756df04ecd1',
    2: 'GPU-b1fa758f-cee6-8496-ef22-9e437f105e5b',
    3: 'GPU-d4cec2ba-5995-0bef-cbb2-228c9ebb3521',
    4: 'GPU-4608c05c-7504-c3d1-ebe6-4ffaa8d91b87',
}


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def groups(order, world):
    """Last group stays short; zero-weight placeholders are not exposures."""
    if world < 1 or len(order) != len(set(order)):
        raise ValueError('INVALID_NATURAL_EPOCH_ORDER')
    return [order[i:i + world] for i in range(0, len(order), world)]


def check_component_identity(state, expected):
    if state.get('identity') != expected:
        raise ValueError('FOREIGN_EVALUATION_COMPONENT')


def loss_multiplier(active, real_n, world):
    if not 1 <= real_n <= world:
        raise ValueError('INVALID_REAL_GROUP_SIZE')
    return world / real_n if active else 0.


def lr_scale(exposures, group_n, population, epochs):
    # Same natural-epoch phases as the previous capacity course, not raw
    # optimizer-step counts that would change with world size.
    ramp = min(1., (exposures + group_n) / (2 * population))
    fraction = max(0., (exposures - 10 * population) / max(1, (epochs - 10) * population))
    return ramp * (.1 + .9 * (1 + math.cos(math.pi * min(1., fraction))) / 2)


def validate_rows(rows):
    if len(rows) != 100 or len({r['UID'] for r in rows}) != 100:
        raise ValueError('REQUIRES_ORIGINAL100_UNIQUE_UIDS')
    if sum(r['actual_chain_n'] == 1 for r in rows) != 50:
        raise ValueError('REQUIRES_50_SINGLE_50_MULTI')


def summary(records):
    metrics = [r['metrics'] for r in records]
    result = {'population': len(records), 'valid': sum(bool(m.get('valid')) for m in metrics)}
    for key in ('precision', 'recall', 'IoU', 'center_error_A'):
        values = [m[key] for m in metrics if m.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
        result[key + '_n'] = len(values)
    for key in ('false_positive', 'false_negative', 'unknown_predicted_residues'):
        result[key] = sum(m[key] for m in metrics if m.get(key) is not None)
    result['known_exact'] = sum(m.get('false_positive') == 0 and m.get('false_negative') == 0 for m in metrics)
    result['known_exact_no_unknown'] = sum(m.get('false_positive') == 0 and m.get('false_negative') == 0
        and m.get('unknown_predicted_residues') == 0 for m in metrics)
    result['global_gate_passes'] = sum(m.get('recall') is not None and m['recall'] >= .8
        and m['predicted_residues'] / m['receptor_residues'] <= .75 for m in metrics)
    return result


def load_model(recipe, device):
    import numpy as np
    import torch
    from static_trunk_v5_audit_utils import checkpoint_static_state, static_trunk_from_checkpoint_cfg
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    random.seed(recipe['seed']); np.random.seed(recipe['seed']); torch.manual_seed(recipe['seed'])
    checkpoint, state = checkpoint_static_state(recipe['parent'])
    if checkpoint.get('step', checkpoint.get('global_step')) != 318353:
        raise ValueError('PARENT_MUST_BE_ORIGINAL318353')
    parent = static_trunk_from_checkpoint_cfg(checkpoint)
    parent.load_state_dict(state, strict=True)
    model, migration = migrate_parent(parent)
    del parent, state
    model.to(device)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p = 0.
        if hasattr(module, 'ligand_geometry_dropout'): module.ligand_geometry_dropout = 0.
    return model, checkpoint_cfg_ns(checkpoint), migration


def make_data(recipe, device, cfg):
    from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    panel = json.loads(Path(recipe['panel']).read_text())
    rows = panel['training']
    validate_rows(rows)
    data_class=ConditionalDP53Data
    extra={}
    if 'instance_reference_policies' in recipe:
        from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
        data_class=InstanceReferenceData
        extra['instance_reference_policies']=recipe['instance_reference_policies']
    data = data_class(rows, device, cfg, workers=4, cache_entries=100,
                      equivalent_samples=recipe['equivalent_samples'],**extra)
    return rows, data


def training(recipe, root, qualify=False, resume=False):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from static_trunk_v5_audit_utils import autocast_context
    from multiflowdock.train.static_dp53 import DP53LossWeights, make_optimizer
    from multiflowdock.train.static_retained_no_center import loss_for, OBJECTIVE_ID
    if 'instance_reference_policies' in recipe:
        from multiflowdock.train.static_retained_multi_reference import loss_for, OBJECTIVE_ID
    from multiflowdock.dynamic_v2.recovery import capture_rng_state, restore_rng_state
    from train_static_sc53 import atomic_save

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world != 3 or os.environ['CUDA_VISIBLE_DEVICES'] != ','.join(GPU_UUIDS[i] for i in (2, 3, 4)):
        raise ValueError('REQUIRES_AUTHORIZED_GPU234_WORLD3')
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl', timeout=timedelta(minutes=15), device_id=device)
    started = time.monotonic()
    model, cfg, migration = load_model(recipe, device)
    optimizer = make_optimizer(model, membership_lr=1e-4, center_lr=1e-4, shared_lr=1e-4, weight_decay=.01)
    for group in optimizer.param_groups: group['base_lr'] = group['lr']
    weights = DP53LossWeights(1, 1, 1, 1)
    rows, data = make_data(recipe, device, cfg)
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    epoch = cursor = updates = exposures = 0
    global_complete = False
    pending = None
    rng_to_restore = None
    last_metric = None
    inherited_seconds = 0.
    recovery = root / 'training_state_latest.pt'
    if resume:
        saved = torch.load(recovery, map_location='cpu', mmap=True, weights_only=False)
        if saved['recipe'] != recipe or saved['objective_id'] != OBJECTIVE_ID or len(saved['rng_by_rank']) != world:
            raise ValueError('DDP_RESUME_CONTRACT_CHANGED')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        epoch, cursor, updates, exposures = (saved[k] for k in ('epoch', 'cursor', 'updates', 'exposures'))
        global_complete, pending = saved['global_complete'], saved['pending_evaluation']
        rng_to_restore = saved['rng_by_rank'][rank]
        inherited_seconds = saved['elapsed_seconds']
        last_metric = saved.get('last_metric')
        del saved
        # Keep only the committed journal on explicit recovery; never discard
        # evidence of a branch beyond the saved model.
        if rank == 0:
            from train_static_dp53 import reconcile_metrics
            reconcile_metrics(root / 'metrics.jsonl', updates, last_metric)
    elif rank == 0:
        put(root / 'migration.json', migration)
        put(root / 'contract.json', dict(recipe=recipe, objective_id=OBJECTIVE_ID,
            precision='bf16', world_size=world, per_rank_batch=1, grad_accum=1,
            effective_batch='3, final natural-epoch group 1', epoch_population=100,
            maximum_updates=3400, maximum_exposures=10000, initialization='original318353_weights_fresh_Adam',
            loss_reduction='mean_of_existing_per_UID_objectives; zero_weight_tail_padding',
            inactive=['center_auxiliary','Dynamic','RL','teacher_distillation'],
            optimizer_state='fresh_initialization; continuous_across_global_joint',
            scaler='none_BF16', OOM_policy='stop_and_preserve_last_complete_state_no_skips'))

    class Objective(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.network = model; self.record = None
        def forward(self, index, active, real_n):
            kwargs, _ = data.forward_inputs(index)
            with autocast_context(device): result = self.network(**kwargs)
            # TARGET opens strictly after the network has chosen routes.
            legacy, inputs, targets = data.loss_inputs(index)
            loss, terms, metrics, aux = loss_for(result, inputs, targets, weights, legacy=legacy, cfg=cfg)
            self.record = dict(UID=rows[index]['UID'], id=rows[index]['id'],
                loss=float(loss.detach()), losses={k: float(v.detach()) for k, v in terms.items()},
                metrics=metrics, auxiliary=aux)
            return loss * loss_multiplier(active, real_n, world)

    objective = Objective()
    wrapped = None
    current_phase = None
    def set_phase(phase):
        nonlocal wrapped, current_phase, rng_to_restore
        if phase == current_phase: return
        if wrapped is not None: del wrapped
        model.set_phase(phase); model.train()
        wrapped = DistributedDataParallel(objective, device_ids=[rank], output_device=rank,
            find_unused_parameters=True, broadcast_buffers=False)
        current_phase = phase
        if rng_to_restore is not None:
            restore_rng_state(rng_to_restore, device); rng_to_restore = None

    def elapsed(): return inherited_seconds + time.monotonic() - started

    def save():
        states = [None] * world
        dist.all_gather_object(states, capture_rng_state(device))
        if rank == 0:
            atomic_save(recovery, dict(recipe=recipe, objective_id=OBJECTIVE_ID,
                model=model.state_dict(), optimizer=optimizer.state_dict(), rng_by_rank=states,
                epoch=epoch, cursor=cursor, updates=updates, exposures=exposures,
                global_complete=global_complete, pending_evaluation=pending,
                elapsed_seconds=elapsed(), last_metric=last_metric))
        dist.barrier()

    def request_evaluation(ep, phase):
        if rank == 0:
            destination = Path(recipe['components']) / f'epoch{ep:04d}.pt'
            identity=dict(run=str(root.resolve()),objective_id=OBJECTIVE_ID,epoch=ep,phase=phase,
                          updates=updates,exposures=exposures,parent=recipe['parent'])
            if destination.exists():
                existing=torch.load(destination,map_location='cpu',mmap=True,weights_only=False)
                check_component_identity(existing,identity)
                del existing
            else:
                atomic_save(destination, dict(architecture_id=model.architecture_id, model=model.state_dict(),
                    identity=identity,**identity))
            put(root / 'evaluation_requests' / f'epoch{ep:04d}.json', dict(epoch=ep, phase=phase,
                checkpoint=str(destination), updates=updates, exposures=exposures,identity=identity))
        dist.barrier()

    def wait_evaluation(ep):
        if rank == 0:
            path = root / 'evaluations' / f'epoch{ep:04d}_summary.json'
            while not path.exists():
                if any((root / f'evaluator{r}_failure.json').exists() for r in (0, 1)):
                    raise RuntimeError('EVALUATOR_FAILED')
                time.sleep(1)
            result = json.loads(path.read_text())
        else: result = None
        values = [result]; dist.broadcast_object_list(values, src=0)
        return values[0]

    try:
        if qualify:
            # Largest actual pair-table cases, not three easy placeholder PTs.
            chosen = sorted(range(len(rows)), key=lambda i: rows[i]['n_res'] * rows[i]['ligand_heavy_atoms'], reverse=True)[:3]
            for phase in ('global', 'joint'):
                set_phase(phase); optimizer.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats(device)
                loss = wrapped(chosen[rank], True, world); loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                records = [None] * world
                dist.all_gather_object(records, dict(objective.record, phase=phase, grad_norm=float(norm),
                    peak_bytes=torch.cuda.max_memory_allocated(device)))
                norms = [r['grad_norm'] for r in records]
                if max(norms)-min(norms) > 1e-5*max(1., max(norms)):
                    raise ValueError('DDP_SYNCHRONIZED_GRADIENT_NORMS_DIFFER')
                if rank == 0: append(root / 'qualification.jsonl', dict(phase=phase, records=records))
            if rank == 0: put(root / 'qualification_completion.json', dict(status='PASS',
                temporary_updates=2, formal_updates=0, elapsed_seconds=elapsed(), inherited_by_formal=False))
            return
        if not resume:
            set_phase('global'); pending = 0
            save()
        if pending is not None:
            global_complete=resume_pending(pending,global_complete,request_evaluation,wait_evaluation)
            pending = None
        set_phase('joint' if global_complete else 'global')
        if rng_to_restore is not None:
            restore_rng_state(rng_to_restore, device); rng_to_restore = None
        while epoch < recipe['epochs']:
            phase = 'joint' if global_complete else 'global'
            set_phase(phase)
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(recipe['seed'] + epoch)).tolist()
            epoch_groups = groups(order, world)
            while cursor < len(epoch_groups):
                flag = torch.tensor(int(stopped or (root / 'graceful_stop.request').exists()), device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                if flag.item():
                    save()
                    if rank == 0: put(root / 'completion.json', dict(reason='USER_STOP', epoch=epoch,
                        cursor=cursor, updates=updates, exposures=exposures, elapsed_seconds=elapsed()))
                    return
                if any((root / f'evaluator{r}_failure.json').exists() for r in (0, 1)):
                    raise RuntimeError('EVALUATOR_FAILED')
                group = epoch_groups[cursor]
                index = group[rank] if rank < len(group) else group[0]
                upcoming = [g[rank] for g in epoch_groups[cursor:cursor+3] if rank < len(g)]
                data.prefetch_inputs(upcoming)
                factor = lr_scale(exposures, len(group), len(rows), recipe['epochs'])
                for item in optimizer.param_groups: item['lr'] = item['base_lr'] * factor
                optimizer.zero_grad(set_to_none=True)
                tick = time.monotonic()
                loss = wrapped(index, rank < len(group), len(group))
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                records = [None] * world
                dist.all_gather_object(records, objective.record if rank < len(group) else None)
                updates += 1; exposures += len(group); cursor += 1
                if rank == 0:
                    last_metric = dict(update=updates, epoch=epoch+1, cursor=cursor,
                        phase=phase, exposures=exposures, learning_rate=optimizer.param_groups[0]['lr'],
                        grad_norm=float(norm), samples=[r for r in records if r is not None],
                        elapsed_seconds=elapsed(), step_wall_seconds=time.monotonic()-tick)
                    append(root / 'metrics.jsonl', last_metric)
                    put(root / 'state.json', dict(status='TRAINING', epoch=epoch+1, cursor=cursor,
                        phase=phase, updates=updates, exposures=exposures, elapsed_seconds=elapsed()))
                if updates % 100 == 0: save()
            epoch += 1; cursor = 0
            if exposures != epoch*len(rows) or updates != epoch*len(epoch_groups):
                raise ValueError('NATURAL_EPOCH_EXPOSURE_OR_UPDATE_MISMATCH')
            pending = epoch if phase == 'global' or epoch % 5 == 0 or epoch == recipe['epochs'] else None
            save()
            if pending is not None:
                request_evaluation(epoch, phase)
                if phase == 'global':
                    result = wait_evaluation(epoch)
                    if epoch >= 2: global_complete = result['all']['global_gate_passes'] >= 80
                    if epoch == 10 and not global_complete: raise RuntimeError('GLOBAL_GATE_NOT_MET')
                pending = None
                save()
        wait_evaluation(recipe['epochs'])
        if rank == 0:
            put(root / 'training_complete.json', dict(reason='EPOCH_LIMIT', epochs=epoch,
                updates=updates, exposures=exposures, elapsed_seconds=elapsed(), scientific_success_not_assumed=True))
    except Exception as exc:
        put(root / f'rank{rank}_failure.json', dict(error=repr(exc), epoch=epoch, cursor=cursor,
            updates=updates, exposures=exposures, elapsed_seconds=elapsed()))
        raise
    finally:
        data._executor.shutdown(wait=True)
        dist.destroy_process_group()


def evaluating(recipe, root, worker):
    import torch
    from static_trunk_v5_audit_utils import autocast_context
    from multiflowdock.train.static_dp53 import DP53LossWeights
    from multiflowdock.train.static_retained_no_center import loss_for
    if 'instance_reference_policies' in recipe:
        from multiflowdock.train.static_retained_multi_reference import loss_for
    torch.cuda.set_device(0); torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda:0')
    model, cfg, _ = load_model(recipe, device)
    rows, data = make_data(recipe, device, cfg)
    weights = DP53LossWeights(1, 1, 1, 1)
    try:
        while True:
            for path in sorted((root / 'evaluation_requests').glob('epoch*.json')):
                request = json.loads(path.read_text()); ep = request['epoch']
                destination = root / 'evaluations' / f'epoch{ep:04d}_rank{worker}.json'
                if destination.exists(): continue
                state = torch.load(request['checkpoint'], map_location='cpu', mmap=True, weights_only=False)
                expected=dict(run=str(root.resolve()),parent=recipe['parent'],
                    objective_id=('retained-complete-instance-set-no-center-v2' if 'instance_reference_policies' in recipe
                                  else 'retained-instance-pocket-set-no-center-v1'),
                    **{k:request[k] for k in ('epoch','phase','updates','exposures')})
                check_component_identity(request,expected)
                check_component_identity(state,expected)
                model.load_state_dict(state['model'], strict=True); del state
                model.set_phase(request['phase']); model.eval()
                records = []
                for index in range(worker, len(rows), 2):
                    data.prefetch_inputs(list(range(index, min(len(rows), index+6), 2)))
                    kwargs, _ = data.forward_inputs(index)
                    generator = torch.Generator(device=device).manual_seed(recipe['seed'] + ep*len(rows)+index)
                    with torch.no_grad(), autocast_context(device):
                        result = model(**kwargs, seed_generator=generator)
                        partner = (model(**kwargs, instance_seed_index=int(kwargs['instance_permutation'][result.seed_index]))
                            if kwargs.get('instance_permutation') is not None else None)
                    legacy, inputs, targets = data.loss_inputs(index)
                    with torch.no_grad():
                        loss, _, metrics, aux = loss_for(result, inputs, targets, weights, legacy=legacy, cfg=cfg)
                        if partner is not None:
                            _, _, other, _ = loss_for(partner, inputs, targets, weights, legacy=legacy, cfg=cfg)
                            other['raw_masks_differ'] = not torch.equal(result.pocket_res_mask, partner.pocket_res_mask)
                            other['center_displacement_A'] = (float((result.center-partner.center).norm())
                                if result.valid and partner.valid else None)
                            metrics['paired_seed_diagnostic'] = other
                        if 'instance_reference_policies' in recipe and not result.global_only:
                            metrics['complete_instance_queries']=[]
                            for reference_id,seed in data.diagnostic_seeds(index,result.seed_index):
                                with autocast_context(device): alternative=model(**kwargs,instance_seed_index=seed)
                                _,_,other,_=loss_for(alternative,inputs,targets,weights,legacy=legacy,cfg=cfg)
                                other.update(query_map_id=reference_id,
                                    raw_masks_differ=not torch.equal(result.pocket_res_mask,alternative.pocket_res_mask))
                                metrics['complete_instance_queries'].append(other)
                    records.append(dict(epoch=ep, UID=rows[index]['UID'], id=rows[index]['id'],
                        actual_chain_n=rows[index]['actual_chain_n'], objective=float(loss), metrics=metrics, auxiliary=aux))
                    put(root / f'evaluator{worker}_state.json', dict(status='EVALUATING', epoch=ep,
                        measured=len(records), expected=50, id=rows[index]['id']))
                put(destination, records)
                if worker == 0:
                    peer = root / 'evaluations' / f'epoch{ep:04d}_rank1.json'
                    while not peer.exists():
                        if (root / 'evaluator1_failure.json').exists(): raise RuntimeError('EVALUATOR1_FAILED')
                        time.sleep(.5)
                    merged = records + json.loads(peer.read_text())
                    by_uid = {r['UID']: r for r in merged}
                    if len(merged) != 100 or set(by_uid) != {r['UID'] for r in rows}:
                        raise ValueError('EVALUATION_POPULATION_MISMATCH')
                    merged = [by_uid[r['UID']] for r in rows]
                    put(root / 'evaluations' / f'epoch{ep:04d}.json', merged)
                    put(root / 'evaluations' / f'epoch{ep:04d}_summary.json', dict(epoch=ep,
                        phase=request['phase'], updates=request['updates'], exposures=request['exposures'],
                        all=summary(merged), single=summary([r for r in merged if r['actual_chain_n']==1]),
                        multi=summary([r for r in merged if r['actual_chain_n']>1])))
            if (root / 'evaluation_stop.request').exists(): break
            time.sleep(1)
        put(root / f'evaluator{worker}_completion.json', dict(status='EXITED'))
    except Exception as exc:
        put(root / f'evaluator{worker}_failure.json', dict(error=repr(exc)))
        raise
    finally: data._executor.shutdown(wait=True)


def resume_pending(ep, global_complete, publish, wait):
    phase='joint' if global_complete else 'global'
    publish(ep,phase)
    result=wait(ep)
    if result['phase']!=phase: raise ValueError('PENDING_EVALUATION_PHASE_MISMATCH')
    if phase=='joint': return True
    passed=ep>=2 and result['all']['global_gate_passes']>=80
    if ep==10 and not passed: raise RuntimeError('GLOBAL_GATE_NOT_MET')
    return passed


def controller(recipe, root, resume=False):
    import fcntl
    lock_root = Path('/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks')
    if not root.resolve().is_relative_to(Path('/data/exp/users/wuzheyu/outputs/evaluations')):
        raise ValueError('PRO_OUTPUT_OUTSIDE_EVALUATIONS')
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        Path(recipe['components']).mkdir(parents=True,exist_ok=False)
    elif (root/'completion.json').exists() and json.loads((root/'completion.json').read_text()).get('status')=='COMPLETE':
        raise ValueError('COMPLETED_RUN_NOT_AN_EXECUTION_QUEUE')
    else:
        for name in ('graceful_stop.request', 'evaluation_stop.request', 'controller_failure.json',
                     'evaluator0_failure.json','evaluator1_failure.json'):
            path=root/name
            if path.exists(): path.rename(path.with_name(path.name+'.before_resume_'+str(time.time_ns())))
    (root / 'evaluation_requests').mkdir(exist_ok=True); (root / 'evaluations').mkdir(exist_ok=True)
    children = []
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
        (root/'graceful_stop.request').touch()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    with ExitStack() as stack:
        for path, mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'), fcntl.LOCK_SH),
                           (root / 'writer.lock', fcntl.LOCK_EX)] + [(lock_root/f'gpu{i}.lock',fcntl.LOCK_EX) for i in range(5)]:
            stream = stack.enter_context(path.open('a')); fcntl.flock(stream, mode | fcntl.LOCK_NB)
        observed = subprocess.check_output(['nvidia-smi', '-i', '0,1,2,3,4',
            '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'], text=True)
        for line in observed.splitlines():
            index, uuid, memory, utilization = [x.strip() for x in line.split(',')]
            if GPU_UUIDS[int(index)] != uuid or float(memory)>128 or float(utilization)!=0 or uuid in apps:
                raise RuntimeError('AUTHORIZED_GPU_NOT_IDLE:' + line)
        put(root / 'launch.json', dict(recipe=recipe, source=str(ROOT), controller_pid=os.getpid(),
            gpu_admission=observed, training_GPUs=[2,3,4], evaluation_GPUs=[0,1], started_unix=time.time()))
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            CUBLAS_WORKSPACE_CONFIG=':4096:8', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
        args = [sys.executable, '-u', str(Path(__file__).resolve()), '--recipe', str(root / 'recipe.json')]
        put(root / 'recipe.json', recipe)
        train_env = dict(env, CUDA_VISIBLE_DEVICES=','.join(GPU_UUIDS[i] for i in (2,3,4)))
        train_command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=3',
            str(Path(__file__).resolve()), '--recipe', str(root / 'recipe.json'), '--role', 'train']
        try:
            if not resume:
                with (root / 'qualification.log').open('w') as log:
                    result = subprocess.run(train_command + ['--qualify'], env=train_env, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode: raise RuntimeError('THREE_RANK_QUALIFICATION_FAILED')
            for worker in (0,1):
                log = stack.enter_context((root / f'evaluator{worker}.log').open('a'))
                child = subprocess.Popen(args+['--role','evaluate','--worker',str(worker)],
                    env=dict(env,CUDA_VISIBLE_DEVICES=GPU_UUIDS[worker]), stdout=log, stderr=subprocess.STDOUT)
                children.append(child)
            log = stack.enter_context((root / 'training.log').open('a'))
            trainer = subprocess.Popen(train_command+(['--resume'] if resume else []), env=train_env,
                stdout=log, stderr=subprocess.STDOUT)
            children.append(trainer)
            put(root / 'controller_state.json', dict(status='TRAINING', train_pid=trainer.pid,
                evaluator_pids=[c.pid for c in children[:2]]))
            while trainer.poll() is None:
                if any(c.poll() is not None for c in children[:2]):
                    (root / 'graceful_stop.request').touch()
                    raise RuntimeError('EVALUATOR_EXITED_DURING_TRAINING')
                time.sleep(2)
            if trainer.returncode: raise RuntimeError('DDP_TRAINING_FAILED')
            if not stopped and not (root / 'training_complete.json').exists():
                raise RuntimeError('TRAINING_EXITED_WITHOUT100_EPOCH_COMPLETION')
            (root / 'evaluation_stop.request').touch()
            for child in children[:2]:
                if child.wait(timeout=120): raise RuntimeError('EVALUATOR_EXIT_FAILED')
            result=(json.loads((root/'evaluations'/'epoch0100_summary.json').read_text()) if not stopped else None)
            put(root / 'completion.json', dict(status='USER_STOP' if stopped else 'COMPLETE', result=result,
                all_children_exited=True, scientific_success_not_assumed=True))
            put(root / 'controller_state.json',dict(status='USER_STOP' if stopped else 'COMPLETE'))
        except Exception as exc:
            (root/'evaluation_stop.request').touch(); (root/'graceful_stop.request').touch()
            for child in reversed(children):
                if child.poll() is None: child.terminate()
            for child in reversed(children):
                try: child.wait(timeout=120)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
            put(root/'controller_failure.json',dict(error=repr(exc), child_returncodes=[c.returncode for c in children]))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--role', choices=('controller','train','evaluate'), default='controller')
    parser.add_argument('--worker', type=int, choices=(0,1))
    parser.add_argument('--qualify', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args=parser.parse_args(); recipe=json.loads(args.recipe.read_text())
    if recipe['epochs'] != 100 or recipe['without_center'] is not True: raise ValueError('FIXED100_NO_CENTER_REQUIRED')
    if 'instance_reference_policies' in recipe and recipe.get('equivalent_samples'):
        raise ValueError('MULTI_REFERENCE_RECIPE_REQUIRES_EMPTY_LEGACY_WHITELIST')
    root=Path(recipe['output'])
    if args.role=='controller':controller(recipe,root,args.resume)
    elif args.role=='train':training(recipe,root,args.qualify,args.resume)
    else:evaluating(recipe,root,args.worker)


if __name__ == '__main__': main()
