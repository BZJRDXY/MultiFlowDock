#!/usr/bin/env bash
# User-authorized 21-UID expansion: graceful stop, weights-only warm start, 20 full passes.
set -Eeuo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
SOURCE="$BASE/outputs/dynamic_expanded20_20261009_124650_13536"
NEW_SOURCES="$BASE/datasets/cache/RNP_PT_delta_transfer_20261010_194635/all_new_pt_sources.json"
STAMP=$(date +%Y%m%d_%H%M%S)_$$
TASK="$BASE/datasets/cache/Dynamic_FullPT_A100_$STAMP"
SMOKE="$BASE/outputs/evaluations/dynamic_fullpt_smoke_$STAMP"
RUN="$BASE/outputs/dynamic_fullpt20_$STAMP"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
export EQUIFORMER_ROOT="$BASE/software/equiformer_v3"
export CUDA_VISIBLE_DEVICES=2,3
# Prevent two migration drivers from concurrently stopping/launching this same source.
exec 9>"$SOURCE/fullpt_migration.lock"
flock -n 9 || { echo '[STOP] Full-PT migration driver already active'; exit 1; }

"$PYTHON" - "$SOURCE" "$NEW_SOURCES" <<'PY'
import json, sys, time
from pathlib import Path
import torch
from scripts.schedule_dynamic_all_pt_gpu_switch import wrappers, state
from tools.prepare_a100_dynamic_expansion import population_from_source
from multiflowdock.dynamic_v2.contracts import DYNAMIC_V2_ARCHITECTURE_ID
from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT

source, new_path = map(Path, sys.argv[1:])
checkpoint = source/'recovery/training_state_latest.pt'
before = checkpoint.stat().st_mtime_ns
saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
contract = saved['training_contract']
assert saved['checkpoint_format'] == DYNAMIC_V2_RECOVERY_FORMAT
assert contract['architecture_id'] == DYNAMIC_V2_ARCHITECTURE_ID
assert contract['world_size'] == 2 and contract['batch_size_per_rank'] == 1 and contract['grad_accum_steps'] == 2
assert contract['dataset_sample_n'] == 38827 and contract['epochs'] == 20
assert contract['time_sampling_policy'] == 'startup_mixture_v1'
assert contract['protein_source_policy'] == 'apo_near_v1'
assert contract['ligand_endpoint_target_policy'] == 'best_legal_reachable_v1'
new = json.loads(new_path.read_text())
assert new['total'] == 3596
population = population_from_source(contract, new)
assert population['selected_n'] == 38848 and population['added_uid_n'] == 21
assert not population['duplicate_uid_rows']
for name in ('oom_quarantine_sample_uids.txt', 'activation_cpu_offload_sample_uids.txt'):
    assert (source/name).is_file(), name
live = wrappers(source.resolve())
assert len(live) == 1, f'Expected exactly one source wrapper; no stop sent: {live}'
print('[FULL_PT_PREFLIGHT]', json.dumps(dict(selected_n=38848,added_uid_n=21,source_step=saved['global_step'])), flush=True)
del saved, population
request = source/'graceful_stop.request'
if not request.exists():
    request.write_text('user_requested_fullpt_population_migration\n')
print('[STOP_REQUEST]', live, flush=True)
deadline, report = time.monotonic()+7200, time.monotonic()+60
while wrappers(source.resolve()):
    if time.monotonic() > deadline:
        raise TimeoutError('Graceful stop timeout; no force kill sent')
    if time.monotonic() > report:
        print('[WAITING_FOR_GRACEFUL_STOP]', flush=True); report=time.monotonic()+60
    time.sleep(3)
for _ in range(20):
    status = state(source)
    if status.get('status') == 'stopped': break
    time.sleep(3)
assert status.get('status') == 'stopped' and status.get('return_code') == 0, status.get('status')
assert checkpoint.stat().st_mtime_ns > before
saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
assert saved['save_reason'] == 'graceful_interrupt'
assert saved['training_contract'] == contract
assert saved['optimizer'] and len(saved['rng_states_by_rank']) == 2
print('[SAFE_STOP_COMPLETE]', json.dumps(dict(step=saved['global_step'],epoch=saved['epoch'],position=saved['completed_batches_in_epoch'])), flush=True)
PY

"$PYTHON" tools/prepare_a100_dynamic_expansion.py --base "$BASE" \
  --source-run "$SOURCE" --new-sources "$NEW_SOURCES" --workspace "$TASK"
INIT="$BASE/outputs/ckpt/denoiser/$(basename "$TASK")/denoiser_expansion_init.pt"
echo '[SMOKE] GPU2/3, four source families, two updates, global batch4'
env BASE="$BASE" RUN="$SMOKE" GPUS=2,3 EPOCHS=2 MAX_STEPS=2 FOREGROUND=1 \
  INIT_CKPT="$INIT" TRAINING_SUBSET="$TASK/smoke_population.json" \
  INHERIT_OOM_STATE_FROM="$TASK" bash scripts/run_dynamic_all_pt.sh
"$PYTHON" - "$SMOKE" "$TASK" <<'PY'
import json, sys, torch
from pathlib import Path
run, task = map(Path, sys.argv[1:])
status=json.loads((run/'auto_oom_state.json').read_text())
saved=torch.load(run/'recovery/training_state_latest.pt',map_location='cpu',weights_only=False)
assert status['status']=='finished' and status['return_code']==0
assert saved['save_reason']=='budget_complete' and saved['global_step']==2
assert saved['training_contract']['dataset_sample_n']==4
population=json.loads((task/'population.json').read_text())
assert population['selected_n']==38848 and population['added_uid_n']==21
print('[FOUR_SOURCE_CUDA_SMOKE_PASS]', flush=True)
PY
echo '[FORMAL] Latest stopped weights (not smoke); fresh AdamW/RNG/counters; 38848 PT, 20 natural epochs'
env BASE="$BASE" RUN="$RUN" GPUS=2,3 EPOCHS=20 MAX_STEPS=0 FOREGROUND=1 \
  INIT_CKPT="$INIT" TRAINING_SUBSET="$TASK/population.json" \
  INHERIT_OOM_STATE_FROM="$SMOKE" bash scripts/run_dynamic_all_pt.sh
