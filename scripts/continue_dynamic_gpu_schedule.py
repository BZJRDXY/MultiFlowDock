"""Safely stop one existing Dynamic run, then reuse its config for 0123 -> 23."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time


def training_args(saved, run):
    saved = dict(saved)
    for key in ('stop_at', 'init_checkpoint', 'resume_state'):
        saved.pop(key, None)
    saved.update(outdir=str(run), epochs=sys.maxsize, max_steps=0,
                 batch_size=1, allow_world_size_transition=1)
    result = []
    for key, value in saved.items():
        if value is None:
            continue
        for item in value if isinstance(value, list) else [value]:
            result.extend(['--' + key.replace('_', '-'), str(int(item) if isinstance(item, bool) else item)])
    return result


def active_writers(run):
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            argv = proc.joinpath('cmdline').read_bytes().decode().split('\0')
        except (OSError, UnicodeError):
            continue
        if str(run) in argv and any(Path(arg).name in {
                'train_dynamic_v2.py', 'run_dynamic_v2_auto_oom.py',
                'run_dynamic_v2_gpu_transition.py'} for arg in argv):
            found.append(int(proc.name))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--switch-at', required=True)
    args = p.parse_args()
    run = args.run.resolve()
    base = Path('/home/dataset-local/data_local/wuzheyu')
    if run.parent != base / 'outputs':
        raise ValueError('Expected one existing training directory under outputs')
    deadline = datetime.fromisoformat(args.switch_at)
    if deadline.tzinfo is None:
        raise ValueError('Explicit timezone required')
    config_path = run / 'run_config.json'
    recovery = run / 'recovery/training_state_latest.pt'
    if not config_path.is_file() or not recovery.is_file():
        raise FileNotFoundError('Existing config and complete recovery required')
    import fcntl
    lock = (run / '.gpu_schedule.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lock.fileno(), True)
    writers = active_writers(run)
    if writers:
        print(f'[GRACEFUL_STOP] writers={writers}; files retained', flush=True)
        (run / 'graceful_stop.request').write_text('user_requested_gpu_schedule\n')
        started = time.monotonic()
        while active_writers(run):
            if time.monotonic() - started > 1800:
                raise TimeoutError('Old writers still alive; no new process launched, no forced kill')
            time.sleep(2)
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from multiflowdock.dynamic_v2.recovery import validate_recovery_payload
    state = torch.load(recovery, map_location='cpu', weights_only=False)
    contract = state['training_contract']
    world = 2 if time.time() >= deadline.timestamp() else 4
    expected = dict(contract, world_size=world, grad_accum_steps=4 // world, epochs=sys.maxsize)
    validate_recovery_payload(state, expected, world, allow_world_size_transition=True)
    print(f"[RECOVERY] step={state['global_step']} epoch={state['epoch']} "
          f"batch_offset={state['completed_batches_in_epoch']}", flush=True)
    print('[MODE] preserve model/optimizer/data/loss/OOM state; effective_batch=4; no final deadline', flush=True)
    print(f'[SWITCH_AT] {deadline.isoformat()}', flush=True)
    del state
    saved = json.loads(config_path.read_text())['args']
    command = [sys.executable, str(Path(__file__).with_name('run_dynamic_v2_gpu_transition.py')),
               '--switch-at', args.switch_at, '--recovery-save-every-steps', '50', '--',
               *training_args(saved, run)]
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
