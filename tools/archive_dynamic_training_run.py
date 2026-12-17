#!/usr/bin/env python3
"""Preserve a stopped Dynamic run under outputs/ckpt before manual cleanup."""
from __future__ import annotations

import argparse
from datetime import datetime
import filecmp
import json
import os
from pathlib import Path
import shutil


def copy_verified(source: Path, target: Path):
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target, follow_symlinks=True)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'SOURCE_CHANGED_DURING_ARCHIVE:{source}')
    if not filecmp.cmp(source, target, shallow=False):
        raise RuntimeError(f'COPY_MISMATCH:{source}')


def archive(run: Path, outputs: Path, load_checkpoint):
    run, outputs = run.resolve(), outputs.resolve()
    if run.parent != outputs or run.name == 'ckpt':
        raise ValueError('Expected one training directory directly inside outputs')
    state = run/'recovery/training_state_latest.pt'
    config = run/'run_config.json'
    if Path('/proc').is_dir():
        for process in Path('/proc').iterdir():
            if not process.name.isdigit() or int(process.name) == os.getpid():
                continue
            try:
                command = (process/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            except (OSError, PermissionError):
                continue
            if str(run) in command and any(name in command for name in (
                    'train_dynamic_v2.py', 'run_dynamic_v2_auto_oom.py', 'run_dynamic_v2_gpu_transition.py')):
                raise RuntimeError(f'TRAINING_STILL_ACTIVE:pid={process.name}')
    state_stat = state.stat()
    payload = load_checkpoint(state)
    required = ('model', 'optimizer', 'training_contract', 'rng_states_by_rank',
                'global_step', 'epoch', 'completed_batches_in_epoch')
    if any(k not in payload for k in required):
        raise ValueError('Not a complete training recovery checkpoint')
    contract = payload['training_contract']
    subset = Path(contract['subset_file'])
    # Original subset path remains part of the resume contract. Keep it unchanged.
    json.loads(config.read_text(encoding='utf-8'))
    if not subset.is_file():
        raise FileNotFoundError(subset)
    for root in contract['pt_roots']:
        if not (Path(root)/'root_manifest.json').is_file():
            raise FileNotFoundError(f'PT_ROOT_MISSING:{root}')

    destination = outputs/'ckpt/denoiser'/run.name/('preserved_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destination.mkdir(parents=True, exist_ok=False)
    copied = []
    def save(src, relative):
        copy_verified(src, destination/relative)
        copied.append(dict(source=str(src), archived=str(relative)))

    save(state, Path('run/recovery/training_state_latest.pt'))
    # Keep logs/configuration/coverage/commands; old model dumps and evidence archives
    # are not needed to restore this exact checkpoint.
    for src in sorted(run.rglob('*')):
        if src.is_file() and src.suffix.lower() in {'.json', '.jsonl', '.log', '.txt', '.sh', '.yaml', '.yml', '.tsv', '.csv'}:
            save(src, Path('run')/src.relative_to(run))
    for src in sorted(outputs.glob(run.name+'.*')):
        if src.is_file() and src.suffix.lower() in {'.json', '.jsonl', '.log', '.txt', '.sh'}:
            save(src, Path('adjacent')/src.name)
        elif src.is_dir() and src.name.endswith('.auto_oom_attempts'):
            for item in sorted(src.rglob('*')):
                if item.is_file() and item.suffix.lower() in {'.json', '.jsonl', '.log', '.txt', '.sh'}:
                    save(item, Path('adjacent')/src.name/item.relative_to(src))
    save(subset, Path('inputs/subset.json'))
    quarantine = sorted(payload.get('quarantined_sample_uids', []))
    (destination/'inputs/quarantined_sample_uids.txt').write_text(''.join(x+'\n' for x in quarantine), encoding='utf-8')
    receipt = dict(original_run=str(run), checkpoint='run/recovery/training_state_latest.pt',
                   global_step=payload['global_step'], epoch=payload['epoch'],
                   completed_batches_in_epoch=payload['completed_batches_in_epoch'],
                   quarantine_n=len(quarantine), original_subset=str(subset),
                   pt_roots=contract['pt_roots'], copied_files=copied,
                   restore_note='Before resume restore run/ to original_run, adjacent/ to outputs, and inputs/subset.json to original_subset if absent. Keep original code, environment, ESM/Equiformer and PT datasets. Do not launch archived old timed scripts unchanged.')
    final_stat = state.stat()
    if (state_stat.st_size, state_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise RuntimeError('CHECKPOINT_CHANGED_DURING_ARCHIVE')
    # Written last: its presence means all selected source files were byte-verified.
    (destination/'ARCHIVE_COMPLETE.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return destination, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    import torch
    outputs = Path('/home/dataset-local/data_local/wuzheyu/outputs')
    destination, receipt = archive(args.run, outputs,
        lambda p: torch.load(p, map_location='cpu', weights_only=False))
    print('[ARCHIVE_COMPLETE]', destination)
    print('[STEP]', receipt['global_step'])
    print('[EPOCH]', receipt['epoch'])
    print('[QUARANTINE_COUNT]', receipt['quarantine_n'])
    print('[SOURCE_UNCHANGED] Original training files were not deleted.')


if __name__ == '__main__':
    main()
