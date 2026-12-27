"""CPU-only, split-independent APHCP shards. Run with python -BI in a fresh process."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from multiflowdock.data_v2.aphcp_archive import (
    DATASET, INDEX_SHA, KEY, RELEASE, canonical_json_bytes, check_file, key_for,
    observation, open_index, open_triplets, read_keys, sha256_file,
)

ESM_SHA = 'ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c'
ADAPTER = 'multiflowdock.data_v2.aphcp_pairs'
SOURCE_FILES = (
    'scripts/build_aphcp_pt.py', 'multiflowdock/data_v2/aphcp_archive.py',
    'multiflowdock/data_v2/aphcp_pairs.py', 'multiflowdock/data_v2/experimental_pairs.py',
    'multiflowdock/data_v2/apobind_authority.py', 'multiflowdock/data_v2/aidocking.py',
    'multiflowdock/data_v2/pt_builder.py', 'scripts/build_coflowdock_data_v2.py',
)


def write_json(path, data):
    with path.open('xb') as f:
        f.write(canonical_json_bytes(data) + b'\n')


def hash_sample(cache, size, excludes, destination):
    if size < 1:
        raise ValueError('EXPECTED_POSITIVE_SAMPLE_SIZE')
    excluded = {key for path in excludes for key in read_keys(path)}
    with closing(open_index(cache / 'index')) as db:
        for key in excluded:
            observation(db, key)
        rows = db.execute('select version,sid,pid,qualified_no from observation order by raw_sample_id limit ?',
                          (size + len(excluded),))
        keys = [tuple(r) for r in rows if tuple(r) not in excluded][:size]
    if len(keys) != size:
        raise ValueError('SAMPLE_SIZE_EXCEEDS_AVAILABLE')
    with destination.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(KEY)
        writer.writerows(keys)


def prepare(cache, runs, worklist, out):
    from multiflowdock.data_v2.aphcp_pairs import dictionary, prepare_observation
    blocks = dictionary(cache / 'ccd')
    with closing(open_index(cache / 'index')) as db:
        rows = [observation(db, key) for key in read_keys(worklist)]
    (out / 'prepared').mkdir()
    counts = Counter()
    with open_triplets(runs) as lib, (out / 'dispositions.jsonl').open('xb') as ledger:
        for row in rows:
            result = dict(observation=row, status='HELD')
            if not row['measured']:
                result['reason'] = 'REGISTER_LIMITED'
            else:
                native = lib.get(*key_for(row))
                try:
                    info = prepare_observation(row, native, out, cache / 'ccd', blocks)
                except ValueError as error:
                    from multiflowdock.data_v2.aphcp_pairs import is_observation_hold
                    if not is_observation_hold(error):
                        raise
                    result['reason'] = str(error)
                else:
                    result.update(status='PREPARED', reason='OK', pair_sha256=info['pair_sha256'],
                                  mapped_residues=info['mapped_residues'], ligand_atoms=info['ligand_atoms'],
                                  receipt_sha256=sha256_file(out / 'prepared' / row['raw_sample_id'] / 'aphcp.json'))
            counts[result['status']] += 1
            ledger.write(canonical_json_bytes(result) + b'\n')
            ledger.flush()
            print(row['batch'], row['trial'], row['holo_pdb'], row['apo_pdb'], result['reason'], flush=True)
    summary = dict(counts=dict(counts), index_sha256=INDEX_SHA, release=RELEASE,
                   ledger_sha256=sha256_file(out / 'dispositions.jsonl'),
                   worklist_sha256=sha256_file(worklist), n_requested=len(rows))
    write_json(out / 'preparation.json', summary)
    return summary


def publish(out, esm, workers=1):
    from multiflowdock.data_v2.production_workspace import prepare_production_workspace, load_production_workspace_manifest
    from multiflowdock.data_v2.aidocking import build_aidocking_v2_root, verify_aidocking_v2_root
    from multiflowdock.data_v2.pt_builder import build_pt_v2_root
    from multiflowdock.data_v2.contracts import BuildProfile
    from scripts.build_coflowdock_data_v2 import _verify_pt_root

    check_file(esm, ESM_SHA)
    meta = json.loads((out / 'preparation.json').read_bytes())
    check_file(out / 'dispositions.jsonl', meta['ledger_sha256'])
    check_file(out / 'worklist.tsv', meta['worklist_sha256'])
    records = [json.loads(line) for line in (out / 'dispositions.jsonl').read_bytes().splitlines()]
    if ([key_for(rec['observation']) for rec in records] != list(read_keys(out / 'worklist.tsv'))
            or meta['index_sha256'] != INDEX_SHA or meta['release'] != RELEASE):
        raise ValueError('PREPARATION_IDENTITY_MISMATCH')
    expected = {r['observation']['raw_sample_id']: r for r in records if r['status'] == 'PREPARED'}
    if not expected or set(expected) != {p.name for p in (out / 'prepared').iterdir()}:
        raise ValueError('EMPTY_OR_CHANGED_PREPARED_INVENTORY')
    for sample, rec in expected.items():
        check_file(out / 'prepared' / sample / 'aphcp.json', rec['receipt_sha256'])
        check_file(out / 'native' / sample / 'pair.json', rec['pair_sha256'])
    frozen = out / 'workspace'
    params = dict(raw_root=out / 'prepared', dataset=DATASET, release=RELEASE,
                  dataset_adapter_modules=[ADAPTER], workers=1, progress_every=10)
    prepare_production_workspace(**params, dataset_root=frozen, expected_discovered=len(expected))
    workspace = load_production_workspace_manifest(frozen)
    selected = {r['raw_sample_id']: r['sample_uid'] for r in map(json.loads,
                (frozen / workspace['selection_manifest']).read_bytes().splitlines())}
    if not selected or len(selected) != workspace['n_selected'] or not selected.keys() <= expected.keys():
        raise ValueError('EMPTY_OR_CHANGED_WORKSPACE_SELECTION')
    aid = frozen / 'aidocking_v2'
    build_aidocking_v2_root(**params, output_root=aid, fixed_sample_manifest=frozen / workspace['selection_manifest'])
    verify_aidocking_v2_root(aid)
    profile = BuildProfile.GENERATOR_TRAINING
    pt = out / 'pt_v2'
    build_pt_v2_root(aidocking_root=aid, output_root=pt, profile=profile, esm_model_path=esm,
                     esm_device='cpu', esm_model_dtype='fp32', esm_output_dtype='fp16',
                     pt_worker_devices=('cpu',), pt_workers_per_device=workers, progress_every=5)
    audit = out / 'scientific_audit'
    verified = _verify_pt_root(pt, profile, workers=1, scientific_output=str(audit))
    root = json.loads((pt / 'root_manifest.json').read_bytes())
    if (root['esm_model_sha256'] != ESM_SHA or root['n_failed'] or len(selected) != len(root['samples'])
            or {r['raw_sample_id']: r['sample_uid'] for r in root['samples']} != selected
            or verified['n_input_only_samples_verified'] != len(selected) or verified['input_only_target_open_count']):
        raise RuntimeError('INCONSISTENT_PT_ROOT')
    with (out / 'crosswalk.jsonl').open('xb') as stream:
        for sample in root['samples']:
            row = expected[sample['raw_sample_id']]['observation']
            link = dict(**{k: row[k] for k in KEY}, **sample, root_build_uid=root['root_build_uid'])
            stream.write(canonical_json_bytes(link) + b'\n')
    evidence = ('preparation.json','crosswalk.jsonl','pt_v2/root_manifest.json',
                'scientific_audit/evidence_hashes.json','workspace/production_workspace_manifest.json')
    return dict(status='VERIFIED_PT_SHARD', pt_root=str(pt), n_pt=len(selected), verification=verified,
                workspace_excluded=workspace['n_excluded'], preparation=meta, pt_workers=workers,
                gpu=False, training=False,
                source_sha256={name: sha256_file(REPO / name) for name in SOURCE_FILES},
                training_population_changed=False, hashes={p: sha256_file(out / p) for p in evidence})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--worklist', type=Path)
    source.add_argument('--hash-sample', type=int)
    source.add_argument('--publish-prepared', action='store_true')
    parser.add_argument('--exclude-worklist', type=Path, action='append', default=[])
    parser.add_argument('--shard', required=True)
    parser.add_argument('--esm-model', type=Path)
    parser.add_argument('--pt-workers', type=int, default=1)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.pt_workers < 1 or (not args.prepare_only and not args.esm_model):
        parser.error('positive --pt-workers and --esm-model for publishing required')
    if args.prepare_only and args.publish_prepared or args.exclude_worklist and args.hash_sample is None:
        parser.error('incompatible preparation or sampling options')
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise RuntimeError('REQUIRE_PYTHON_-BI')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    cache = args.cache.resolve(strict=True)
    if cache.parent.name != 'cache' or cache.parent.parent.name != 'datasets':
        raise ValueError('EXPECTED_VERSIONED_DATASETS_CACHE')
    out = (cache / 'shards' / args.shard).resolve()
    if out.parent != cache / 'shards' or out.name != args.shard:
        raise ValueError('INVALID_SHARD')
    start = time.monotonic()
    if args.publish_prepared:
        if not (out / 'preparation.json').is_file() or any((out / k).exists() for k in (
                'workspace', 'pt_v2', 'verified.json', 'failure.json', 'scientific_audit')):
            raise RuntimeError('EXPECTED_UNPUBLISHED_PREPARATION')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'scratch').mkdir()
    os.environ['TMPDIR'] = str(out / 'scratch')
    (out / 'running').mkdir()
    try:
        worklist = out / 'worklist.tsv'
        if not args.publish_prepared:
            if args.hash_sample is not None:
                hash_sample(cache, args.hash_sample, args.exclude_worklist, worklist)
            else:
                worklist.write_bytes(args.worklist.read_bytes())
            summary = prepare(cache, cache.parent.parent / 'APHCP/runs', worklist, out)
        if not args.prepare_only:
            summary = publish(out, args.esm_model, args.pt_workers)
            summary['elapsed_s'] = time.monotonic() - start
            write_json(out / 'verified.json', summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        write_json(out / 'failure.json', dict(error=type(exc).__name__, detail=str(exc)))
        if (out / 'pt_v2/.pt_build.lock').is_file() and not (out / 'pt_v2/root_manifest.json').exists():
            print('PT stage incomplete. Preserve this shard and resume into a new technical shard '
                  'with scripts/recover_aphcp_pt.py (see --help).', file=sys.stderr, flush=True)
        raise
    finally:
        (out / 'running').rmdir()


if __name__ == '__main__':
    main()
