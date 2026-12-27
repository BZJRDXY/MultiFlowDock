"""Resume the PT stage of a frozen APHCP shard into a separate technical-only shard."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from multiflowdock.data_v2.aphcp_archive import (
    DATASET, INDEX_SHA, KEY, RELEASE, SCOPE, canonical_json_bytes, check_file,
    key_for, observation, open_index, raw_id, read_keys, sha256_file,
)
from multiflowdock.data_v2.contracts import BuildProfile, PT_V2_CONTRACT
from multiflowdock.data_v2.production_workspace import load_production_workspace_manifest
from multiflowdock.data_v2.pt_builder import _exclusive_pt_root, build_pt_v2_root
from scripts.build_aphcp_pt import ESM_SHA
from scripts.project_aphcp_split import jsonl_rows, read_json, shard_file, verify_sample, versioned_cache

PROFILE = BuildProfile.GENERATOR_TRAINING
PROTOCOL = dict(backend='esm2', layer=-1, model_dtype='fp32', output_dtype='fp16',
                chunk_len=1022, overlap=128)
SAMPLE_KEYS = ('raw_sample_id', 'sample_directory', 'sample_uid', 'build_uid')


def freeze(path, data):
    """Commit once under the coordinator lock; a restart cannot change a previous decision."""
    if path.is_symlink():
        raise ValueError('SYMLINK_NOT_ALLOWED:' + str(path))
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('RESUME_INPUT_CHANGED:' + str(path))
        return
    pending = path.with_name('.' + path.name + '.' + uuid4().hex)
    with pending.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def lines(rows):
    return b''.join(canonical_json_bytes(r) + b'\n' for r in rows)


def read_parent(parent):
    meta = read_json(parent / 'preparation.json')
    for file, field in [('worklist.tsv', 'worklist'), ('dispositions.jsonl', 'ledger'),
                        ('policy.jsonl', 'policy'), ('review.jsonl', 'review'), ('sampling.json', 'sampling')]:
        if field in ('worklist', 'ledger') or field + '_sha256' in meta:
            check_file(parent / file, meta[field + '_sha256'])
    rows = jsonl_rows(parent / 'dispositions.jsonl')
    keys = list(read_keys(parent / 'worklist.tsv'))
    if (meta['release'] != RELEASE or meta['index_sha256'] != INDEX_SHA or len(keys) != meta['n_requested']
            or Counter(r['status'] for r in rows) != meta['counts']):
        raise ValueError('PARENT_RELEASE_OR_COUNT_MISMATCH')
    prepared = set()
    with closing(open_index(parent.parent.parent / 'index')) as db:
        for key, r in zip(keys, rows, strict=True):
            raw = raw_id(key)
            if (key_for(r['observation']) != key or r['observation'] != observation(db, key)
                    or r['observation']['raw_sample_id'] != raw or r['observation']['scope'] != SCOPE
                    or r['status'] not in ('HELD', 'PREPARED') or not r['reason']
                    or (r['status'] == 'PREPARED') != (r['reason'] == 'OK')):
                raise ValueError('PARENT_DISPOSITION_MISMATCH:' + raw)
            if r['status'] == 'PREPARED':
                path = shard_file(parent, f'prepared/{raw}/aphcp.json')
                check_file(path, r['receipt_sha256'])
                check_file(shard_file(parent, f'native/{raw}/pair.json'), r['pair_sha256'])
                receipt = read_json(path)
                if any(receipt[k] != r[k] for k in ('observation', 'pair_sha256', 'mapped_residues', 'ligand_atoms')):
                    raise ValueError('PREPARATION_RECEIPT_MISMATCH:' + raw)
                prepared.add(raw)
    ws = parent / 'workspace'
    workspace = load_production_workspace_manifest(ws)
    chosen = jsonl_rows(shard_file(ws, workspace['selection_manifest']))
    excluded = jsonl_rows(shard_file(ws, workspace['exclusions_manifest']))
    selected = {x['raw_sample_id']: x['sample_uid'] for x in chosen}
    holds = {x['raw_sample_id']: x['reason'] for x in excluded}
    if (workspace['dataset'] != DATASET or workspace['release'] != RELEASE
            or len(chosen) != workspace['n_selected'] or len(excluded) != workspace['n_excluded']
            or len(chosen) + len(excluded) != len(prepared) or set(selected) | set(holds) != prepared
            or not all(holds.values()) or len(set(selected.values())) != len(chosen)):
        raise ValueError('WORKSPACE_COVERAGE_MISMATCH')
    aid = ws / 'aidocking_v2'
    source = read_json(shard_file(aid, 'root_manifest.json'))
    if (len(source['samples']) != len(selected) or any(
            r['sample_directory'] != r['raw_sample_id'] for r in source['samples'])
            or {r['raw_sample_id']: r['sample_uid'] for r in source['samples']} != selected):
        raise ValueError('AID_COVERAGE_MISMATCH')
    order = source['samples']
    if (parent / 'ordered.jsonl').exists():
        order = jsonl_rows(shard_file(parent, 'ordered.jsonl'))
        if (len(order) != len(selected)
                or {r['raw_sample_id']: r['sample_uid'] for r in order} != selected):
            raise ValueError('ORDER_COVERAGE_MISMATCH')
    if (parent / 'build_run.json').exists():
        run = read_json(shard_file(parent, 'build_run.json'))
        for name, field in [('ordered.jsonl', 'ordered_sha256'),
                            ('workspace/aidocking_v2/root_manifest.json', 'selection_source_sha256')]:
            if field in run:
                check_file(shard_file(parent, name), run[field])
    return rows, holds, {r['raw_sample_id']: r['sample_uid'] for r in order}, source['root_build_uid']


def partition(report, aid, selected, source_uid, fixed_sha):
    good, bad = {}, {}
    for sample in report['samples']:
        raw = sample['raw_sample_id']
        if (raw in good or raw not in selected or raw != sample['sample_directory']
                or selected[raw] != sample['sample_uid']):
            raise ValueError('UNEXPECTED_SUCCESS:' + raw)
        good[raw] = sample
    for failure in report['failures']:
        raw = Path(failure['sample_dir']).name
        if (raw not in selected or failure['sample_dir'] != str(aid / 'samples' / raw)
                or raw in good or raw in bad or not failure['reason']):
            raise ValueError('UNEXPECTED_FAILURE:' + raw)
        bad[raw] = failure['reason']
    if (report['contract_version'] != PT_V2_CONTRACT or report['profile'] != PROFILE.value
            or report['aidocking_root'] != str(aid) or report['aidocking_root_build_uid'] != source_uid
            or report['esm_model_sha256'] != ESM_SHA or report['esm_protocol'] != PROTOCOL
            or report['fixed_sample_manifest_sha256'] != fixed_sha or report['selection_limit']
            or report['n_selected'] != len(selected) or report['n_failed'] != len(bad)
            or report['n_published'] != len(good) or len(good) + len(bad) != len(selected)
            or list(good) != [k for k in selected if k not in bad]
            or report['sample_manifest_sha256'] != hashlib.sha256(canonical_json_bytes(report['samples'])).hexdigest()):
        raise ValueError('REPORT_BINDING_OR_COVERAGE_MISMATCH')
    return good, bad


def interrupted(pt, selected):
    # A sample directory is committed by rename. Staging files are never checkpoints.
    good = {}
    for raw, uid in selected.items():
        manifest = pt / 'samples' / raw / 'artifact_manifest.json'
        if not manifest.exists():
            continue
        row = read_json(shard_file(pt, f'samples/{raw}/artifact_manifest.json'))
        if row['raw_sample_id'] != raw or row['sample_directory'] != raw or row['sample_uid'] != uid:
            raise ValueError('INTERRUPTED_SAMPLE_MISMATCH:' + raw)
        good[raw] = {k: row[k] for k in SAMPLE_KEYS} | dict(sample_manifest_sha256=sha256_file(manifest))
    return good


def stage_sample(source, pt, sample):
    raw = sample['raw_sample_id']
    if any(p.is_symlink() for p in (pt, pt / 'samples', pt / '.copies', pt / 'samples' / raw)):
        raise ValueError('SYMLINK_NOT_ALLOWED:' + str(pt))
    verify_sample(source, sample, True)
    final = pt / 'samples' / raw
    if not final.exists():
        # Copy just the pinned inventory, never an arbitrary subtree or writable hardlinks.
        staging = pt / '.copies' / uuid4().hex
        folder = source / 'samples' / raw
        entries = read_json(folder / 'artifact_manifest.json')['artifacts']
        for name in ['artifact_manifest.json', *(x['relative_path'] for x in entries)]:
            dest = staging / 'samples' / raw / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(shard_file(folder, name), dest)
        verify_sample(staging, sample, True)
        os.rename(staging / 'samples' / raw, final)
        (staging / 'samples').rmdir()
        staging.rmdir()
    else:
        verify_sample(pt, sample, True)


def fixed(path, selected):
    freeze(path, lines(dict(raw_sample_id=k, sample_uid=v) for k, v in selected.items()))
    return sha256_file(path)


def run_builder(aid, pt, esm, selection, workers, *, reuse):
    try:
        build_pt_v2_root(aidocking_root=aid, output_root=pt, profile=PROFILE, esm_model_path=esm,
                         esm_device='cpu', esm_model_dtype='fp32', esm_output_dtype='fp16',
                         recover_incomplete=True, reuse_only=reuse, fixed_sample_manifest=selection,
                         pt_worker_devices=('cpu',), pt_workers_per_device=workers, progress_every=200)
    except RuntimeError as exc:
        # Only an accounted sample failure in the retry stage may yield a smaller root.
        if reuse or not str(exc).startswith('PT_V2_BUILD_FAILED n_failed='):
            raise


def ledger(rows, excluded, good, failed, attempted, original):
    result = []
    for row in rows:
        obs = row['observation']
        raw = obs['raw_sample_id']
        if sum((row['status'] == 'HELD', raw in excluded, raw in good, raw in failed)) != 1:
            raise ValueError('NONEXCLUSIVE_DISPOSITION:' + raw)
        status, reason = 'HELD', row['reason']
        if raw in excluded:
            status, reason = 'EXCLUDED', excluded[raw]
        elif raw in failed:
            status, reason = 'PT_FAILED', failed[raw]
        elif raw in good:
            status = 'PT_READ_VERIFIED'
        result.append({k: obs[k] for k in KEY} | dict(
            raw_sample_id=raw, status=status, reason=reason, sample=good.get(raw),
            attempted_in_child=raw in attempted, parent_failure=original.get(raw),
            technical_pt_ready=raw in good, source_use_scope=obs['scope'], source_role=obs['role'],
            label_usable=None, training_authorized=False))
    return result


def parent_pins(parent):
    files = ['preparation.json', 'worklist.tsv', 'dispositions.jsonl',
             'workspace/production_workspace_manifest.json', 'workspace/aidocking_v2/root_manifest.json']
    files.extend(name for name in ['pt_v2/build_report.json', 'ordered.jsonl', 'build_run.json',
                                  'failure.json', 'policy.jsonl', 'review.jsonl'] if (parent / name).exists())
    return {name: sha256_file(shard_file(parent, name)) for name in files}


def resume_input(parent, out, retry):
    pins = parent_pins(parent)
    plan = dict(contract='aphcp-pt-resume-v1', parent=str(parent), retry_failed=retry,
                parent_sha256=pins, esm_sha256=ESM_SHA, training_authorized=False)
    freeze(out / 'plan.json', lines([plan]))
    return pins


def audit_root(out, expected, workers):
    from scripts.build_coflowdock_data_v2 import _verify_pt_root
    pt = out / 'pt_v2'
    root = read_json(pt / 'root_manifest.json')
    build = read_json(pt / 'build_report.json')
    if (not build.pop('execution')['supervisor'].get('reuse_only') or build != root
            or root['n_selected'] != len(expected) or root['n_published'] != len(expected)
            or root['n_failed'] or root['failures'] or root['samples'] != expected
            or root['fixed_sample_manifest_sha256'] != sha256_file(out / 'success_selection.jsonl')):
        raise ValueError('REUSED_ROOT_MISMATCH')
    audit = out / ('audit_' + uuid4().hex)
    verified = _verify_pt_root(pt, PROFILE, workers=workers, scientific_output=str(audit))
    if (verified['n_training_samples_verified'] != len(expected)
            or verified['n_input_only_samples_verified'] != len(expected)
            or verified['input_only_target_open_count'] != 0):
        raise ValueError('READBACK_COUNT_MISMATCH')
    return root['root_build_uid'], verified, audit


def verify_closed(out, result, parent, expected_rows, ordered_good, n_reused, n_retried, workers):
    # The ledger follows request order. The PT manifest follows frozen build order.
    samples = list(ordered_good.values())
    n = len(samples)
    required = {'plan.json', 'parent_failures.jsonl', 'committed.jsonl', 'retry_selection.jsonl',
                'success_selection.jsonl', 'ledger.jsonl', 'failed.jsonl', 'held.jsonl'}
    if n_retried:
        required.add('retry_pt_v2/build_report.json')
    if (result['status'] != 'TECHNICAL_LEDGER_CLOSED' or result['training_authorized'] is not False
            or result['label_usable'] is not None or result['source_use_scope'] != SCOPE
            or result['training_population_changed'] is not False or result['parent'] != str(parent)
            or result['n_requested'] != len(expected_rows) or result['n_pt'] != n
            or result['n_reused'] != n_reused or result['n_attempted'] != n_retried
            or result['n_recovered'] != n - n_reused
            or result['counts'] != Counter(x['status'] for x in expected_rows)):
        raise ValueError('CLOSEOUT_COUNT_OR_SCOPE_MISMATCH')
    if n:
        required.update(('pt_v2/build_report.json', 'pt_v2/root_manifest.json'))
        audits = [Path(k).parent for k in result['hashes'] if k.endswith('/evidence_hashes.json')]
        if len(audits) != 1 or len(audits[0].parts) != 1 or not audits[0].name.startswith('audit_'):
            raise ValueError('CLOSEOUT_AUDIT_MISSING')
        required.update(f'{audits[0].name}/{name}' for name in (
            'evidence_hashes.json', 'summary.json', 'sample_audit.tsv', 'sample_audit.jsonl', 'run_config.json'))
    elif any(result[x] is not None for x in ('technical_pt_root', 'root_build_uid', 'verification')):
        raise ValueError('EMPTY_CLOSEOUT_HAS_ROOT')
    if set(result['hashes']) != required:
        raise ValueError('CLOSEOUT_INVENTORY_MISMATCH')
    for name, digest in result['hashes'].items():
        check_file(shard_file(out, name), digest)
    if (jsonl_rows(out / 'success_selection.jsonl') != [
            dict(raw_sample_id=k, sample_uid=v['sample_uid']) for k, v in ordered_good.items()]
            or jsonl_rows(out / 'ledger.jsonl') != expected_rows
            or jsonl_rows(out / 'failed.jsonl') != [x for x in expected_rows if x['status'] == 'PT_FAILED']
            or jsonl_rows(out / 'held.jsonl') != [x for x in expected_rows if x['status'] in ('HELD', 'EXCLUDED')]):
        raise ValueError('CLOSEOUT_LEDGER_MISMATCH')
    if n:
        pt = out / 'pt_v2'
        root = read_json(pt / 'root_manifest.json')
        audit = out / audits[0]
        summary = read_json(audit / 'summary.json')
        proof = read_json(audit / 'evidence_hashes.json')
        if (root['samples'] != samples or root['root_build_uid'] != result['root_build_uid']
                or result['technical_pt_root'] != str(pt) or summary['status'] != 'PASS'
                or summary['sample_n'] != n or summary['strict_verification'] != result['verification']
                or proof['input']['pt_root_manifest_sha256'] != result['hashes']['pt_v2/root_manifest.json']
                or result['verification']['n_training_samples_verified'] != n
                or result['verification']['n_input_only_samples_verified'] != n
                or result['verification']['input_only_target_open_count'] != 0):
            raise ValueError('CLOSEOUT_VERIFICATION_MISMATCH')
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda sample: verify_sample(pt, sample, True), samples))


@_exclusive_pt_root
def recover(*, parent, output_root, esm, workers, retry_failed):
    out = output_root
    closed = (out / 'closeout.json').exists()
    if closed:
        # Do not recreate missing evidence even if it could be reconstructed.
        result = read_json(shard_file(out, 'closeout.json'))
        for name in ('plan.json', 'committed.jsonl', 'parent_failures.jsonl', 'retry_selection.jsonl'):
            shard_file(out, name)
    if not (out / 'plan.json').exists() and any(
            p.name != '.pt_build.lock' and not p.name.startswith('.plan.json.') for p in out.iterdir()):
        raise FileExistsError('EXPECTED_NEW_OR_MATCHING_RECOVERY_OUTPUT')
    pins = resume_input(parent, out, retry_failed)
    if not closed:
        (out / 'scratch').mkdir(exist_ok=True)
        os.environ['TMPDIR'] = str(out / 'scratch')
    check_file(esm, ESM_SHA)
    rows, excluded, selected, uid = read_parent(parent)
    aid = parent / 'workspace/aidocking_v2'
    source = parent / 'pt_v2'
    report = source / 'build_report.json'
    if report.exists():
        good, original = partition(read_json(report), aid, selected, uid, pins.get('ordered.jsonl', ''))
    else:
        good, original = interrupted(source, selected), {}
    targets = {k: v for k, v in selected.items() if k not in good and (k not in original or retry_failed)}
    n_reused = len(good)
    freeze(out / 'committed.jsonl', lines(good.values()))
    freeze(out / 'parent_failures.jsonl', lines(dict(raw_sample_id=k, reason=v) for k, v in original.items()))
    retry_sha = fixed(out / 'retry_selection.jsonl', targets)
    if closed:
        print('PT recovery: checking sealed result, no build', flush=True)
    else:
        print('PT recovery:', len(rows), 'requested,', n_reused, 'existing,', len(targets), 'to build', flush=True)
    retry_pt = out / 'retry_pt_v2'
    failed = dict(original)
    retried = {}
    if targets:
        retry_report = retry_pt / 'build_report.json'
        if not closed and (not retry_report.exists() or (not (retry_pt / 'root_manifest.json').exists()
                                                         and not read_json(retry_report)['n_failed'])):
            run_builder(aid, retry_pt, esm, out / 'retry_selection.jsonl', workers, reuse=False)
        retried, failed = partition(read_json(retry_report), aid, targets, uid, retry_sha)
        failed.update({k: v for k, v in original.items() if k not in targets})
        good.update(retried)
    good = {k: good[k] for k in selected if k in good}
    if set(good) & set(failed) or set(good) | set(failed) != set(selected):
        raise ValueError('RETRY_COVERAGE_MISMATCH')
    result_rows = ledger(rows, excluded, good, failed, targets, original)
    if closed:
        verify_closed(out, result, parent, result_rows, good, n_reused, len(targets), workers)
        return result
    selection = out / 'success_selection.jsonl'
    fixed(selection, {k: selected[k] for k in good})
    files = ['plan.json', 'parent_failures.jsonl', 'committed.jsonl', 'retry_selection.jsonl',
             'success_selection.jsonl', 'ledger.jsonl', 'failed.jsonl', 'held.jsonl']
    if targets:
        files.append('retry_pt_v2/build_report.json')
    pt = out / 'pt_v2'
    verification, root_uid = None, None
    if good:
        (pt / 'samples').mkdir(parents=True, exist_ok=True)
        print('PT recovery: verifying and staging', len(good), 'samples', flush=True)
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda k: stage_sample(retry_pt if k in retried else source, pt, good[k]), good))
        if {f.name for f in (pt / 'samples').iterdir()} != set(good):
            raise ValueError('UNEXPECTED_STAGED_SAMPLE')
        if not (pt / 'root_manifest.json').exists():
            run_builder(aid, pt, esm, selection, workers, reuse=True)
        root_uid, verification, audit = audit_root(out, list(good.values()), workers)
        files.extend(['pt_v2/root_manifest.json', 'pt_v2/build_report.json', audit.name + '/evidence_hashes.json'])
        files.extend(audit.name + '/' + name for name in read_json(audit / 'evidence_hashes.json')['outputs'])
    freeze(out / 'ledger.jsonl', lines(result_rows))
    freeze(out / 'failed.jsonl', lines(r for r in result_rows if r['status'] == 'PT_FAILED'))
    freeze(out / 'held.jsonl', lines(r for r in result_rows if r['status'] in ('HELD', 'EXCLUDED')))
    if parent_pins(parent) != pins:
        raise ValueError('PARENT_CHANGED_DURING_RECOVERY')
    result = dict(status='TECHNICAL_LEDGER_CLOSED', n_requested=len(rows), n_reused=n_reused,
                  n_attempted=len(targets), n_recovered=len(retried), n_pt=len(good),
                  counts=dict(Counter(r['status'] for r in result_rows)), parent=str(parent),
                  root_build_uid=root_uid, technical_pt_root=str(pt) if good else None,
                  verification=verification, training_authorized=False, label_usable=None,
                  source_use_scope=SCOPE, training_population_changed=False, gpu=False,
                  hashes={name: sha256_file(shard_file(out, name)) for name in files},
                  code_sha256={p: sha256_file(REPO / p) for p in (
                      'scripts/recover_aphcp_pt.py', 'multiflowdock/data_v2/pt_builder.py',
                      'scripts/project_aphcp_split.py', 'scripts/build_coflowdock_data_v2.py')})
    freeze(out / 'closeout.json', lines([result]))
    return result


def guard_parent(parent, acknowledge_interrupted):
    # Called only after taking the parent locks. A stale marker is not removed.
    if (parent / 'verified.json').exists() or (parent / 'pt_v2/root_manifest.json').exists():
        raise RuntimeError('PARENT_ALREADY_PUBLISHED')
    if (parent / 'running').exists() and not acknowledge_interrupted:
        raise RuntimeError('PARENT_RUNNING_MARKER_VERIFY_OWNER_BEFORE_ACKNOWLEDGING')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--shard', required=True)
    parser.add_argument('--output-shard', required=True)
    parser.add_argument('--esm-model', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--retry-failed', action='store_true', help='Retry reported failures once, too')
    parser.add_argument('--acknowledge-interrupted', action='store_true',
                        help='Only after confirming original owner and workers exited; never bypasses an OS lock')
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__ or os.name != 'posix':
        parser.error('Run with python -BI on the cache host')
    if not 1 <= args.workers <= 24:
        parser.error('Expected 1 to 24 CPU workers')
    import fcntl
    base = versioned_cache(args.cache) / 'shards'
    parent, out = base / args.shard, base / args.output_shard
    for name, path in [(args.shard, parent), (args.output_shard, out)]:
        if path.parent != base or path.name != name or path.resolve() != path or name in ('.', '..'):
            parser.error('Invalid shard name')
    if out == parent or (parent / 'verified.json').exists() or (parent / 'pt_v2/root_manifest.json').exists():
        parser.error('Expected an unpublished parent and a different child')
    with ExitStack() as stack:
        for name in ('.pilot.lock', 'pt_v2/.pt_build.lock'):
            if name == '.pilot.lock' and not (parent / name).exists():
                continue
            lock = stack.enter_context(shard_file(parent, name).open('rb'))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        guard_parent(parent, args.acknowledge_interrupted)
        result = recover(parent=parent, output_root=out, workers=args.workers,
                         esm=args.esm_model.resolve(strict=True), retry_failed=args.retry_failed)
    print(json.dumps({k: v for k, v in result.items() if k not in ('hashes', 'code_sha256')}), flush=True)


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    main()
