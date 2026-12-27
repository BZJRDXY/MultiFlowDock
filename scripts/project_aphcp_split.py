"""Bind simulation-only APHCP split lists to verified PT shards without rebuilding PT."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from multiflowdock.data_v2.aphcp_archive import (  # noqa: E402
    DATASET, INDEX_SHA, KEY, RELEASE, canonical_json_bytes, check_file, key_for,
    open_index, raw_id, read_keys, sha256_file,
)
from multiflowdock.data_v2.contracts import (  # noqa: E402
    ALL_PT_ARTIFACT_TYPES, INPUT_ARTIFACT_TYPES, PT_V2_CONTRACT, BuildProfile,
)

ROLES = ('train', 'validation', 'test', 'excluded', 'unresolved')
OBSERVATIONS = 349142
SPLIT_VERSION = 'ce53961bdca0b4e7fc682aea837478890450216633d5f76046b7f93da39fea37'
SPLIT_COLUMNS = (*KEY, 'group', 'reason')
OUTPUT_COLUMNS = (*KEY, 'split_role', 'split_group', 'split_reason', 'pt_status', 'pt_reason',
                  'raw_sample_id', 'measured', 'restriction', 'role', 'chem', 'state',
                  'layer', 'history_exposed', 'sample_uid', 'build_uid', 'sample_manifest_sha256',
                  'root_build_uid', 'pt_root_manifest_sha256', 'pt_root')
RECEIPT_FILES = {f'{name}.tsv' for name in ROLES} | {'additional_conflicts.tsv'}
PROJECTION_FILES = {f'{name}_pt.tsv' for name in ROLES}
SHARD_FILES = {'preparation.json', 'crosswalk.jsonl', 'pt_v2/root_manifest.json',
               'scientific_audit/evidence_hashes.json', 'workspace/production_workspace_manifest.json'}


def bind_uid_role(uid_roles, sample_uid, role):
    previous = uid_roles.setdefault(sample_uid, role)
    if previous != role:
        raise ValueError('IDENTICAL_PT_SAMPLE_CROSSES_SPLIT_ROLES')


def read_json(path: Path):
    if path.is_symlink():
        raise ValueError('SYMLINK_NOT_ALLOWED:' + str(path))
    return json.loads(path.read_bytes())


def verify_split(directory: Path):
    receipt = read_json(directory / 'receipt.json')
    if (receipt.get('version') != SPLIT_VERSION or receipt.get('simulation_only') is not True
            or receipt.get('training_authorized', False) is not False):
        raise ValueError('EXPECTED_PINNED_SIMULATION_ONLY_SPLIT')
    if (set(receipt.get('files', {})) != RECEIPT_FILES or set(receipt.get('after', {})) != set(ROLES)
            or receipt.get('test_sha') != receipt['files']['test.tsv']):
        raise ValueError('SPLIT_RECEIPT_FILE_INVENTORY_MISMATCH')
    signed = {k: v for k, v in receipt.items() if k not in {'files', 'id'}}
    # Stage 3 derives this ID before adding file hashes and uses default JSON separators.
    expected_id = hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()
    if receipt.get('id') != expected_id or directory.name != receipt['id']:
        raise ValueError('SPLIT_RECEIPT_ID_MISMATCH')
    for name, digest in receipt['files'].items():
        check_file(directory / name, digest)
    rows = {}
    active_group_roles = {}
    for role in ROLES:
        path = directory / f'{role}.tsv'
        before = len(rows)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t', strict=True)
            if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
                raise ValueError('SPLIT_LIST_SCHEMA_MISMATCH:' + role)
            for row in reader:
                key = key_for(row)
                if key in rows:
                    raise ValueError('DUPLICATE_KEY_ACROSS_SPLIT_LISTS')
                if None in row or not row['group'] or not row['reason']:
                    raise ValueError('EMPTY_SPLIT_GROUP_OR_REASON')
                if role in ROLES[:3] and active_group_roles.setdefault(row['group'], role) != role:
                    raise ValueError('SPLIT_GROUP_CROSSES_ACTIVE_ROLES')
                rows[key] = (role, row['group'], row['reason'])
        if receipt['after'][role] != len(rows) - before:
            raise ValueError('SPLIT_RECEIPT_COUNT_MISMATCH:' + role)
    if len(rows) != OBSERVATIONS:
        raise ValueError('SPLIT_DOES_NOT_COVER_PINNED_APHCP_UNIVERSE')
    return receipt, rows


def shard_file(root: Path, relative: str):
    path = root / relative
    if (not relative or Path(relative).anchor or '..' in Path(relative).parts
            or path.resolve(strict=True) != path or not path.is_file()):
        raise ValueError('INVALID_PT_SHARD_FILE:' + str(relative))
    return path


def verify_sample(pt, sample, check_payloads):
    folder = pt / 'samples' / sample['sample_directory']
    path = shard_file(folder, 'artifact_manifest.json')
    check_file(path, sample['sample_manifest_sha256'])
    manifest = read_json(path)
    if (manifest.get('contract_version') != PT_V2_CONTRACT
            or manifest.get('profile') != BuildProfile.GENERATOR_TRAINING.value
            or any(not sample[k] or manifest.get(k) != sample[k] for k in (
                'raw_sample_id', 'sample_directory', 'sample_uid', 'build_uid'))):
        raise ValueError('PT_ARTIFACT_IDENTITY_MISMATCH')
    artifacts = manifest['artifacts']
    if (len(artifacts) != len(ALL_PT_ARTIFACT_TYPES)
            or {a['artifact_type'] for a in artifacts} != ALL_PT_ARTIFACT_TYPES
            or len({a['relative_path'] for a in artifacts}) != len(artifacts)):
        raise ValueError('PT_ARTIFACT_INVENTORY_MISMATCH')
    for artifact in artifacts:
        side = 'INPUT' if artifact['artifact_type'] in INPUT_ARTIFACT_TYPES else 'TARGET'
        if artifact['visibility'] != side or not artifact['relative_path'].startswith(side.lower() + '/'):
            raise ValueError('PT_ARTIFACT_VISIBILITY_MISMATCH')
        payload = shard_file(folder, artifact['relative_path'])
        if check_payloads:
            check_file(payload, artifact['content_sha256'])


def verify_execution(shard, verified, root):
    # Historical CPU receipts predate execution digests. GPU runs require
    # both the matching build report and a bound offline read audit.
    report_path = shard / 'pt_v2/build_report.json'
    digest = verified.get('build_report_sha256')
    legacy = verified['gpu'] is False and digest is None
    if not report_path.is_file():
        raise ValueError('PT_BUILD_REPORT_MISSING')
    report = read_json(report_path)
    supervisor = report.pop('execution', {}).get('supervisor', {})
    devices = supervisor.get('base_worker_devices', [supervisor.get('esm_device')])
    if report != root or devices != (['cuda:0'] if verified['gpu'] else ['cpu']):
        raise ValueError('PT_EXECUTION_DEVICE_OR_ROOT_MISMATCH')
    if legacy:
        return
    check_file(report_path, digest)
    evidence = read_json(shard / 'scientific_audit/evidence_hashes.json')
    outputs = evidence.get('outputs', {})
    if (set(outputs) != {'run_config.json', 'sample_audit.jsonl', 'sample_audit.tsv', 'summary.json'}
            or evidence['input']['pt_root_manifest_sha256'] != verified['hashes']['pt_v2/root_manifest.json']
            or evidence['input']['pt_root_manifest'] != str(shard / 'pt_v2/root_manifest.json')):
        raise ValueError('PT_AUDIT_NOT_BOUND_TO_ROOT')
    for filename, pin in outputs.items():
        check_file(shard_file(shard / 'scientific_audit', filename), pin)
    summary = read_json(shard / 'scientific_audit/summary.json')
    if (summary.get('status') != 'PASS' or summary.get('sample_n') != verified['n_pt']
            or summary.get('strict_verification') != verified['verification']
            or supervisor.get('worker_n') != verified['pt_workers']):
        raise ValueError('PT_SHARD_AUDIT_OR_EXECUTION_MISMATCH')


def verify_retry(shard, verified, meta, dispositions):
    retry = verified.get('retry_held')
    if retry is None and 'review_sha256' not in meta and not (shard / 'review.jsonl').exists():
        return
    if (not retry or not meta.get('review_sha256') or retry.get('review_sha256') != meta['review_sha256']
            or not verified.get('build_run_sha256') or not verified.get('build_report_sha256')):
        raise ValueError('PT_RETRY_UNBOUND')
    check_file(shard_file(shard, 'build_run.json'), verified['build_run_sha256'])
    run = read_json(shard / 'build_run.json')
    if (run.get('workers') != verified['pt_workers'] or run.get('training') is not False
            or run.get('device') != ('cuda:0' if verified['gpu'] else 'cpu')):
        raise ValueError('PT_RETRY_BUILD_MISMATCH')
    check_file(shard_file(shard, 'review.jsonl'), meta['review_sha256'])
    reviews = jsonl_rows(shard / 'review.jsonl')
    if len(reviews) != len(dispositions) or any(
            r['raw_sample_id'] != d['observation']['raw_sample_id'] or r['status'] != d['status']
            or r['reason'] != d['reason'] or not r['previous_reason'] or not r['parent_verified_sha256']
            for r, d in zip(reviews, dispositions, strict=True)):
        raise ValueError('PT_RETRY_COVERAGE_MISMATCH')


def verify_shard(cache: Path, shard: Path, *, check_payloads=False):
    shard = Path(shard).absolute()
    if (shard.parent != cache / 'shards' or shard.resolve(strict=True) != shard
            or (shard / 'running').exists() or (shard / 'failure.json').exists()):
        raise ValueError('EXPECTED_FINISHED_PT_SHARD_IN_VERSIONED_CACHE')
    pt = shard / 'pt_v2'
    verified = read_json(shard / 'verified.json')
    if (verified.get('status') != 'VERIFIED_PT_SHARD' or type(verified.get('gpu')) is not bool
            or (verified['gpu'] and not verified.get('build_report_sha256'))
            or verified.get('training') is not False or verified.get('training_population_changed') is not False
            or verified.get('pt_root') != str(pt) or set(verified['hashes']) != SHARD_FILES):
        raise ValueError('PT_SHARD_NOT_VERIFIED_OFFLINE')
    for relative, digest in verified['hashes'].items():
        check_file(shard_file(shard, relative), digest)
    meta = read_json(shard / 'preparation.json')
    if (meta != verified['preparation'] or meta.get('index_sha256') != INDEX_SHA
            or meta.get('release') != RELEASE):
        raise ValueError('PT_SHARD_SOURCE_INDEX_MISMATCH')
    check_file(shard / 'dispositions.jsonl', meta['ledger_sha256'])
    check_file(shard / 'worklist.tsv', meta['worklist_sha256'])
    worklist = list(read_keys(shard / 'worklist.tsv'))
    dispositions = jsonl_rows(shard / 'dispositions.jsonl')
    if (meta['n_requested'] != len(worklist) or Counter(x['status'] for x in dispositions) != meta['counts']
            or [key_for(x['observation']) for x in dispositions] != worklist):
        raise ValueError('PT_DISPOSITION_WORKLIST_MISMATCH')
    verify_retry(shard, verified, meta, dispositions)
    prepared = set()
    for key, item in zip(worklist, dispositions, strict=True):
        raw = item['observation']['raw_sample_id']
        if (raw != raw_id(key) or item['status'] not in {'HELD', 'PREPARED'} or not item['reason']
                or (item['status'] == 'PREPARED') != (item['reason'] == 'OK')):
            raise ValueError('PT_INVALID_DISPOSITION')
        if item['status'] == 'PREPARED':
            prepared.add(raw)

    workspace = read_json(shard / 'workspace/production_workspace_manifest.json')
    lists = []
    for name in ('selection_manifest', 'exclusions_manifest'):
        path = shard_file(shard / 'workspace', workspace[name])
        check_file(path, workspace[name + '_sha256'])
        lists.append(jsonl_rows(path))
    selected, excluded = lists
    selected_uid = {row['raw_sample_id']: row['sample_uid'] for row in selected}
    excluded_reason = {row['raw_sample_id']: row['reason'] for row in excluded}
    if (workspace['dataset'] != DATASET or workspace['release'] != RELEASE
            or len(selected) != workspace['n_selected'] or len(excluded) != workspace['n_excluded']
            or len(excluded) != verified['workspace_excluded'] or not all(excluded_reason.values())
            or len(selected) + len(excluded) != len(prepared)
            or set(selected_uid) | set(excluded_reason) != prepared):
        raise ValueError('PT_WORKSPACE_COVERAGE_MISMATCH')

    root = read_json(pt / 'root_manifest.json')
    verify_execution(shard, verified, root)
    n = len(selected)
    audit = verified['verification']
    if (not n or root.get('contract_version') != PT_V2_CONTRACT or not root.get('root_build_uid')
            or root.get('profile') != BuildProfile.GENERATOR_TRAINING.value
            or root.get('n_failed') != 0 or root.get('failures') != []
            or not (root['n_published'] == root['n_selected'] == verified['n_pt'] == len(root['samples']) == n)
            or audit['n_input_only_samples_verified'] != n or audit['n_training_samples_verified'] != n
            or audit['input_only_target_open_count'] != 0
            or root['sample_manifest_sha256'] != hashlib.sha256(canonical_json_bytes(root['samples'])).hexdigest()):
        raise ValueError('PT_ROOT_NOT_COMPLETE')
    root_by_raw = {}
    for sample in root['samples']:
        raw = sample['raw_sample_id']
        if (raw in root_by_raw or raw not in prepared or raw != sample['sample_directory']
                or selected_uid.get(raw) != sample['sample_uid']):
            raise ValueError('PT_SAMPLE_NOT_BOUND_TO_PREPARED_OBSERVATION')
        verify_sample(pt, sample, check_payloads)
        root_by_raw[raw] = sample
    by_key = {}
    for row in jsonl_rows(shard / 'crosswalk.jsonl'):
        key = key_for(row)
        sample = root_by_raw.get(raw_id(key))
        if (key in by_key or not sample or row['root_build_uid'] != root['root_build_uid']
                or any(row.get(k) != value for k, value in sample.items())):
            raise ValueError('PT_CROSSWALK_SAMPLE_IDENTITY_MISMATCH')
        by_key[key] = row
    if len(by_key) != n:
        raise ValueError('PT_CROSSWALK_ROOT_COVERAGE_MISMATCH')
    binding = dict(shard=str(shard), path=str(pt), verified_sha256=sha256_file(shard / 'verified.json'),
                   root_build_uid=root['root_build_uid'], n_pt=n,
                   root_manifest_sha256=verified['hashes']['pt_v2/root_manifest.json'])
    return binding, by_key, dict(zip(worklist, dispositions, strict=True)), excluded_reason


def jsonl_rows(path):
    with path.open('rb') as stream:
        return [json.loads(line) for line in stream]


def versioned_cache(cache):
    cache = cache.resolve(strict=True)
    if cache.parent.name != 'cache' or cache.parent.parent.name != 'datasets':
        raise ValueError('EXPECTED_VERSIONED_DATASETS_CACHE')
    if (cache / 'index').is_symlink() or (cache / 'projections').is_symlink():
        raise ValueError('PT_PROJECTION_ROOT_SYMLINK_NOT_ALLOWED')
    return cache


def load_bindings(cache, split_dir, shards, *, check_payloads=False):
    split, rows = verify_split(split_dir)
    roots, dispositions, uid_roles, pending = [], {}, {}, {}
    if not shards:
        raise ValueError('PT_PROJECTION_ROOT_BINDING_MISSING')
    for shard in shards:
        root, samples, records, exclusions = verify_shard(cache, shard, check_payloads=check_payloads)
        roots.append(root)
        verified = read_json(shard / 'verified.json')
        retry = verified.get('retry_held')
        if retry is not None:
            check_file(shard / 'verified.json', root['verified_sha256'])
            check_file(shard_file(shard, 'review.jsonl'), retry['review_sha256'])
            review = jsonl_rows(shard / 'review.jsonl')
            if [r['raw_sample_id'] for r in review] != [raw_id(k) for k in records]:
                raise ValueError('PT_RETRY_COVERAGE_MISMATCH')
            previous = {r['raw_sample_id']: (r['parent_verified_sha256'], r['previous_reason']) for r in review}
        for key, record in records.items():
            if key not in rows:
                raise ValueError('PT_SHARD_CONTAINS_OBSERVATION_OUTSIDE_PINNED_UNIVERSE')
            if retry is not None:
                # Only an explicit first retry of the same held observation.
                if (key not in pending or pending.pop(key) != previous[raw_id(key)]
                        or dispositions[key][0] != record['observation']):
                    raise ValueError('PT_RETRY_NOT_ORIGINAL_HELD')
            elif key in dispositions:
                raise ValueError('OBSERVATION_DUPLICATED_ACROSS_PT_WORKLISTS')
            elif record['status'] == 'HELD':
                pending[key] = (root['verified_sha256'], record['reason'])
            sample = samples.get(key)
            if sample:
                uid = sample['sample_uid']
                is_duplicate = uid in uid_roles
                bind_uid_role(uid_roles, uid, rows[key][0])
                if is_duplicate:
                    raise ValueError('DUPLICATE_PT_SAMPLE_UID')
                status = ('PT_READY', record['reason'])
                refs = (uid, sample['build_uid'], sample['sample_manifest_sha256'],
                        root['root_build_uid'], root['root_manifest_sha256'], root['path'])
            else:
                refs = ('',) * 6
                status = (('HELD', record['reason']) if record['status'] == 'HELD' else
                          ('PREPARED_NOT_IN_PT', exclusions[record['observation']['raw_sample_id']]))
            dispositions[key] = (record['observation'], status, refs)
    if len({root['root_manifest_sha256'] for root in roots}) != len(roots):
        raise ValueError('DUPLICATE_PT_ROOT_SHARD')

    # Keep Stage 3 file order. A split assignment is independent of the scientific role.
    with closing(open_index(cache / 'index')) as con:
        count = 0
        for row in con.execute('select * from observation'):
            key = tuple(row[k] for k in KEY)
            if key not in rows or len(rows[key]) != 3:
                raise ValueError('SPLIT_DOES_NOT_COVER_PINNED_APHCP_UNIVERSE')
            role = rows[key][0]
            if role in ROLES[:3] and (row['measured'] != 1 or row['restriction']):
                raise ValueError('ACTIVE_SPLIT_CONTAINS_RESTRICTED_OBSERVATION')
            if role in ('validation', 'test') and row['known_history']:
                raise ValueError('HELD_OUT_SPLIT_CONTAINS_HISTORICALLY_EXPOSED_SITE')
            if key in dispositions:
                original, status, refs = dispositions.pop(key)
                if original != dict(row) or (status[0] == 'PT_READY' and not row['measured']):
                    raise ValueError('PT_DISPOSITION_INDEX_MISMATCH')
            else:
                status, refs = ('NOT_PROCESSED', ''), ('',) * 6
            identity = (row['raw_sample_id'], str(row['measured']), row['restriction'] or '',
                        row['role'] or '', row['chem'] or '', row['state'] or '', row['layer'] or '',
                        str(row['known_history']))
            rows[key] += status + identity + refs
            count += 1
    if count != len(rows) or dispositions:
        raise ValueError('SPLIT_DOES_NOT_COVER_PINNED_APHCP_UNIVERSE')
    return split, rows, roots


def projection_files(directory, rows, *, verify):
    states = Counter()
    totals = dict.fromkeys(ROLES, 0)
    for role in ROLES:
        path = directory / f'{role}_pt.tsv'
        with path.open('r' if verify else 'x', encoding='utf-8', newline='') as stream:
            if verify:
                reader = csv.reader(stream, delimiter='\t', strict=True)
                if tuple(next(reader, ())) != OUTPUT_COLUMNS:
                    raise ValueError('PT_PROJECTION_SCHEMA_MISMATCH:' + role)
            else:
                writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
                writer.writerow(OUTPUT_COLUMNS)
            for key, fields in rows.items():
                if fields[0] != role:
                    continue
                if verify:
                    actual = next(reader, None)
                    if actual != [*map(str, key), *fields]:
                        raise ValueError(f'PT_PROJECTION_SOURCE_ROW_MISMATCH:{role}:{totals[role]+1}')
                else:
                    writer.writerow((*key, *fields))
                totals[role] += 1
                states[role + ':' + fields[3]] += 1
            if verify and next(reader, None) is not None:
                raise ValueError('PT_PROJECTION_EXTRA_ROW:' + role)
    return totals, dict(states)


def verify_projection_receipt(directory: Path, *, check_payloads=False):
    directory = directory.absolute()
    cache = versioned_cache(directory.parent.parent)
    if directory.parent != cache / 'projections' or directory.is_symlink():
        raise ValueError('PT_PROJECTION_MUST_BE_UNDER_VERSIONED_CACHE')
    receipt = read_json(directory / 'receipt.json')
    if (receipt.get('status') != 'SIMULATION_SPLIT_BOUND_TO_VERIFIED_PT'
            or receipt.get('simulation_only') is not True or receipt.get('training_authorized') is not False
            or receipt.get('split_version') != SPLIT_VERSION or receipt.get('index_sha256') != INDEX_SHA
            or set(receipt.get('files', {})) != PROJECTION_FILES):
        raise ValueError('INVALID_SIMULATION_PT_PROJECTION_RECEIPT')
    signed = {k: v for k, v in receipt.items() if k != 'id'}
    if receipt.get('id') != hashlib.sha256(canonical_json_bytes(signed)).hexdigest():
        raise ValueError('PT_PROJECTION_RECEIPT_ID_MISMATCH')
    for name, digest in receipt['files'].items():
        check_file(directory / name, digest)
    split_dir = Path(receipt['split_directory'])
    if not split_dir.is_absolute() or split_dir.resolve(strict=True) != split_dir:
        raise ValueError('PT_PROJECTION_SPLIT_PATH_INVALID')
    check_file(split_dir / 'receipt.json', receipt['split_receipt_sha256'])
    shards = [Path(root['shard']) for root in receipt['pt_roots']]
    split, rows, roots = load_bindings(cache, split_dir, shards, check_payloads=check_payloads)
    if split['id'] != receipt['split_id'] or roots != receipt['pt_roots']:
        raise ValueError('PT_PROJECTION_SOURCE_BINDING_MISMATCH')
    totals, states = projection_files(directory, rows, verify=True)
    if totals != receipt['rows_by_role'] or states != receipt['states_by_role']:
        raise ValueError('PT_PROJECTION_RECEIPT_PARTITION_MISMATCH')
    return receipt


def project(cache: Path, split_dir: Path, shards: list[Path], output: Path, *, check_payloads=False):
    cache = versioned_cache(cache)
    split_dir = split_dir.resolve(strict=True)
    output = output.absolute()
    if output.parent != cache / 'projections' or output.name in ('.', '..') or output.is_symlink():
        raise ValueError('PT_PROJECTION_MUST_BE_UNDER_VERSIONED_CACHE')
    if output.exists():
        raise ValueError('PT_PROJECTION_OUTPUT_ALREADY_EXISTS')
    split, rows, roots = load_bindings(cache, split_dir, shards)
    staging = output.with_name(f'.{output.name}.staging-{uuid4().hex}')
    staging.mkdir(parents=True, exist_ok=False)
    totals, states = projection_files(staging, rows, verify=False)
    del rows
    summary = dict(status='SIMULATION_SPLIT_BOUND_TO_VERIFIED_PT',
                   simulation_only=True, training_authorized=False,
                   split_id=split['id'], split_receipt_sha256=sha256_file(split_dir / 'receipt.json'),
                   split_directory=str(split_dir), split_version=SPLIT_VERSION, index_sha256=INDEX_SHA,
                   pt_roots=roots, rows_by_role=totals, states_by_role=states,
                   files={name: sha256_file(staging / name) for name in PROJECTION_FILES})
    summary['id'] = hashlib.sha256(canonical_json_bytes(summary)).hexdigest()
    with (staging / 'receipt.json').open('xb') as stream:
        stream.write(canonical_json_bytes(summary) + b'\n')
    verify_projection_receipt(staging, check_payloads=check_payloads)
    staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--split-list', type=Path)
    parser.add_argument('--pt-shard', type=Path, action='append')
    parser.add_argument('--check-payloads', action='store_true', help='Also hash all PT artifact bytes')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', type=Path)
    action.add_argument('--verify-only', type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise RuntimeError('REQUIRE_PYTHON_-BI')
    inputs = (args.cache, args.split_list, args.pt_shard)
    if args.verify_only:
        if any(inputs):
            parser.error('--verify-only reads the input bindings from its receipt')
        receipt = verify_projection_receipt(args.verify_only, check_payloads=args.check_payloads)
    else:
        if not all(inputs):
            parser.error('--output requires --cache, --split-list and --pt-shard')
        receipt = project(*inputs, args.output, check_payloads=args.check_payloads)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
