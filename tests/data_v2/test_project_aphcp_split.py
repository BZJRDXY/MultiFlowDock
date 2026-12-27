from __future__ import annotations

from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from multiflowdock.data_v2 import aphcp_archive as archive
from multiflowdock.data_v2.aphcp_archive import KEY, canonical_json_bytes, sha256_file
from scripts import project_aphcp_split as tool


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value) + b'\n')


def _tsv(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def _key(n):
    return (archive.VERSIONS[0], f'site-{n}', n, 0)


def _split(parent, roles=('train', 'excluded', 'unresolved', 'train'), shared=False):
    staging = parent / 'split-staging'
    staging.mkdir(parents=True)
    counts = {}
    for role in tool.ROLES:
        rows = [(*_key(i), f'group-{1 if shared else i}', 'simulation')
                for i, assigned in enumerate(roles, 1) if role == assigned]
        _tsv(staging / f'{role}.tsv', tool.SPLIT_COLUMNS, rows)
        counts[role] = len(rows)
    _tsv(staging / 'additional_conflicts.tsv', ('group', 'rule', 'dimension', 'left_object',
                                              'right_object', 'other_group', 'protected_role'), [])
    files = {f.name: sha256_file(f) for f in staging.iterdir()}
    receipt = dict(version=tool.SPLIT_VERSION, simulation_only=True, after=counts, test_sha=files['test.tsv'])
    receipt['id'] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    _json(staging / 'receipt.json', receipt | {'files': files})
    directory = parent / receipt['id']
    staging.rename(directory)
    return directory


def _sample(pt, rec):
    raw = rec['raw_sample_id']
    folder = pt / 'samples' / raw
    artifacts = []
    for kind in sorted(tool.ALL_PT_ARTIFACT_TYPES):
        side = 'INPUT' if kind in tool.INPUT_ARTIFACT_TYPES else 'TARGET'
        path = folder / side.lower() / f'{kind}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(kind.encode())
        artifacts.append(dict(artifact_type=kind, relative_path=path.relative_to(folder).as_posix(),
                              visibility=side, content_sha256=sha256_file(path)))
    sample = dict(raw_sample_id=raw, sample_directory=raw, sample_uid='sample:1', build_uid='build:1')
    path = folder / 'artifact_manifest.json'
    _json(path, dict(**sample, contract_version=tool.PT_V2_CONTRACT,
                     profile='generator_training', artifacts=artifacts))
    return sample | dict(sample_manifest_sha256=sha256_file(path))


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    cache = tmp_path / 'datasets/cache/fixture'
    shard = cache / 'shards/pilot'
    shard.mkdir(parents=True)
    records = [dict(zip(KEY, _key(i)), raw_sample_id=archive.raw_id(_key(i)), role='REVIEW',
                    chem='ccd:ABC', state='pending', layer='ordinary', known_history=int(i == 4),
                    measured=int(i != 2), restriction='register_limited' if i == 2 else None)
               for i in range(1, 5)]
    index = cache / 'index/observations.sqlite'
    index.parent.mkdir()
    with closing(sqlite3.connect(index)) as con:
        con.execute('create table observation(' + ','.join(records[0]) + ')')
        con.executemany('insert into observation values(' + ','.join('?' * len(records[0])) + ')',
                        [tuple(r.values()) for r in records])
        con.commit()
    monkeypatch.setattr(archive, 'INDEX_SHA', sha256_file(index))
    monkeypatch.setattr(tool, 'INDEX_SHA', archive.INDEX_SHA)
    monkeypatch.setattr(tool, 'OBSERVATIONS', len(records))
    _json(index.parent / 'inventory.json', dict(index_sha256=archive.INDEX_SHA, release=archive.RELEASE,
                                               identity_sha256=archive.IDENTITY, snapshots_sha256=archive.SNAPSHOTS))
    _tsv(shard / 'worklist.tsv', KEY, [_key(1), _key(2), _key(3)])
    ledger = [dict(observation=r, status='PREPARED' if r['measured'] else 'HELD',
                   reason='OK' if r['measured'] else 'REGISTER_LIMITED') for r in records[:3]]
    (shard / 'dispositions.jsonl').write_bytes(b''.join(canonical_json_bytes(r) + b'\n' for r in ledger))
    meta = dict(index_sha256=archive.INDEX_SHA, release=archive.RELEASE, n_requested=3,
                counts={'PREPARED': 2, 'HELD': 1}, ledger_sha256=sha256_file(shard / 'dispositions.jsonl'),
                worklist_sha256=sha256_file(shard / 'worklist.tsv'))
    _json(shard / 'preparation.json', meta)
    sample = _sample(shard / 'pt_v2', records[0])
    _json(shard / 'crosswalk.jsonl', dict(zip(KEY, _key(1)), **sample, root_build_uid='root:1'))
    _json(shard / 'pt_v2/root_manifest.json', dict(
        root_build_uid='root:1', n_selected=1, n_published=1, n_failed=0, failures=[], samples=[sample],
        contract_version=tool.PT_V2_CONTRACT, profile='generator_training',
        sample_manifest_sha256=hashlib.sha256(canonical_json_bytes([sample])).hexdigest()))
    _json(shard / 'pt_v2/build_report.json', tool.read_json(shard / 'pt_v2/root_manifest.json') |
          dict(execution=dict(supervisor=dict(base_worker_devices=['cpu'], worker_n=1))))
    workspace = shard / 'workspace'
    _json(workspace / 'selected.jsonl', sample)
    _json(workspace / 'excluded.jsonl', dict(raw_sample_id=records[2]['raw_sample_id'], reason='REVIEW_REQUIRED'))
    _json(workspace / 'production_workspace_manifest.json', dict(
        dataset=archive.DATASET, release=archive.RELEASE, n_selected=1, n_excluded=1,
        selection_manifest='selected.jsonl', selection_manifest_sha256=sha256_file(workspace / 'selected.jsonl'),
        exclusions_manifest='excluded.jsonl', exclusions_manifest_sha256=sha256_file(workspace / 'excluded.jsonl')))
    _json(shard / 'scientific_audit/evidence_hashes.json', {})
    _json(shard / 'verified.json', dict(
        status='VERIFIED_PT_SHARD', training=False, training_population_changed=False, gpu=False,
        pt_root=str(shard / 'pt_v2'), n_pt=1, workspace_excluded=1, preparation=meta,
        verification=dict(n_input_only_samples_verified=1, n_training_samples_verified=1, input_only_target_open_count=0),
        hashes={f: sha256_file(shard / f) for f in tool.SHARD_FILES}))
    return cache, _split(tmp_path / 'a'), [shard], cache / 'projections/one'


def _read_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def test_two_simulations_reuse_exact_pt_and_preserve_review(pilot, tmp_path):
    cache, _, shards, out = pilot
    a = tool.project(*pilot, check_payloads=True)
    alternate = _split(tmp_path / 'b', ('test', 'excluded', 'unresolved', 'train'))
    b = tool.project(cache, alternate, shards, out.parent / 'two')
    assert a['split_id'] != b['split_id'] and a['pt_roots'] == b['pt_roots']
    assert a['simulation_only'] and not a['training_authorized']
    assert a['rows_by_role']['validation'] == 0
    assert a['states_by_role'] == {'train:PT_READY': 1, 'excluded:HELD': 1,
                                   'unresolved:PREPARED_NOT_IN_PT': 1, 'train:NOT_PROCESSED': 1}
    original, untouched = _read_rows(out / 'train_pt.tsv')
    moved, = _read_rows(out.parent / 'two/test_pt.tsv')
    assert original | {'split_role': 'test'} == moved
    assert original['split_role'] == 'train' and original['role'] == 'REVIEW'
    assert original['qualified_no'] == '0' and Path(original['pt_root']) == shards[0] / 'pt_v2'
    assert untouched['history_exposed'] == '1' and not untouched['sample_uid']
    assert _read_rows(out / 'excluded_pt.tsv')[0]['restriction'] == 'register_limited'
    assert _read_rows(out / 'unresolved_pt.tsv')[0]['pt_reason'] == 'REVIEW_REQUIRED'
    assert tool.verify_projection_receipt(out) == a
    with pytest.raises(ValueError, match='ALREADY_EXISTS'):
        tool.project(*pilot)


@pytest.mark.parametrize('column', ['role', 'split_role', 'split_group', 'split_reason', 'sample_uid',
                                    'build_uid', 'sample_manifest_sha256', 'history_exposed', 'drop'])
def test_projection_rejects_resigned_output_that_disagrees_with_sources(pilot, column):
    out = pilot[-1]
    result = tool.project(*pilot)
    file = out / 'train_pt.tsv'
    rows = _read_rows(file)
    if column == 'drop':
        rows.pop()
    else:
        rows[0][column] = 'incorrect'
    _tsv(file, tool.OUTPUT_COLUMNS, [row.values() for row in rows])
    with pytest.raises(ValueError, match='APHCP_PIN_MISMATCH'):
        tool.verify_projection_receipt(out)
    result['files'][file.name] = sha256_file(file)
    del result['id']
    result['id'] = hashlib.sha256(canonical_json_bytes(result)).hexdigest()
    _json(out / 'receipt.json', result)
    with pytest.raises(ValueError, match='PT_PROJECTION_SOURCE_ROW_MISMATCH'):
        tool.verify_projection_receipt(out)


@pytest.mark.parametrize(('roles', 'shared', 'error'), [
    (('train', 'excluded', 'unresolved', 'test'), False, 'HISTORICALLY_EXPOSED'),
    (('train', 'train', 'unresolved', 'train'), False, 'RESTRICTED_OBSERVATION'),
    (('test', 'excluded', 'unresolved', 'train'), True, 'GROUP_CROSSES'),
    (('test', 'excluded', 'unresolved'), False, 'DOES_NOT_COVER'),
])
def test_invalid_partition_never_publishes(pilot, tmp_path, roles, shared, error):
    cache, _, shards, out = pilot
    with pytest.raises(ValueError, match=error):
        tool.project(cache, _split(tmp_path / 'other', roles, shared), shards, out)
    assert not out.exists()


def test_verify_checks_original_split_and_artifact_manifest(pilot):
    _, split, shards, out = pilot
    tool.project(*pilot)
    manifest = next(shards[0].glob('pt_v2/samples/*/artifact_manifest.json'))
    manifest.write_bytes(b'changed')
    with pytest.raises(ValueError, match='APHCP_PIN_MISMATCH:.*artifact_manifest'):
        tool.verify_projection_receipt(out)
    (split / 'receipt.json').write_bytes(b'changed')
    with pytest.raises(ValueError, match='APHCP_PIN_MISMATCH:.*receipt'):
        tool.verify_projection_receipt(out)


def test_payload_corruption_preserves_failed_staging_and_allows_retry(pilot):
    _, _, shards, out = pilot
    path = next(shards[0].glob('pt_v2/samples/*/input/*.pt'))
    old = path.read_bytes()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='APHCP_PIN_MISMATCH'):
        tool.project(*pilot, check_payloads=True)
    assert not out.exists() and len(list(out.parent.glob('.one.staging-*'))) == 1
    path.write_bytes(old)
    tool.project(*pilot, check_payloads=True)
    assert out.is_dir() and len(list(out.parent.glob('.one.staging-*'))) == 1


def test_duplicated_shard_and_external_file_rejected(pilot):
    cache, split, shards, out = pilot
    with pytest.raises(ValueError, match='DUPLICATED_ACROSS_PT_WORKLISTS'):
        tool.project(cache, split, shards * 2, out)
    with pytest.raises(ValueError, match='INVALID_PT_SHARD_FILE'):
        tool.shard_file(shards[0], '../pilot/verified.json')
    with pytest.raises(ValueError, match='MUST_BE_UNDER_VERSIONED_CACHE'):
        tool.project(cache, split, shards, cache / 'shards/another')


def test_projection_uid_role_guard_is_stable():
    roles = {}
    tool.bind_uid_role(roles, 'sample:1', 'train')
    tool.bind_uid_role(roles, 'sample:1', 'train')
    with pytest.raises(ValueError, match='IDENTICAL_PT_SAMPLE_CROSSES_SPLIT_ROLES'):
        tool.bind_uid_role(roles, 'sample:1', 'validation')


def test_execution_requires_bound_report_and_readback(pilot):
    cache, _, (s,), _ = pilot
    proof = s / 'verified.json'
    report = s / 'pt_v2/build_report.json'
    v = tool.read_json(proof) | dict(gpu=True, pt_workers=1)
    _json(proof, v)
    with pytest.raises(ValueError, match='NOT_VERIFIED_OFFLINE'):
        tool.verify_shard(cache, s)
    v['build_report_sha256'] = sha256_file(report)
    _json(proof, v)
    with pytest.raises(ValueError, match='DEVICE_OR_ROOT'):
        tool.verify_shard(cache, s)
    r = tool.read_json(report)
    r['execution']['supervisor']['base_worker_devices'] = ['cuda:0']
    _json(report, r)
    with pytest.raises(ValueError, match='PIN_MISMATCH'):
        tool.verify_shard(cache, s)
    v['build_report_sha256'] = sha256_file(report)
    _json(proof, v)
    with pytest.raises(ValueError, match='AUDIT_NOT_BOUND'):
        tool.verify_shard(cache, s)
    audit = s / 'scientific_audit'
    outputs = {}
    for name in ('run_config.json', 'sample_audit.jsonl', 'sample_audit.tsv', 'summary.json'):
        _json(audit / name, dict(status='PASS', sample_n=1, strict_verification=v['verification']))
        outputs[name] = sha256_file(audit / name)
    _json(audit / 'evidence_hashes.json', dict(outputs=outputs, input=dict(
        pt_root_manifest=str(s / 'pt_v2/root_manifest.json'),
        pt_root_manifest_sha256=v['hashes']['pt_v2/root_manifest.json'])))
    v['hashes']['scientific_audit/evidence_hashes.json'] = sha256_file(audit / 'evidence_hashes.json')
    _json(proof, v)
    tool.verify_shard(cache, s, check_payloads=True)
    _json(audit / 'summary.json', {})
    with pytest.raises(ValueError, match='PIN_MISMATCH'):
        tool.verify_shard(cache, s)


@pytest.mark.parametrize('change', ['ok', 'parent_digest', 'wrong_previous', 'original_ready', 'repeated'])
def test_retry_only_once_and_only_over_bound_hold(pilot, monkeypatch, change):
    cache, split, (source,), _ = pilot
    # Isolate the cross-shard policy from the per-shard reader.
    normal = tool.verify_shard
    root, _, records, _ = normal(cache, source)
    key = _key(1 if change == 'original_ready' else 2)
    entry = records[key]
    retry = cache / 'shards/second'
    r = dict(raw_sample_id=archive.raw_id(key), previous_reason=entry['reason'],
             parent_verified_sha256=root['verified_sha256'])
    if change == 'wrong_previous':
        r['previous_reason'] = 'other'
    if change == 'parent_digest':
        r['parent_verified_sha256'] = 'different'
    _json(retry / 'review.jsonl', r)
    _json(retry / 'verified.json', dict(retry_held=dict(review_sha256=sha256_file(retry / 'review.jsonl'))))

    def checked(c, shard, **kw):
        if shard == source:
            return normal(c, shard, **kw)
        return (dict(verified_sha256=sha256_file(retry / 'verified.json'), root_manifest_sha256='retry'),
                {}, {key: entry | dict(status='HELD', reason='NEW_REASON')}, {})

    monkeypatch.setattr(tool, 'verify_shard', checked)
    if change == 'ok':
        _, rows, _ = tool.load_bindings(cache, split, [source, retry])
        assert rows[key][3:5] == ('HELD', 'NEW_REASON') and len(rows) == 4
    else:
        with pytest.raises(ValueError, match='PT_RETRY_NOT_ORIGINAL_HELD'):
            tool.load_bindings(cache, split, [source, retry] + ([retry] if change == 'repeated' else []))


def test_retry_checks_signed_outcome_and_run(tmp_path):
    run = tmp_path / 'build_run.json'
    review = tmp_path / 'review.jsonl'
    rec = dict(raw_sample_id='x', status='PREPARED', reason='OK', previous_reason='OLD', parent_verified_sha256='p')
    _json(run, dict(workers=4, training=False, device='cuda:0'))
    _json(review, rec)
    meta = dict(review_sha256=sha256_file(review))
    v = dict(gpu=True, pt_workers=4, build_report_sha256='r', build_run_sha256=sha256_file(run), retry_held=meta)
    item = dict(observation=dict(raw_sample_id='x'), status='PREPARED', reason='OK')
    tool.verify_retry(tmp_path, v, meta, [item])
    with pytest.raises(ValueError, match='COVERAGE_MISMATCH'):
        tool.verify_retry(tmp_path, v, meta, [item | dict(reason='OTHER')])
    with pytest.raises(ValueError, match='UNBOUND'):
        tool.verify_retry(tmp_path, v | dict(retry_held=None), meta, [item])
    _json(run, {})
    with pytest.raises(ValueError, match='PIN_MISMATCH'):
        tool.verify_retry(tmp_path, v, meta, [item])
