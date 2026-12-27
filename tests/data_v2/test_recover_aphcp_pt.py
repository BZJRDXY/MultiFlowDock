"""Accounting and integrity checks for a frozen APHCP batch."""
import hashlib
import json

import pytest

from scripts import recover_aphcp_pt as r


def _report(aid):
    samples = [dict(raw_sample_id='good', sample_directory='good', sample_uid='ok', build_uid='id')]
    return dict(contract_version=r.PT_V2_CONTRACT, profile=r.PROFILE.value, aidocking_root=str(aid),
                aidocking_root_build_uid='root', esm_model_sha256=r.ESM_SHA, esm_protocol=r.PROTOCOL,
                fixed_sample_manifest_sha256='selected', selection_limit=0, n_selected=2, n_published=1,
                n_failed=1, samples=samples,
                failures=[dict(sample_dir=str(aid / 'samples' / 'bad'), reason='invalid')],
                sample_manifest_sha256=hashlib.sha256(r.canonical_json_bytes(samples)).hexdigest())


@pytest.mark.parametrize('change', ['valid', 'missing', 'duplicate', 'collision', 'wrong_parent',
                                    'wrong_path', 'wrong_uid', 'wrong_selection', 'extra'])
def test_report_must_partition_the_frozen_selection(tmp_path, change):
    report = _report(tmp_path)
    params = (tmp_path, {'good': 'ok', 'bad': 'err'}, 'root', 'selected')
    if change == 'valid':
        assert r.partition(report, *params) == ({'good': report['samples'][0]}, {'bad': 'invalid'})
        return
    if change == 'missing':
        report['failures'].clear()
    elif change == 'duplicate':
        report['samples'] *= 2
    elif change == 'collision':
        report['failures'][0]['sample_dir'] = str(tmp_path / 'samples/good')
    elif change == 'wrong_parent':
        report['aidocking_root_build_uid'] = 'other'
    elif change == 'wrong_path':
        report['failures'][0]['sample_dir'] = str(tmp_path / 'unknown/bad')
    elif change == 'wrong_uid':
        report['samples'][0]['sample_uid'] = 'other'
    elif change == 'wrong_selection':
        report['fixed_sample_manifest_sha256'] = 'other'
    elif change == 'extra':
        report['failures'].append(dict(sample_dir=str(tmp_path / 'samples/extra'), reason='bad'))
    with pytest.raises(ValueError):
        r.partition(report, *params)


def _row(raw, held=False):
    obs = dict(raw_sample_id=raw, role='REVIEW', scope=r.SCOPE, version='v', sid=raw, pid=1, qualified_no=0)
    return dict(observation=obs, status='HELD' if held else 'PREPARED', reason='unknown' if held else 'OK')


def test_ledger_has_exactly_one_final_result_per_request():
    rows = [_row('held', True), _row('excluded'), _row('reuse'), _row('recovered'), _row('bad')]
    good = {'reuse': {'build_uid': 'a'}, 'recovered': {'build_uid': 'b'}}
    args = (rows, {'excluded': 'workspace'}, good, {'bad': 'final'}, {'bad', 'recovered'},
            {'bad': 'initial', 'recovered': 'initial'})
    ledger = r.ledger(*args)
    assert [x['status'] for x in ledger] == ['HELD', 'EXCLUDED', 'PT_READ_VERIFIED', 'PT_READ_VERIFIED', 'PT_FAILED']
    assert [x['technical_pt_ready'] for x in ledger] == [False, False, True, True, False]
    assert not ledger[2]['attempted_in_child'] and ledger[3]['attempted_in_child']
    assert ledger[3]['parent_failure'] == 'initial' and ledger[4]['reason'] == 'final'
    assert all(not x['training_authorized'] and x['label_usable'] is None for x in ledger)
    good['held'] = {}
    with pytest.raises(ValueError, match='NONEXCLUSIVE'):
        r.ledger(*args)
    good.clear()
    with pytest.raises(ValueError, match='NONEXCLUSIVE'):
        r.ledger(*args)


def test_resume_rejects_drift_and_ignores_uncommitted_files(tmp_path):
    pending = tmp_path / '.staging/raw'
    pending.mkdir(parents=True)
    (pending / 'artifact_manifest.json').write_text('{}')
    assert r.interrupted(tmp_path, {'raw': 'id'}) == {}
    path = tmp_path / 'fixed.jsonl'
    original = r.fixed(path, {'raw': 'id'})
    assert original == r.fixed(path, {'raw': 'id'})
    with pytest.raises(ValueError, match='RESUME_INPUT_CHANGED'):
        r.fixed(path, {'raw': 'other'})
    assert json.loads(path.read_bytes()) == dict(raw_sample_id='raw', sample_uid='id')


def test_stale_marker_requires_owner_check_and_published_always_rejected(tmp_path):
    (tmp_path / 'running').mkdir()
    with pytest.raises(RuntimeError, match='RUNNING_MARKER'):
        r.guard_parent(tmp_path, False)
    r.guard_parent(tmp_path, True)
    assert (tmp_path / 'running').is_dir()
    (tmp_path / 'verified.json').touch()
    with pytest.raises(RuntimeError, match='ALREADY_PUBLISHED'):
        r.guard_parent(tmp_path, True)


def test_all_failures_close_without_a_fake_root_or_duplicate_retry(tmp_path, monkeypatch):
    parent, out = tmp_path / 'parent', tmp_path / 'child'
    source = parent / 'pt_v2'
    source.mkdir(parents=True)
    rows = [_row('held', True), _row('bad')]
    monkeypatch.setattr(r, 'parent_pins', lambda _: {'fixed': 'snapshot'})
    monkeypatch.setattr(r, 'read_parent', lambda _: (rows, {}, {'bad': 'err'}, 'root'))
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    esm = tmp_path / 'esm'
    esm.write_bytes(b'weights')
    monkeypatch.setattr(r, 'ESM_SHA', r.sha256_file(esm))
    attempts = []

    def fail_one(aid, pt, esm, selection, workers, *, reuse):
        assert not reuse and r.jsonl_rows(selection) == [{'raw_sample_id': 'bad', 'sample_uid': 'err'}]
        attempts.append('bad')
        pt.mkdir()
        report = _report(aid)
        report.update(n_selected=1, n_published=0, samples=[], fixed_sample_manifest_sha256=r.sha256_file(selection),
                      sample_manifest_sha256=hashlib.sha256(r.canonical_json_bytes([])).hexdigest())
        r.freeze(pt / 'build_report.json', r.lines([report]))
        raise InterruptedError('simulated exit after writing retry report')

    monkeypatch.setattr(r, 'run_builder', fail_one)
    kwargs = dict(parent=parent, output_root=out, esm=esm, workers=1, retry_failed=False)
    with pytest.raises(InterruptedError):
        r.recover(**kwargs)
    assert not (out / 'closeout.json').exists()
    result = r.recover(**kwargs)
    assert result['n_pt'] == 0 and result['counts'] == {'HELD': 1, 'PT_FAILED': 1}
    assert not (out / 'pt_v2').exists() and result['technical_pt_root'] is None
    assert r.recover(**kwargs) == result and attempts == ['bad']
    with pytest.raises(ValueError, match='RESUME_INPUT_CHANGED'):
        r.recover(**dict(kwargs, retry_failed=True))
    result['hashes'].clear()
    (out / 'closeout.json').write_bytes(r.lines([result]))
    with pytest.raises(ValueError, match='CLOSEOUT_INVENTORY_MISMATCH'):
        r.recover(**kwargs)
    (out / 'committed.jsonl').unlink()
    with pytest.raises(FileNotFoundError):
        r.recover(**kwargs)
    assert not (out / 'committed.jsonl').exists() and attempts == ['bad']


def test_closed_recheck_preserves_build_order_distinct_from_worklist(tmp_path, monkeypatch):
    parent, out = tmp_path / 'parent', tmp_path / 'child'
    (parent / 'pt_v2').mkdir(parents=True)
    rows = [_row('a'), _row('b')]
    selected = {'b': 'uid2', 'a': 'uid1'}
    samples = {k: dict(raw_sample_id=k, sample_uid=v) for k, v in selected.items()}
    monkeypatch.setattr(r, 'parent_pins', lambda _: {'fixed': 'snapshot'})
    monkeypatch.setattr(r, 'read_parent', lambda _: (rows, {}, selected, 'root'))
    monkeypatch.setattr(r, 'interrupted', lambda *_: dict(samples))
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    esm = tmp_path / 'esm'
    esm.write_bytes(b'weights')
    monkeypatch.setattr(r, 'ESM_SHA', r.sha256_file(esm))
    monkeypatch.setattr(r, 'stage_sample', lambda _, pt, s: (pt / 'samples' / s['raw_sample_id']).mkdir())
    monkeypatch.setattr(r, 'verify_sample', lambda *_: None)

    def builder(aid, pt, esm, selection, workers, *, reuse):
        assert reuse and r.jsonl_rows(selection) == list(samples.values())
        r.freeze(pt / 'root_manifest.json', r.lines([dict(samples=list(samples.values()), root_build_uid='root')]))
        r.freeze(pt / 'build_report.json', b'{}')

    def audit(child, expected, workers):
        folder = child / 'audit_fixture'
        folder.mkdir()
        v = dict(n_training_samples_verified=2, n_input_only_samples_verified=2, input_only_target_open_count=0)
        r.freeze(folder / 'summary.json', r.lines([dict(status='PASS', sample_n=2, strict_verification=v)]))
        for name in ('run_config.json', 'sample_audit.jsonl', 'sample_audit.tsv'):
            r.freeze(folder / name, b'')
        binding = dict(pt_root_manifest_sha256=r.sha256_file(child / 'pt_v2/root_manifest.json'))
        outputs = {f.name: r.sha256_file(f) for f in folder.iterdir()}
        r.freeze(folder / 'evidence_hashes.json', r.lines([dict(input=binding, outputs=outputs)]))
        return 'root', v, folder

    monkeypatch.setattr(r, 'run_builder', builder)
    monkeypatch.setattr(r, 'audit_root', audit)
    kwargs = dict(parent=parent, output_root=out, esm=esm, workers=1, retry_failed=False)
    result = r.recover(**kwargs)
    assert [row['raw_sample_id'] for row in r.jsonl_rows(out / 'ledger.jsonl')] == ['a', 'b']
    assert r.recover(**kwargs) == result
