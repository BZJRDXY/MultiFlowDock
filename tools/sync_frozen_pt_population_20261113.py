"""Synchronize the 33 certified repairs and resolve the fixed 38,817 UID set.

This task-specific utility never starts training or changes population membership.
The receiver keeps the old sample directories and root index for rollback.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from contextlib import ExitStack

PRO = Path('/data/exp/users/wuzheyu/datasets/cache/full_training_population_a100297282_20261113')
APO = 'CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2'
UID_SHA = '74e0aecfd3fa19cba8360f451fd7d15069be31746315478ba8291c703488f9cf'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    with pending.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def lines(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_sample(folder, expected):
    if digest(folder / 'artifact_manifest.json') != expected:
        raise ValueError('SAMPLE_MANIFEST_CHANGED:' + str(folder))
    m = read(folder / 'artifact_manifest.json')
    for a in m['artifacts']:
        p = folder / a['relative_path']
        if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()):
            raise ValueError('UNSAFE_ARTIFACT_PATH')
        if digest(p) != a['content_sha256']:
            raise ValueError('ARTIFACT_CHECKSUM:' + str(p))
    return m


def catalog_record(uid, row):
    return {k: row[k] for k in ('sample_uid', 'raw_sample_id', 'build_uid', 'sample_manifest_sha256')}


def pack(out):
    out.mkdir(parents=True, exist_ok=False)
    root = Path('/data/fast2/users/wuzheyu/datasets/cache') / APO
    old_file = Path('/data/fast2/users/wuzheyu/datasets/cache/apo_holo_mapping_repair_20261111_2300_backup/root_manifest_before.json')
    old, new = read(old_file), read(root / 'root_manifest.json')
    old_roots = read(PRO / 'a100_metadata/roots.json')
    assert digest(old_file) == old_roots[0]['sha256']
    assert [s['sample_uid'] for s in old['samples']] == [s['sample_uid'] for s in new['samples']]
    changed = [(i, a, b) for i, (a, b) in enumerate(zip(old['samples'], new['samples'])) if a != b]
    assert len(changed) == 33
    certified = set()
    for name in ('apo_holo_mapping_repair_20261111_2300_backup', 'apo_holo_mapping_repair227_20261111_2325_batch16_backup'):
        receipt = read(Path('/data/fast2/users/wuzheyu/datasets/cache') / name / 'installation_receipt.json')
        assert receipt['status'] == 'INSTALLED_ORIGINAL_PATHS_VALIDATED' and receipt['backup_content_verified']
        certified.update(r['UID'] for r in receipt['repairs'])
    assert {b['sample_uid'] for _, _, b in changed} == certified
    files = {'root_manifest.json': digest(root / 'root_manifest.json')}
    repairs = []
    for i, a, b in changed:
        folder = root / 'samples' / b['sample_directory']
        m = verify_sample(folder, b['sample_manifest_sha256'])
        assert m['qc']['mapping_parent_build_uid'] == a['build_uid']
        for p in folder.rglob('*'):
            if p.is_file():
                assert not p.is_symlink()
                files[p.relative_to(root).as_posix()] = digest(p)
        repairs.append(dict(index=i, old=a, new=b))
    uid_file = PRO / 'frozen_contract/fixed_training_UIDs.jsonl'
    assert digest(uid_file) == UID_SHA
    cross = lines(PRO / 'frozen_contract/cross_server_rows.jsonl')
    roots = {}
    catalog = []
    for a in cross:
        p = a['pro']
        if p['root'] not in roots:
            roots[p['root']] = read(Path(p['root']) / 'root_manifest.json')
        r = roots[p['root']]['samples'][p['index']]
        assert r['sample_uid'] == a['UID']
        catalog.append(catalog_record(a['UID'], r))
    assert len(catalog) == 38817 and len({r['sample_uid'] for r in catalog}) == 38817
    with (out / 'expected_catalog.jsonl').open('x', encoding='utf-8') as f:
        for r in catalog:
            f.write(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n')
    shutil.copyfile(uid_file, out / 'fixed_training_UIDs.jsonl')
    bundle = out / 'certified_repairs33.tar.gz'
    with tarfile.open(bundle, 'w:gz', compresslevel=3) as tf:
        for rel in sorted(files):
            tf.add(root / rel, arcname=rel, recursive=False)
    receipt = dict(status='PACKAGED_CERTIFIED_REPAIRS33', old_root_sha=digest(old_file),
        new_root_sha=files['root_manifest.json'], new_root_build_uid=new['root_build_uid'],
        archive_sha=digest(bundle), archive_bytes=bundle.stat().st_size, files=files, repairs=repairs,
        UID_SHA256=UID_SHA, effective_UIDs=38817,
        catalog_sha=digest(out / 'expected_catalog.jsonl'), population_changes=0)
    dump(out / 'sync_plan.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('files','repairs')}, ensure_ascii=False), flush=True)


def exchange(left, right):
    fn = ctypes.CDLL(None, use_errno=True).renameat2
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    if fn(-100, os.fsencode(left), -100, os.fsencode(right), 2):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def extract_checked(archive, folder, files):
    folder.mkdir(exist_ok=False)
    seen = set()
    with tarfile.open(archive) as tf:
        for item in tf:
            rel = PurePosixPath(item.name)
            if not item.isfile() or rel.is_absolute() or '..' in rel.parts or item.name not in files or item.name in seen:
                raise ValueError('UNSAFE_OR_UNEXPECTED_ARCHIVE_MEMBER')
            seen.add(item.name)
            target = folder / item.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(item) as source, target.open('xb') as dest:
                shutil.copyfileobj(source, dest)
            if digest(target) != files[item.name]:
                raise ValueError('EXTRACTED_FILE_CHECKSUM')
    assert seen == set(files)


def training_readers():
    import psutil
    found = []
    for p in psutil.process_iter(['pid', 'cmdline']):
        try:
            args = p.info['cmdline'] or []
            if any(Path(a).name in ('train_dynamic_v2.py', 'run_dynamic_v2_auto_oom.py') for a in args):
                found.append(p.info['pid'])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return found


def receive(task):
    import fcntl
    root = Path('/home/dataset-local/data_local/wuzheyu/datasets/cache') / APO
    assert root.resolve() == root and task.resolve().is_relative_to(root.parents[2])
    plan = read(task / 'sync_plan.json')
    assert len(plan['repairs']) == 33 and plan['effective_UIDs'] == 38817
    assert digest(task / 'certified_repairs33.tar.gz') == plan['archive_sha']
    assert not training_readers(), 'ACTIVE_A100_TRAINER'
    assert digest(root / 'root_manifest.json') == plan['old_root_sha'], 'PARENT_ROOT_CHANGED'
    ready = task / 'ready'
    extract_checked(task / 'certified_repairs33.tar.gz', ready, plan['files'])
    old_root = read(root / 'root_manifest.json')
    new_root = read(ready / 'root_manifest.json')
    assert [s['sample_uid'] for s in old_root['samples']] == [s['sample_uid'] for s in new_root['samples']]
    changed_indices = {i for i,(a,b) in enumerate(zip(old_root['samples'],new_root['samples'])) if a != b}
    assert changed_indices == {r['index'] for r in plan['repairs']}
    backup = task / 'backup'
    backup.mkdir(exist_ok=False)
    shutil.copyfile(root / 'root_manifest.json', backup / 'root_manifest_before.json')
    swapped = []
    with ExitStack() as stack:
        for lock in (root / '.pt_build.lock', root.parent / 'mapping_repair_20261111.lock', task / 'writer.lock'):
            f = stack.enter_context(lock.open('a'))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not training_readers()
        assert digest(root / 'root_manifest.json') == plan['old_root_sha']
        for r in plan['repairs']:
            name = r['new']['sample_directory']
            assert name == r['old']['sample_directory'] and Path(name).name == name
            verify_sample(root / 'samples' / name, r['old']['sample_manifest_sha256'])
            verify_sample(ready / 'samples' / name, r['new']['sample_manifest_sha256'])
        try:
            for r in plan['repairs']:
                name = r['new']['sample_directory']
                exchange(root / 'samples' / name, ready / 'samples' / name)
                swapped.append(name)
                dump(backup / 'installation_receipt.json', dict(status='COMMITTING', swapped=swapped))
            os.replace(ready / 'root_manifest.json', root / 'root_manifest.json')
            from multiflowdock.data_v2.loader import StrictPTV2Loader
            from multiflowdock.data_v2.contracts import BuildProfile
            full = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)
            pure = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY)
            for r in plan['repairs']:
                loaded = full.load_index(r['index'])
                assert loaded.meta['build_uid'] == r['new']['build_uid']
                assert pure.load_index(r['index']).targets is None
                name = r['new']['sample_directory']
                verify_sample(root / 'samples' / name, r['new']['sample_manifest_sha256'])
                verify_sample(ready / 'samples' / name, r['old']['sample_manifest_sha256'])
            assert digest(root / 'root_manifest.json') == plan['new_root_sha']
        except Exception as error:
            for name in reversed(swapped):
                exchange(root / 'samples' / name, ready / 'samples' / name)
            shutil.copyfile(backup / 'root_manifest_before.json', task / 'rollback_root.json')
            os.replace(task / 'rollback_root.json', root / 'root_manifest.json')
            dump(backup / 'installation_receipt.json', dict(status='ROLLED_BACK', error=repr(error)))
            raise
        result = dict(status='A100_CERTIFIED_REPAIRS33_INSTALLED_VALIDATED', samples=33,
            old_versions_retained=str(ready / 'samples'), old_root_retained=str(backup / 'root_manifest_before.json'),
            root_sha=plan['new_root_sha'], root_build_uid=plan['new_root_build_uid'],
            strict_loaded=33, input_only_checked=33, training_started=False, PT_deleted=0)
        dump(backup / 'installation_receipt.json', result)
        print(json.dumps(result), flush=True)


def finalize(task, host):
    uid_file = task / 'fixed_training_UIDs.jsonl'
    catalog_file = task / 'expected_catalog.jsonl'
    assert digest(uid_file) == UID_SHA
    plan = read(task / 'sync_plan.json')
    assert digest(catalog_file) == plan['catalog_sha']
    desired, expected = lines(uid_file), lines(catalog_file)
    assert len(desired) == len(expected) == 38817
    if host == 'pro':
        cross = lines(PRO / 'frozen_contract/cross_server_rows.jsonl')
        locations = [(r['pro']['root'], r['pro']['index']) for r in cross]
    else:
        original = Path('/home/dataset-local/data_local/wuzheyu/datasets/cache/pt_population_freeze_20261113')
        roots = read(original / 'roots.json')
        source = {r['sample_uid']:r for r in lines(original / 'selected_rows.jsonl')}
        locations = [(roots[source[r['sample_uid']]['root_ordinal']]['path'],source[r['sample_uid']]['local_index']) for r in desired]
    roots = list(dict.fromkeys(p for p,_ in locations))
    manifests = {p:read(Path(p) / 'root_manifest.json') for p in roots}
    actual = []
    for wanted, target, (p,i) in zip(desired, expected, locations):
        row = manifests[p]['samples'][i]
        assert row['sample_uid'] == wanted['sample_uid'] == target['sample_uid']
        current = catalog_record(wanted['sample_uid'], row)
        assert current == target, ('RELEASE_VERSION_MISMATCH',wanted['raw_sample_id'])
        actual.append(current)
    from multiflowdock.dynamic_v2.subset import root_rows, load_subset
    bindings, all_rows = root_rows(roots)
    offsets, total = {}, 0
    for p in roots:
        offsets[p] = total
        total += len(manifests[p]['samples'])
    selected = [all_rows[offsets[p]+i] for p,i in locations]
    assert [r['sample_uid'] for r in selected] == [r['sample_uid'] for r in desired]
    output = task / (host + '_fixed_training')
    output.mkdir(exist_ok=False)
    # Older server loaders call an all-train/no-validation selection "overfit".
    # It is an index-format flag here, not a new capacity-training recipe.
    subset = dict(roots=bindings, train=selected, validation=[], excluded_indices=[], all_train=True, overfit=True,
        note='Frozen 38817 A100297282 effective UIDs; 33 certified Pro repairs synchronized. Legacy overfit flag only enables all-train/no-validation indexing. No independent validation split claim.')
    dump(output / 'population.json', subset)
    dump(output / 'training_sources.json', dict(pt_roots=roots, subset_file=str(output / 'population.json')))
    assert load_subset(output / 'population.json',roots,'train') == [r['index'] for r in selected]
    result = dict(status='FIXED38817_DATA_VERSION_UNIFIED', host=host, data_ready=True,
        UID_count=38817, UID_order_SHA256=UID_SHA, catalog_SHA256=plan['catalog_sha'],
        sample_version_mismatches=0, roots=len(roots), subset_loader_verified=True,
        full_training_activation_allowed=False, training_requires_separate_authorization=True,
        extra_UIDs_not_selected=True, PT_deleted=0, inference_or_training_started=False,
        payload_verification='33 changed samples all-file SHA and strict load; other samples release/manifest identities, not fresh full-payload rehash',
        training_sources=str(output / 'training_sources.json'))
    dump(output / 'population_contract.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('pack','receive','finalize'))
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--host', choices=('a100','pro'))
    a = p.parse_args()
    if a.action == 'pack':
        pack(a.task)
    elif a.action == 'receive':
        receive(a.task)
    else:
        if not a.host:
            p.error('--host is required for finalize')
        finalize(a.task,a.host)
