"""Read the four pinned APHCP releases. No split or model decisions here."""
from __future__ import annotations

from contextlib import closing, contextmanager
import csv
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from multiflowdock.data_v2_candidate.identity import canonical_json_bytes, sha256_bytes, sha256_file


DATASET = 'aphcp_experimental_apo'
RELEASE = 'aphcp-four-editions-20261224'
SCOPE = 'STAGED_STRUCTURAL_ONLY'
KEY = ('version', 'sid', 'pid', 'qualified_no')
VERSIONS = (
    'fdae998fb7d97c445743f08c0be6159deb10e009a4b610625a373e91667d2618',
    '5e2436a5c5a6664e19d2794ebb20f74842c71448253f3ce4e84e598c81bec9e5',
    '0854f7e4801592d50b2706fe2369c46b14ff8d4fc9f3d4598f85572d883dae6e',
    'a1c9c183ea5ca2f2dd35a7719ced2a1c28dc05c36cb846c226bfcb7e1279d5a5',
)
SNAPSHOTS = '96e0500ce1b9d96e4eb1a8adcbc33bc8fe60a7fbb1c92f09e80555f234e7e166'
IDENTITY = '81d919c20430f6c69a8f62345456b8185280f90d69c8a2f39bfe7591395dc5dd'
CATALOG = 'bb15c17e114097292d73f288243c4a140f897a314d2fc620ea1caa05cff01b3a'
RUNS = ('triplet-round1-20261222-plus', 'triplet-round2-production-20261222-plus',
        'triplet-round3-production-20261223-plus', 'triplet-round4-production-20261223-plus')
STAGE3 = 'similarity-stage3-20261223-plus'
CCD_SHA = '09a7334bfb0b56d05daa5352b46d8be9a70827afc80abeb0754c5840f07ee4f5'
INDEX_SHA = '3e5866f20711e07b41689a4ce8909908ab424c3eed5792d7f56872d651bc5ab3'


def check_file(path, digest):
    if path.is_symlink() or sha256_file(path) != digest:
        raise ValueError(f'APHCP_PIN_MISMATCH:{path}')


def key_for(row):
    v, s, p, q = (row[k] for k in KEY)
    if (v not in VERSIONS or not isinstance(s, str) or not s or s != s.strip()
            or type(p) not in (str, int) or type(q) not in (str, int)
            or not re.fullmatch('[1-9][0-9]{0,17}', str(p))
            or not re.fullmatch('0|[1-9][0-9]{0,17}', str(q))):
        raise ValueError('APHCP_INVALID_OBSERVATION_KEY')
    return v, s, int(p), int(q)


def raw_id(key):
    return 'aphcp_' + sha256_bytes(canonical_json_bytes(key))


def read_keys(path):
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream, delimiter='\t', strict=True)
        if tuple(next(rows, [])) != KEY:
            raise ValueError('EXPECTED_EXACT_FOUR_COLUMN_WORKLIST')
        for fields in rows:
            key = key_for(dict(zip(KEY, fields, strict=True)))
            if key in seen:
                raise ValueError('DUPLICATE_OBSERVATION')
            seen.add(key)
            yield key
    if not seen:
        raise ValueError('EMPTY_WORKLIST')


def readonly(path):
    con = sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro&immutable=1', uri=True)
    con.row_factory = sqlite3.Row
    con.execute('pragma temp_store=memory')
    return con


def restored(runs, name):
    if name in ('base', 'addition'):
        return runs / STAGE3 / 'cloud' / name / 'restored'
    i = ('first', 'second', 'third', 'fourth').index(name)
    return runs / RUNS[max(i, 1)] / ('cloud-' + name) / 'restored'


def archive_member_root():
    """Shared relative prefix in the restored archives and snapshot inventory."""
    prefix = Path(os.environ.get('APHCP_ARCHIVE_MEMBER_ROOT', 'datasets/APHCP/runs'))
    if not prefix.parts or prefix.anchor or '..' in prefix.parts:
        raise ValueError('APHCP_ARCHIVE_MEMBER_ROOT_MUST_BE_RELATIVE')
    return prefix


def source_index(runs):
    path = restored(runs, 'base') / archive_member_root() / 'similarity-stage1-20261223-zapi/identity.sqlite'
    check_file(path, IDENTITY)
    return readonly(path)


@contextmanager
def open_triplets(runs):
    if not __debug__ or not sys.dont_write_bytecode or not sys.flags.isolated:
        raise RuntimeError('RUN_NATIVE_READER_IN_FRESH_PYTHON_WITH_-BI')
    pins = runs / 'aphcp-handoff-20261224-zapi/snapshots.json'
    check_file(pins, SNAPSHOTS)
    sources = json.loads(pins.read_bytes())['snapshots']['fourth']['files']
    names = ('first', 'second', 'third', 'fourth')
    member_root = archive_member_root()
    a, b, c, d = [restored(runs, n) / member_root / run / 'release' for n, run in zip(names, RUNS)]
    scripts = d / 'code/scripts'
    prefix = (member_root / RUNS[-1] / 'release/code/scripts').as_posix() + '/'
    inventory = {k[len(prefix):]: v for k, v in sources.items() if k.startswith(prefix)}
    if not inventory or set(inventory) != {f.name for f in scripts.iterdir()}:
        raise ValueError('NATIVE_SCRIPT_INVENTORY_CHANGED')
    for filename, (pin, _) in inventory.items():
        if Path(filename).stem in sys.modules:
            raise RuntimeError('EXPECTED_CLEAN_INTERPRETER:' + filename)
        check_file(scripts / filename, pin)
    sys.path.insert(0, str(scripts))
    try:
        from aphcp_expansion import Expansion
        with closing(Expansion(d, CATALOG, first=a, second=b, third=c, cache=3)) as lib:
            if tuple(lib.versions) != VERSIONS:
                raise ValueError('APHCP_EDITION_MISMATCH')
            yield lib
    finally:
        sys.path.remove(str(scripts))


def make_index(runs, output):
    """Freeze every observation including those that cannot yet be converted."""
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'observations.sqlite'
    with closing(source_index(runs)) as src, closing(sqlite3.connect(path)) as db:
        db.execute('pragma temp_store=memory')
        db.execute('''create table observation(
            version text not null, sid text not null, pid integer not null, qualified_no integer not null,
            raw_sample_id text unique not null, scope text not null, batch text, trial integer,
            hid integer, cid integer, mid integer, layer text, role text, chem text, flags integer,
            measured integer, restriction text, state text, ikey text, nchain integer,
            holo_pdb text, apo_pdb text, holo_sha text, apo_sha text, holo_revision text, apo_revision text,
            known_history integer, primary key(version,sid,pid,qualified_no))''')
        db.execute('create index by_site on observation(sid)')
        db.execute('create index by_batch on observation(batch,trial)')
        known = {r[0] for r in src.execute('select distinct sid from history')}
        rows = src.execute('''select o.version,o.sid,o.pid,o.qualified_no,o.batch,o.trial,
            o.hid,o.cid,o.mid,o.layer,o.role,o.chem,o.flags,o.measured,o.restriction,o.state,o.ikey,o.nchain,
            h.pdb,a.pdb,lower(h.sha),lower(a.sha),h.revision,a.revision
            from obs o join experiment h on h.eid=o.he join experiment a on a.eid=o.a_eid
            order by o.batch,o.trial''')
        def records():
            for row in rows:
                key = key_for(row)
                if (row['measured'], row['restriction']) != (
                        (0, 'register_limited') if row['flags'] & 255 else (1, None)):
                    raise ValueError('OBSERVATION_RESTRICTION_MISMATCH')
                yield (*key, raw_id(key), SCOPE, *row[4:], int(key[1] in known))
        db.executemany('insert into observation values(' + ','.join('?' * 27) + ')', records())
        db.commit()
        counts = db.execute('''select count(*),count(distinct sid),count(distinct pid),
            sum(measured),sum(role='REVIEW'),count(distinct batch) from observation''').fetchone()
        if counts != (349142, 133289, 315326, 345849, 328846, 51):
            raise ValueError(f'INCOMPLETE_APHCP_OBSERVATIONS:{counts}')
        summary = dict(zip(('observations', 'sites', 'pairs', 'measured', 'review', 'batches'), counts))
        summary['by_layer'] = db.execute('''select layer,count(*),sum(measured),sum(known_history)
            from observation group by layer order by layer''').fetchall()
    return dict(summary, release=RELEASE, identity_sha256=IDENTITY, snapshots_sha256=SNAPSHOTS,
                index_sha256=sha256_file(path), scope=SCOPE, training_authorized=False)


def open_index(folder):
    meta = json.loads((folder / 'inventory.json').read_bytes())
    if (meta['release'], meta['identity_sha256'], meta['snapshots_sha256']) != (RELEASE, IDENTITY, SNAPSHOTS):
        raise ValueError('UNEXPECTED_INDEX_SOURCES')
    path = folder / 'observations.sqlite'
    if meta['index_sha256'] != INDEX_SHA:
        raise ValueError('UNEXPECTED_OBSERVATION_INDEX')
    check_file(path, meta['index_sha256'])
    return readonly(path)


def observation(db, key):
    row = db.execute('select * from observation where version=? and sid=? and pid=? and qualified_no=?',
                     key).fetchone()
    if row is None or key_for(row) != key or row['raw_sample_id'] != raw_id(key):
        raise ValueError('UNKNOWN_OR_INCONSISTENT_OBSERVATION')
    return dict(row)


def extract_dictionary(db, archive, output):
    """Extract only requested component blocks, preserving the pinned CCD bytes."""
    check_file(archive, CCD_SHA)
    wanted = {r[0][4:] for r in db.execute("select distinct chem from observation where chem like 'ccd:%'")}
    if not wanted or any(not re.fullmatch('[A-Z0-9]{1,8}', k) for k in wanted):
        raise ValueError('INVALID_CCD_COMPONENT_KEY')
    output.mkdir(parents=True, exist_ok=False)
    digests = {}
    def emit(code, lines):
        if code in wanted:
            payload = b''.join(lines)
            with (output / (code + '.cif')).open('xb') as f:
                f.write(payload)
            digests[code] = sha256_bytes(payload)
    with gzip.open(archive, 'rb') as stream:
        code, lines = None, []
        for line in stream:
            if line.startswith(b'data_'):
                emit(code, lines)
                code, lines = line[5:].strip().decode('ascii'), []
            if code in wanted:
                lines.append(line)
        emit(code, lines)
    receipt = dict(archive_sha256=CCD_SHA, index_sha256=INDEX_SHA, blocks=digests,
                   missing=sorted(wanted - digests.keys()))
    with (output / 'blocks.json').open('xb') as f:
        f.write(canonical_json_bytes(receipt))
    return len(digests), receipt['missing'], sha256_file(output / 'blocks.json')
