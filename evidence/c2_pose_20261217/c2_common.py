"""Isolated C2 research overlay, frozen C1 dependencies, no launcher."""
from pathlib import Path
import os, tempfile
HERE=Path(__file__).resolve().parent
JOB=HERE.name
BASE=Path('/data/exp/users/wuzheyu')
OUT=BASE/'outputs/evaluations'/JOB
DEST=BASE/'datasets/cache/pretrain_38598_pending_v1/research'/JOB
assert JOB=='c2_pose_20261217' and (OUT/'tmp').is_dir()
tempfile.tempdir=str(OUT/'tmp')
import c1loss as L
from c1core import db,torch,sm,rt,k20,context,start,CASES,commit,read,sha,frozen,NS
from functools import lru_cache
require=db.require
assert L.P==HERE.parent/'c1_arch80_20261217'
for n,h in {
    'core':'aa77460e313bd587b8d10a69804954b05f20c0910e9dbe37e4c49e5b3a8bd147',
    'loss':'636f40b9cc13c9ca02b9f5b8790f0bdc6a4b38f9fd5ebb66a48a574b400e9f7e',
    'bank':'17ef725854e88176e553189ffe0ba80729ccf631f1627ab268347630ac4df47d',
    'model':'79d2137bb68d710326a4cbd231dae5f5712e56cd1c879f5e1a30e09ab0ebc870',
    'paths':'6f3e1c3db2e844c2dace77d98c0e589c8e26318155703fadd4282593fa200f7c',
    'schedule':'b61628fdbe02cd1fedc7bc45627a723b7e41b74602b574d880b3a448ce52e97d',
}.items():
    assert sha(L.P/f'c1{n}.py')==h,n

@lru_cache(None)
def plan():
    a=L.plan()
    denied=L.D/'excluded.jsonl'
    assert sha(denied)=='f513e939c66902cf617f3af224115dbd941d4f6be7e9187882e313927a6ac7ee'
    import json
    bad={json.loads(r)['uid'] for r in denied.read_bytes().splitlines()}
    cases=read(L.D/'inputs.json')
    assert len(bad)==190 and len(cases)==6
    assert not bad.intersection(item['entry']['sample_uid'] for item in cases.values())
    return a

def code():
    return {p.name:sha(p) for p in sorted(HERE.glob('c2_*.py'))}
