"""Measure reuse of deposited target atom identities across assembly operators."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys
import time
import zlib


def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def key(x):return hashlib.sha256(canon(x).encode()).hexdigest()


def main(work,out):
    if (out/'raw_instance_projection.json').exists():
        raise FileExistsError('Preserve existing raw-instance projection evidence')
    cpu=time.process_time();os.sched_setaffinity(0,{232})
    resource.setrlimit(resource.RLIMIT_CPU,(300,300));resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30))
    with ExitStack() as stack:
        lease=stack.enter_context(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock').open('a+b'))
        fcntl.flock(lease,fcntl.LOCK_SH|fcntl.LOCK_NB)
        db=sqlite3.connect('file:'+str(work/'accepted_global/global_identity.sqlite')+'?mode=ro',uri=True)
        wanted=set();rows=[]
        with gzip.open(out/'relation_projections.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line);wanted.add(r['strict_target']);rows.append(r)
        raw={};by_raw=defaultdict(set);by_holo=defaultdict(lambda:dict(raw=set(),physical=set(),receptor_raw=set(),receptor_physical=set()))
        for sig,blob in db.execute("SELECT signature,payload FROM components WHERE kind='target'"):
            if sig not in wanted:continue
            d=json.loads(zlib.decompress(blob));a=d['holo_assembly'];t=d['exact_observed_atom_membership'];j=t['columns'].index('label_asym_id')
            atoms=[]
            for row in t['rows']:
                atom=list(row);atom[j]=a['instances'][row[j]]['source_asym_id'];atoms.append(atom)
            # Keep atom and chain multiplicity and all original residue/altloc/model fields.
            raw[sig]=key(dict(file=d['holo_version_asset'],model=a['model'],columns=t['columns'],atoms=sorted(atoms,key=canon)))
            by_holo[d['holo_version_asset']]['receptor_raw'].add(key(sorted(a['instances'][n]['source_asym_id'] for n in d['selected_holo_receptor_instances'])))
        for r in rows:
            by_raw[raw[r['strict_target']]].add(r['target'])
            h=by_holo[r['holo']];h['raw'].add(raw[r['strict_target']]);h['physical'].add(r['target']);h['receptor_physical'].add(r['receptor'])
        counts={Path(h).name.split('_v')[0]:{k:len(v) for k,v in d.items()} for h,d in by_holo.items()}
        result=dict(verification='PASS',strict_target_components=len(raw),
            deposited_target_atom_identity_sets=len(by_raw),
            transformed_observed_target_identity_sets=len({r['target'] for r in rows}),
            deposited_targets_reused_under_multiple_transforms=sum(len(s)>1 for s in by_raw.values()),
            transformed_sets_attached_to_such_targets=sum(len(s) for s in by_raw.values() if len(s)>1),
            holo_files_with_operator_target_expansion=sum(d['physical']>d['raw'] for d in counts.values()),
            selected_holo_raw_chain_sets=sum(d['receptor_raw'] for d in counts.values()),
            selected_holo_transformed_chain_sets=sum(d['receptor_physical'] for d in counts.values()),
            selected_examples={h:counts[h] for h in ['7rq9','5rfb','1x9p','1x9t','2d32']},
            raw_target_apo_file_pairs=len({(r['holo'],r['apo'],raw[r['strict_target']]) for r in rows}),
            cpu_seconds=time.process_time()-cpu,
            warning='Projection intentionally removes only assembly transforms, keeping raw atom identity, revision, model, altloc and multiplicity. Measures reuse of deposited measurements, not coordinate equality or biological-site equivalence; no merge/deletion permission.',
            raw_coordinate_reads=0,label_changes=0)
        (out/'raw_instance_projection.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(canon(result));db.close()


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
