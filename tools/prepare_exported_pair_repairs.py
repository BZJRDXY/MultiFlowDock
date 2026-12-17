#!/usr/bin/env python3
"""Prepare only failed PDBbind ligand repairs and timeout retries in a NEW root."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multiflowdock.data_v2.pdbbind_mol2_recovery import recover_from_mol2


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def prepare(base,source_stamp,stamp):
    cache=base/'datasets/cache'/f'pdbbind_experimental_apo_{source_stamp}'
    summary=json.loads((cache/'full_build_summary.json').read_text())
    sources={r['target_pdb_id']:r for r in rows(Path(summary['source_samples']))}
    problems=rows(cache/'problems.jsonl')
    selected=[r for r in problems if r['stage']=='aidocking_admission' or 'PT_V2_SAMPLE_TIMEOUT' in r['reason']]
    wanted={r['sample'] for r in selected if r['stage']=='aidocking_admission'}
    mol2s={k:[] for k in wanted}
    for folder,_,names in os.walk(base/'datasets/raw/PDBbind_v2020'):
        for name in names:
            if name.endswith('_ligand.mol2') and name[:-12] in wanted:
                mol2s[name[:-12]].append(Path(folder)/name)
    output=base/'datasets/cache'/f'pdbbind_repair_sources_{stamp}'
    output.mkdir(parents=True,exist_ok=False)
    ready=[];decisions=[]
    for problem in selected:
        target=problem['sample'];src=Path(sources[target]['sample_dir'])
        try:
            if not re.fullmatch(r'[A-Za-z0-9_-]+',target):raise ValueError('INVALID_TARGET')
            if problem['stage']=='aidocking_admission':
                candidates=mol2s[target]
                if len(candidates)!=1:raise ValueError(f'MOL2_SOURCE_NOT_UNIQUE:{len(candidates)}')
                sdf,provenance=recover_from_mol2(src/'holo_ligand.sdf',candidates[0])
            else:
                sdf=None;provenance=dict(method='unchanged_timeout_retry',source_sample=str(src))
            dest=output/'samples'/target;dest.mkdir(parents=True)
            for name in ('apo_protein.cif','holo_protein.cif','pair.json'):
                shutil.copy2(src/name,dest/name)
            if sdf is None:shutil.copy2(src/'holo_ligand.sdf',dest/'holo_ligand.sdf')
            else:(dest/'holo_ligand.sdf').write_text(sdf,encoding='utf-8')
            pair=json.loads((dest/'pair.json').read_text())
            pair['ligand_recovery']=provenance
            (dest/'pair.json').write_text(json.dumps(pair,indent=2)+'\n',encoding='utf-8')
            ready.append(dict(target_pdb_id=target,sample_dir=str(dest.resolve())))
            decisions.append(dict(target=target,status='PREPARED_FOR_STRICT_ADMISSION',**provenance))
        except Exception as exc:
            decisions.append(dict(target=target,status='UNRESOLVED',error=f'{type(exc).__name__}:{exc}'))
        print('[REPAIR]',target,decisions[-1]['status'],flush=True)
    for name,data in [('samples.jsonl',ready),('repair_results.jsonl',decisions)]:
        (output/name).write_text(''.join(json.dumps(r)+'\n' for r in data),encoding='utf-8')
    (output/'mapping_failures_unchanged.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in problems if r not in selected),encoding='utf-8')
    print('[REPAIR_PREPARED]',len(ready),'[UNRESOLVED]',len(selected)-len(ready),flush=True)
    return output/'samples.jsonl'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('/home/dataset-local/data_local/wuzheyu'))
    p.add_argument('--source-stamp',required=True);p.add_argument('--stamp',required=True)
    a=p.parse_args()
    if not all(re.fullmatch(r'[0-9_]+',s) for s in (a.source_stamp,a.stamp)):p.error('invalid stamp')
    listing=prepare(a.base.resolve(),a.source_stamp,a.stamp)
    print('[SAMPLES]',listing)


if __name__=='__main__':main()
