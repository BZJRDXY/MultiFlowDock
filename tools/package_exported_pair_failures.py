#!/usr/bin/env python3
"""Read-only, failure-only structure handoff. No PT tensors or ESM weights."""
import argparse
from collections import Counter
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import tarfile


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def collect(base, stamp):
    base=Path(base).resolve()
    files=set(); missing=[]; cases=[]
    def include(path, required=True):
        path=Path(path).resolve()
        if not path.is_relative_to(base):
            raise ValueError(f'Outside dataset workspace: {path}')
        if path.is_file():files.add(path)
        elif required:missing.append(str(path))
    pdb_ids=set()
    for dataset in ('pdbbind_experimental_apo','posebusters_experimental_apo'):
        cache=base/'datasets/cache'/f'{dataset}_{stamp}'
        workspace=base/'datasets/aigen_doocking'/f'{dataset}_{stamp}'
        summary=json.loads((cache/'full_build_summary.json').read_text(encoding='utf-8'))
        problems=rows(cache/'problems.jsonl')
        sources={r['target_pdb_id']:r for r in rows(Path(summary['source_samples']))}
        for name in ('full_build_summary.json','problems.jsonl','prepared/results.jsonl','pt_v2/build_report.json'):
            include(cache/name)
        include(Path(summary['source_samples']))
        for name in ('production_workspace_manifest.json','production_samples.jsonl','excluded_samples.jsonl'):
            include(workspace/name,required=False)
        for problem in problems:
            target=problem['sample']
            if target not in sources or not re.fullmatch(r'[A-Za-z0-9_-]+',target):
                raise ValueError(f'Cannot resolve failure to exported structure: {dataset}:{target}')
            case=dict(dataset=dataset,target=target,stage=problem['stage'],reason=problem['reason'])
            cases.append(case)
            prepared=cache/'prepared/samples'/target
            for name in ('apo.pdb','holo.pdb','ligand.sdf','conversion.json'):
                include(prepared/name)
            source=Path(sources[target]['sample_dir'])
            for name in ('apo_protein.cif','holo_protein.cif','holo_ligand.sdf','pair.json'):
                include(source/name)
            if dataset.startswith('pdbbind'):pdb_ids.add(target.lower())
        # Include small source manifests, not the successful structure payloads.
        for path in (workspace/'aidocking_v2').glob('*.json'):include(path)
    # One directory traversal, only ligand files for failed PDBbind targets.
    raw=base/'datasets/raw/PDBbind_v2020'
    raw_found=set()
    if raw.is_dir():
        for folder, _, names in os.walk(raw):
            for name in names:
                match=re.fullmatch(r'([A-Za-z0-9]{4})_ligand\.(sdf|mol2)',name,re.I)
                if match and match[1].lower() in pdb_ids:
                    include(Path(folder)/name);raw_found.add(match[1].lower())
    return files, dict(cases=cases,case_n=len({(r['dataset'],r['target']) for r in cases}),
        counts=dict(Counter((r['dataset']+':'+r['stage']) for r in cases)),
        missing_files=missing,raw_ligand_not_found=sorted(pdb_ids-raw_found),
        note='Read-only failure evidence; successful PT tensors and source structures are unchanged.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('/home/dataset-local/data_local/wuzheyu'))
    p.add_argument('--stamp',required=True)
    a=p.parse_args()
    if not re.fullmatch(r'[0-9_]+',a.stamp):p.error('invalid stamp')
    base=a.base.resolve()
    files,report=collect(base,a.stamp)
    output=base/'outputs';output.mkdir(exist_ok=True)
    path=output/f'exported_pair_failures_{a.stamp}_{datetime.now():%Y%m%d_%H%M%S_%f}.tar.gz'
    data=(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode()
    with tarfile.open(path,'x:gz') as archive:
        info=tarfile.TarInfo('handoff_summary.json');info.size=len(data)
        archive.addfile(info,io.BytesIO(data))
        for source in sorted(files):
            archive.add(source,arcname=source.relative_to(base).as_posix(),recursive=False)
    print('[CASES]',report['case_n'])
    print('[COUNTS]',json.dumps(report['counts']))
    print('[MISSING_FILES]',len(report['missing_files']))
    print('[RAW_LIGAND_NOT_FOUND]',report['raw_ligand_not_found'])
    print('[SIZE_MIB]',round(path.stat().st_size/1024**2,2))
    print('[SEND_ME]',path)


if __name__=='__main__':main()
