#!/usr/bin/env python3
"""Full exported-pair conversion/admission/PT census using production builders.

Scientific exclusions remain explicit. Partial PT roots are never published as
complete; their per-sample artifacts and build report remain available to repair.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def census(converted, excluded, pt_failures):
    problems=[]
    for r in converted:
        if r['status']=='FAILED':
            problems.append(dict(stage='conversion',sample=r['target_pdb_id'],reason=r['error']))
    for r in excluded:
        problems.append(dict(stage='aidocking_admission',sample=r.get('raw_sample_id',''),
            reason=r.get('reason',r.get('reason_code','UNSPECIFIED')),detail=r))
    for r in pt_failures:
        problems.append(dict(stage='pt',sample=r.get('raw_sample_id') or Path(r.get('sample_dir','')).name,
            reason=r.get('reason','UNSPECIFIED')))
    return problems


def build_or_reuse_pt(builder, *, resume, **kwargs):
    published=kwargs['output_root']/'root_manifest.json'
    if not published.exists():return builder(**kwargs)
    if not resume:raise FileExistsError('PT_ALREADY_PUBLISHED')
    from multiflowdock.data_v2_candidate.identity import sha256_file
    old=json.loads(published.read_text(encoding='utf-8'))
    source=json.loads((kwargs['aidocking_root']/'root_manifest.json').read_text(encoding='utf-8'))
    if old['aidocking_root_build_uid']!=source['root_build_uid'] or old['esm_model_sha256']!=sha256_file(kwargs['esm_model_path']):
        raise ValueError('PUBLISHED_PT_SOURCE_OR_ESM_CHANGED')
    if old['profile']!='generator_training' or old['n_published']!=source['n_published']:
        raise ValueError('PUBLISHED_PT_PROFILE_OR_COUNT_CHANGED')
    print('[PT_REUSE] published root; full verification follows',flush=True)


def run(args):
    from multiflowdock.data_v2.production_workspace import prepare_production_workspace, load_production_workspace_manifest
    from multiflowdock.data_v2.aidocking import build_aidocking_v2_root, verify_aidocking_v2_root
    from multiflowdock.data_v2.contracts import BuildProfile

    name=f'{args.dataset}_{args.stamp}'
    workspace=args.base/'datasets/aigen_doocking'/name
    cache=args.base/'datasets/cache'/name
    resume=getattr(args,'resume',False)
    if (cache.exists() or workspace.exists()) and not resume:
        raise FileExistsError('EXISTING_RUN_USE_RESUME; existing data retained')
    cache.mkdir(parents=True,exist_ok=resume)
    prepared=cache/'prepared'
    command=[sys.executable,str(REPO/'tools/prepare_exported_apo_pairs.py'),
        '--samples',str(args.samples),'--output-dir',str(prepared)]
    summary={'dataset':args.dataset,'source_samples':str(args.samples),'status':'RUNNING'}
    errors=[];problems=[]
    try:
        if not (resume and (prepared/'results.jsonl').is_file()):
            result=subprocess.run(command,check=False)
            if result.returncode not in (0,2):raise RuntimeError(f'CONVERSION_PROCESS_FAILED:{result.returncode}')
        converted=read_rows(prepared/'results.jsonl')
        source_rows=read_rows(args.samples)
        expected=len(source_rows)
        if len(converted)!=expected or {r['target_pdb_id'] for r in converted}!={r['target_pdb_id'] for r in source_rows}:
            raise RuntimeError('CONVERSION_INCOMPLETE_OR_SOURCE_CHANGED')
        for r in converted:
            if r['status']!='FAILED':
                source=next(s for s in source_rows if s['target_pdb_id']==r['target_pdb_id'])
                if Path(r['source_sample']).resolve()!=Path(source['sample_dir']).resolve():
                    raise ValueError('RESUME_SOURCE_SAMPLE_CHANGED')
        summary.update(source_n=expected,converted_n=sum(r['status']!='FAILED' for r in converted))
        problems=census(converted,[],[])
        if not summary['converted_n']:raise RuntimeError('NO_CONVERTED_SAMPLES')
        if not (resume and workspace.exists()):
            prepare_production_workspace(raw_root=prepared/'samples',dataset_root=workspace,
                dataset=args.dataset,release=args.stamp,
                dataset_adapter_modules=['multiflowdock.data_v2.experimental_pairs'],
                workers=args.workers,progress_every=20)
        meta=load_production_workspace_manifest(workspace)
        excluded=read_rows(workspace/meta['exclusions_manifest'])
        problems=census(converted,excluded,[])
        selection=workspace/meta['selection_manifest']
        summary['admission_excluded_n']=len(excluded)
        aidocking=workspace/'aidocking_v2'
        report=build_aidocking_v2_root(raw_root=prepared/'samples',output_root=aidocking,
            dataset=args.dataset,release=args.stamp,fixed_sample_manifest=selection,
            dataset_adapter_modules=['multiflowdock.data_v2.experimental_pairs'],
            workers=args.workers,progress_every=20,recover_incomplete=resume)
        summary['aidocking_n']=report['n_published']
        verify_aidocking_v2_root(aidocking)
        from multiflowdock.data_v2.pt_builder import build_pt_v2_root
        pt=cache/'pt_v2'
        try:
            build_or_reuse_pt(build_pt_v2_root,resume=resume,aidocking_root=aidocking,output_root=pt,
                profile=BuildProfile.GENERATOR_TRAINING,esm_model_path=args.esm_model,
                esm_device='cuda:0',pt_worker_devices=tuple(getattr(args,'pt_devices',None) or ['cuda:0']),
                pt_workers_per_device=getattr(args,'pt_workers_per_device',1),
                pt_sample_timeout_sec=getattr(args,'pt_timeout',900),progress_every=10,
                recover_incomplete=resume)
        except RuntimeError as exc:
            # The production builder exhausts sample jobs before reporting
            # sample failures. Only that documented terminal failure is a census.
            if not str(exc).startswith('PT_V2_BUILD_FAILED'):raise
            report_path=pt/'build_report.json'
            if not report_path.is_file():raise
            report=json.loads(report_path.read_text(encoding='utf-8'))
            if not report.get('failures'):raise
            problems=census(converted,excluded,report['failures'])
            summary.update(pt_built_n=report['n_published'],pt_failed_n=report['n_failed'],
                status='COMPLETE_WITH_PT_FAILURES_ROOT_UNPUBLISHED')
        else:
            from scripts.build_coflowdock_data_v2 import _verify_pt_root
            audit=cache/('scientific_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            verified=_verify_pt_root(pt,BuildProfile.GENERATOR_TRAINING,workers=args.workers,
                scientific_output=str(audit))
            summary.update(pt_built_n=summary['aidocking_n'],pt_failed_n=0,verification=verified,
                status='COMPLETE_WITH_EXCLUSIONS' if problems else 'PASS')
    except Exception as exc:
        errors.append(f'{type(exc).__name__}:{exc}')
        summary['status']='PIPELINE_ERROR'
        # Preserve detailed stage failure evidence even when root publication fails.
        p=workspace/'aidocking_v2/build_report.json'
        if p.is_file():
            for r in json.loads(p.read_text()).get('failures',[]):
                problems.append(dict(stage='aidocking_build',sample=r.get('raw_sample_id',''),
                    reason=r.get('reason','UNSPECIFIED')))
    summary.update(errors=errors,problem_n=len(problems),
        problem_counts=dict(Counter(f'{r["stage"]}:{r["reason"]}' for r in problems)),
        cache_root=str(cache),aidocking_workspace=str(workspace))
    (cache/'problems.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in problems),encoding='utf-8')
    (cache/'full_build_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('[FULL_DATASET_SUMMARY]',json.dumps(summary,ensure_ascii=False),flush=True)
    return 1 if errors else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('/home/dataset-local/data_local/wuzheyu'))
    p.add_argument('--samples',type=Path,required=True)
    p.add_argument('--dataset',choices=['pdbbind_experimental_apo','posebusters_experimental_apo'],required=True)
    p.add_argument('--esm-model',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--pt-device',action='append',dest='pt_devices')
    p.add_argument('--pt-workers-per-device',type=int,default=1)
    p.add_argument('--pt-timeout',type=int,default=900)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stamp',default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    a=p.parse_args()
    if not a.stamp or any(c not in '0123456789_' for c in a.stamp):p.error('invalid stamp')
    if not 1<=a.workers<=24:p.error('workers must be 1..24')
    if not 1<=a.pt_workers_per_device<=8 or a.pt_timeout<60:p.error('invalid PT worker/timeout settings (workers per device: 1..8)')
    if not a.samples.is_file() or not a.esm_model.is_file():p.error('missing samples or ESM')
    return run(a)


if __name__=='__main__':raise SystemExit(main())
