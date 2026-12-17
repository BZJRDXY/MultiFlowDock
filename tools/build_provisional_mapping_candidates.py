"""Build a separate heuristic PT subset from existing direct-map diagnostics.

No production installation, ligand-instance selection, NN/ESM/seed generation,
exact-symmetry certification or per-case source investigation. Every candidate
keeps its uncertainty and original source identity in TARGET provenance.
"""
from __future__ import annotations
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multiflowdock.coflowdock.assembly_mapping import PROVISIONAL_PROTOCOL


def select_candidate(diagnostic, min_sequence_identity=.95):
    candidates=[c for c in diagnostic['candidates'] if all(
        s['identity']>=min_sequence_identity and s['coverage']>=.8
        for s in c['chain_sequence_statistics'].values())]
    if not candidates:raise ValueError('NO_SEQUENCE_COMPATIBLE_CANDIDATE')
    best=min(c['direct_fixed_rmsd_a'] for c in candidates)
    near=[c for c in candidates if c['direct_fixed_rmsd_a']<=best+.05]
    # A stable representative among near-low-residual proposals, NOT a claim
    # that the selected correspondence or physical ligand site is unique.
    chosen=min(near,key=lambda c:tuple(sorted(c['chain_map'].items())))
    minimum_identity=min(s['identity'] for s in chosen['chain_sequence_statistics'].values())
    minimum_coverage=min(s['coverage'] for s in chosen['chain_sequence_statistics'].values())
    evidence=dict(protocol=PROVISIONAL_PROTOCOL,status='HEURISTIC_PROVISIONAL_CANDIDATE',
        changed=True,biological_correspondence_unique=False,quality='PROVISIONAL',
        source_review_performed=False,exact_equivalence_established=False,
        original_review_reason=diagnostic['original_status'],
        representative_policy='lexical chain-map order within best direct CA RMSD + 0.05A available proposals',
        selected_chain_map=chosen['chain_map'],selected_direct_fixed_RMSD_A=chosen['direct_fixed_rmsd_a'],
        best_available_direct_fixed_RMSD_A=best,baseline_common_RMSD_A=diagnostic['baseline_common_rmsd_a'],
        available_candidate_n=len(candidates),near_candidate_n=len(near),
        available_chain_maps=[dict(chain_map=c['chain_map'],fixed_RMSD_A=c['direct_fixed_rmsd_a']) for c in candidates],
        original_search_complete=diagnostic['original_search_complete'],
        no_ligand_or_pocket_selection=True,one_shared_proper_transform=True,
        missing_reference_policy='unpaired/unknown positions remain invalid; no coordinates completed',
        old_baseline_residue_loss_n=chosen['old_baseline_residue_loss_n'],
        recovered_extra_n=chosen['recovered_extra_n'],
        sequence_gate=dict(min_identity=min_sequence_identity,min_coverage=.8),
        minimum_chain_identity=minimum_identity,minimum_chain_coverage=minimum_coverage,
        chain_sequence_statistics=chosen['chain_sequence_statistics'],
        sequence_confidence_tier='GE95' if minimum_identity>=.95 else 'GE90_LT95' if minimum_identity>=.9 else 'GE80_LT90',
        low_sequence_confidence=minimum_identity<.95)
    return chosen,evidence


def worker(job):
    import torch
    torch.set_num_threads(1)
    os.sched_setaffinity(0,{job['cpu']})
    from multiflowdock.coflowdock.apo2mol import read_residue_atom_table
    from multiflowdock.data_v2.mapping_target_repair import rebuild_one
    from multiflowdock.data_v2_candidate.identity import sha256_file
    started=time.process_time();output=Path(job['output']);diagnostic=json.loads(Path(job['diagnostic']).read_text())
    name=diagnostic['id'];receipt=output/'receipts'/f'{name}.json'
    try:
        chosen,evidence=select_candidate(diagnostic,job['min_identity'])
        source=Path(diagnostic['source']);root=Path(diagnostic['root'])
        old_manifest=root/'samples'/name/'artifact_manifest.json';old_sha=sha256_file(old_manifest)
        if receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous['status']=='PROVISIONAL_CANDIDATE_VALIDATED_NOT_INSTALLED':
                if previous['UID']!=diagnostic['UID'] or previous['old_manifest_SHA256']!=old_sha:
                    raise ValueError('REUSED_PROVISIONAL_SOURCE_CHANGED')
                return dict(previous,reused=True,CPU_seconds=time.process_time()-started)
            raise ValueError('FAILED_CASE_REQUIRES_EXPLICIT_NEW_OUTPUT_NOT_OVERWRITE')
        graph=torch.load(root/'samples'/name/'input/graph.pt',map_location='cpu',weights_only=True)
        apo=read_residue_atom_table(source/'input/apo.pdb');holo=read_residue_atom_table(source/'target/holo.pdb')
        mapping={tuple(a):tuple(h) for a,h in chosen['mapping_pairs']}
        unknown=[a for a,h in mapping.items() if apo[a]['resname']=='UNK' or holo[h]['resname']=='UNK']
        mapping={a:h for a,h in mapping.items() if a not in unknown}
        evidence['unknown_residue_pairs_masked_n']=len(unknown)
        evidence['known_ligand_chemistry_caveat']=('DEFERRED_BOND_ORDER_RISK_NOT_REPAIRED' if name=='2xys' else 'NO_NEW_CHEMISTRY_REVIEW')
        meta=dict(schema='coflow_mapping_sidecar_v0.5_injective',mapping_method='explicit_provisional_direct_assembly_candidate_v1',
            n_graph_res=len(graph['prot_res_ids']),n_mapped_res=len(mapping),n_exact_res=sum(a==h for a,h in mapping.items()),
            common_res_ratio=len(mapping)/max(1,len(graph['prot_res_ids'])),chain_map=chosen['chain_map'],
            chain_scores={a:dict(method='direct_sequence_provisional',mapped_pairs=sum(k[0]==a for k in mapping),
                identity=s['identity'],coverage=s['coverage']) for a,s in chosen['chain_sequence_statistics'].items()},
            mapping_duplicate_target_res=0,mapping_is_injective=True,assembly_mapping=evidence)
        stage=output/'staged'/name
        with (output/'logs'/f'{name}.log').open('x') as log,redirect_stdout(log),redirect_stderr(log):
            result=rebuild_one(old_root=root,source_dir=source,raw_id=name,stage_root=stage,
                expected_old_manifest_sha=old_sha,provisional_mapping=(mapping,meta))
        if result['UID']!=diagnostic['UID'] or torch.cuda.is_initialized():
            raise ValueError('CANDIDATE_IDENTITY_OR_CPU_ONLY_CONTRACT_FAILED')
        result.update(provisional=True,source_diagnostic=job['diagnostic'],CPU_seconds=time.process_time()-started,
            known_ligand_chemistry_caveat=evidence['known_ligand_chemistry_caveat'],reused=False)
    except Exception as error:
        result=dict(id=name,UID=diagnostic['UID'],status='PROVISIONAL_BUILD_FAILED_RETAINED',
            error=f'{type(error).__name__}:{error}',CPU_seconds=time.process_time()-started,
            original_cache_modified=False,NN_calls=0,GPU_used=False)
    if not receipt.exists():
        with receipt.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cpus',type=int,nargs='+',required=True)
    p.add_argument('--case',action='append')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--min-identity',type=float,choices=[.95,.8],default=.95)
    p.add_argument('--failed-batch',type=Path,
                   help='Only the original first-pass sequence-gate failures; mandatory for the one relaxed pass')
    args=p.parse_args();output=args.output.resolve()
    output.relative_to(Path('/data/exp/users/wuzheyu/datasets/cache'))
    if output.exists() and not args.resume:raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    for folder in ['receipts','logs','staged']:(output/folder).mkdir(exist_ok=True)
    source=json.loads((args.previous_workspace/'unresolved_population_source_receipt.json').read_text())
    installed=json.loads((args.previous_workspace/'batch16_installation_completion_receipt.json').read_text())
    protected={x['UID'] for x in source['repaired']}|{x['UID'] for x in installed['repairs']}
    population=[r for r in source['unresolved'] if r['status']=='AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED']
    assert len(population)==196 and not protected&{r['UID'] for r in population}
    if args.min_identity==.8:
        if args.failed_batch is None:raise ValueError('RELAXED_PASS_REQUIRES_PRIOR_SEQUENCE_GATE_FAILURES')
        failed=[json.loads(p.read_text()) for p in (args.failed_batch/'receipts').glob('*.json')]
        wanted={r['UID'] for r in failed if r['status']=='PROVISIONAL_BUILD_FAILED_RETAINED' and
                r.get('error')=='ValueError:NO_SEQUENCE_COMPATIBLE_CANDIDATE'}
        if len(wanted)!=49:raise ValueError('EXPECTED_ORIGINAL49_SEQUENCE_GATE_FAILURES')
        population=[r for r in population if r['UID'] in wanted]
        if len(population)!=49:raise ValueError('RELAXED_POPULATION_OUTSIDE_ORIGINAL196')
    elif args.failed_batch is not None:raise ValueError('FAILED_BATCH_ONLY_FOR_EXPLICIT_RELAXED_PASS')
    if args.case:
        population=[r for r in population if r['id'] in args.case]
        if set(args.case)!={r['id'] for r in population}:raise ValueError('CASE_OUTSIDE_ORIGINAL196')
    jobs=[];roots=set()
    for i,row in enumerate(population):
        path=args.previous_workspace/'all227_direct'/(row['id']+'.json');d=json.loads(path.read_text())
        if d['UID']!=row['UID']:raise ValueError('DIAGNOSTIC_UID_MISMATCH')
        roots.add(Path(d['root']))
        jobs.append(dict(diagnostic=str(path),output=str(output),cpu=args.cpus[i%len(args.cpus)],min_identity=args.min_identity))
    started=time.monotonic();results=[]
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),
                          *[(r.parent/'mapping_repair_20261111.lock',fcntl.LOCK_SH) for r in sorted(roots)],
                          (output/'candidate_writer.lock',fcntl.LOCK_EX)]:
            fd=stack.enter_context(path.open('a'));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        before={str(r):hashlib.sha256((r/'root_manifest.json').read_bytes()).hexdigest() for r in roots}
        with ProcessPoolExecutor(max_workers=len(args.cpus)) as pool:
            future=[pool.submit(worker,j) for j in jobs]
            for f in as_completed(future):
                result=f.result();results.append(result)
                print(json.dumps({k:result[k] for k in ['id','status','CPU_seconds']}|{'completed':len(results),'total':len(jobs)}),flush=True)
        for root,sha in before.items():
            if hashlib.sha256((Path(root)/'root_manifest.json').read_bytes()).hexdigest()!=sha:
                raise ValueError('LIVE_ROOT_CHANGED_DURING_SHARED_READ')
    good=[r for r in results if r['status']=='PROVISIONAL_CANDIDATE_VALIDATED_NOT_INSTALLED']
    summary=dict(status='PROVISIONAL_BATCH_COMPLETE_NOT_INSTALLED',attempted_n=len(results),
        validated_n=len(good),failure_n=len(results)-len(good),quality='HEURISTIC_PROVISIONAL',
        sources=[dict(root=r['stage_root'],
            index=0,sample_uid=r['UID'],raw_sample_id=r['id'],quality='HEURISTIC_PROVISIONAL',
            known_ligand_chemistry_caveat=r['known_ligand_chemistry_caveat']) for r in good],
        failures=[r for r in results if r not in good],wall_seconds=time.monotonic()-started,
        worker_CPU_seconds=sum(r['CPU_seconds'] for r in results),reused_n=sum(r.get('reused',False) for r in results),
        GPU_used=False,NN_calls=0,active_population_changed=False,formal_PT_changed=False,
        protected_repaired33_changed=False,root_manifest_sha256_unchanged=before)
    name='summary_'+str(time.time_ns())+'.json'
    with (output/name).open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps({k:summary[k] for k in ['status','attempted_n','validated_n','failure_n','wall_seconds']}|{'summary':str(output/name)}),flush=True)


if __name__=='__main__':main()
