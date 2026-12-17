"""Whole published-PT multichain pocket geography, CPU-only and read-only.

Distance neighborhoods describe geometry, not PLIP/Probe, buried surface area,
binding affinity or demonstrated model performance. Original target/masks stay
unchanged; apo vs reference geometry is explicitly separated.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
from itertools import combinations
import json
from pathlib import Path
import resource
import time
import numpy as np
from scipy.spatial import cKDTree
from audit_allpt_case_patterns import load, worker_init, put

CUTOFFS=(3.5,4.,4.5,5.,8.)


def cutoff_key(x):return str(float(x))


def chain_neighborhood(points, residues, ligand):
    """No hydrogens, no alignment, no filled/missing reference coordinates."""
    if len(points)==0:
        return dict(min_ligand_distance_A=None,cutoffs={cutoff_key(c):dict(atoms=0,residues=0,ligand_atoms=0) for c in CUTOFFS})
    nearest=cKDTree(ligand).query(points)[0]
    nearest_to_chain=cKDTree(points).query(ligand)[0]
    return dict(min_ligand_distance_A=float(nearest.min()),
        cutoffs={cutoff_key(c):dict(atoms=int((nearest<=c).sum()),
            residues=int(len(np.unique(residues[nearest<=c]))),
            ligand_atoms=int((nearest_to_chain<=c).sum())) for c in CUTOFFS})


def angle_at_ligand(a,b,ligand_center):
    u=a-ligand_center;v=b-ligand_center;norm=np.linalg.norm(u)*np.linalg.norm(v)
    if norm<1e-12:return None
    return float(np.degrees(np.arccos(np.clip(u@v/norm,-1.,1.))))


def angle_view(angle):
    if angle is None:return 'DEGENERATE_CENTROID_GEOMETRY'
    if angle>=120:return 'OPPOSITE_SIDES_OF_LIGAND_CENTROID'
    if angle<=60:return 'SAME_SIDE_OF_LIGAND_CENTROID'
    return 'OBLIQUE_AROUND_LIGAND_CENTROID'


def verify_population(previous_inventory):
    """Refresh root metadata without rereading/copying the whole PT payload."""
    inv=json.loads(previous_inventory.read_text())
    expected={r['root']:(r['root_build_uid'],r['count']) for r in inv['roots']}
    observed={};uids=set();published=0;errors=[]
    for base in ['/data/exp/users/wuzheyu/datasets/cache','/data/fast2/users/wuzheyu/datasets/cache']:
        for directory,dirs,files in os.walk(base,followlinks=False):
            dirs[:]=sorted(d for d in dirs if d not in ('.staging','.quarantine','__pycache__','.git'))
            if 'root_manifest.json' not in files:continue
            try:m=json.loads((Path(directory)/'root_manifest.json').read_text())
            except Exception as error:errors.append(dict(path=directory,error=str(error)));continue
            if not str(m.get('contract_version','')).startswith('coflowdock-pt-v2'):continue
            dirs[:]=[];samples=m.get('samples',[])
            observed[directory]=(m.get('root_build_uid'),len(samples));published+=len(samples)
            uids.update(s['sample_uid'] for s in samples)
    expected_uids={r['sample_uid'] for r in inv['rows']}
    result=dict(root_count=len(observed),published_rows=published,unique_UIDs=len(uids),
        original_inventory=str(previous_inventory),metadata_unchanged=observed==expected,
        UID_set_unchanged=uids==expected_uids,manifest_errors=errors)
    if errors or not result['metadata_unchanged'] or not result['UID_set_unchanged']:
        raise ValueError('POPULATION_CHANGED_REQUIRES_REFRESH:'+json.dumps(result))
    return result


def audit(row):
    import torch
    started=time.process_time();out={k:row[k] for k in ('sample_uid','id','root','index','directory','family','actual_chain_n','n_res')}
    out.update(mapping_alert=row.get('_mapping_alert',False),symmetry_risk=row.get('_symmetry_risk',False),
               sequence_composition=row['_sequence_composition'])
    try:
        d=Path(row['directory']);g=load(d,'input/graph.pt');x=load(d,'input/protein_atom_input.pt')
        e=load(d,'target/protein_endpoint_target.pt');lig=load(d,'target/target_graph.pt');pr=load(d,'target/alignment_target_provenance.pt')
        manifest=json.loads((d/'artifact_manifest.json').read_text())
        if g['sample_uid']!=row['sample_uid'] or manifest['build_uid']!=row['source_build_uid']:
            raise ValueError('FROZEN_SAMPLE_IDENTITY_CHANGED')
        chains=np.array(g['prot_res_chain']);names=list(dict.fromkeys(chains));ri=x['prot_atom_res_index'].numpy()
        atom_chain=chains[ri];assert np.array_equal(atom_chain,np.array(x['prot_atom_chain']))
        heavy=x['prot_atom_is_heavy'].numpy().astype(bool)
        apo=x['prot_atom_pos_apo'].double().numpy();ref=e['target_prot_atom_pos_holo_aligned'].double().numpy()
        valid=e['target_prot_atom_valid'].numpy().astype(bool)&np.isfinite(ref).all(1)&heavy
        lp=lig['target_lig_atom_pos_holo_apo'].double().numpy();lv=lig['target_lig_atom_valid'].numpy().astype(bool)&np.isfinite(lp).all(1)
        if not valid.any() or not lv.any():raise ValueError('REFERENCE_UNAVAILABLE')
        ligand=lp[lv];lc=ligand.mean(0);lig_tree=cKDTree(ligand)
        nearest=np.full(len(ref),np.inf);nearest[valid]=lig_tree.query(ref[valid])[0]
        res_names=g['prot_res_ids'];mapped=pr['target_mapped_holo_res_keys']
        profiles={};chain_masks={};ligand_contacts4={};target_regions={};apo_regions={};holo_chain_names={}
        for c in names:
            res_idx=np.where(chains==c)[0];input_heavy=(atom_chain==c)&heavy
            good=(atom_chain==c)&valid;chain_masks[c]=good
            profile=chain_neighborhood(ref[good],ri[good],ligand)
            keys=[str(mapped[i]).split(':')[0] for i in res_idx if mapped[i]]
            holo_chain_names[c]=dict(Counter(keys))
            profile.update(input_residues=len(res_idx),input_heavy_atoms=int(input_heavy.sum()),
                observed_reference_heavy_atoms=int(good.sum()),
                reference_heavy_coverage=float(good.sum()/input_heavy.sum()) if input_heavy.any() else None,
                stored_holo_chain_correspondence=holo_chain_names[c])
            profile['neighborhood_residue_ids']={}
            for cutoff in (4.,5.,8.):
                in_res=np.unique(ri[good&(nearest<=cutoff)])
                profile['neighborhood_residue_ids'][cutoff_key(cutoff)]=[res_names[i] for i in in_res]
            pocket=np.unique(ri[good&(nearest<=4.)])
            if len(pocket):
                rank={int(i):j for j,i in enumerate(res_idx)}
                relative=np.array([rank[int(i)]/max(1,len(res_idx)-1) for i in pocket])
                profile['sequence_relative_position_4A']=dict(min=float(relative.min()),median=float(np.median(relative)),max=float(relative.max()))
            else:profile['sequence_relative_position_4A']=None
            profiles[c]=profile
            if good.any():ligand_contacts4[c]=cKDTree(ref[good]).query(ligand)[0]<=4.
            else:ligand_contacts4[c]=np.zeros(len(ligand),dtype=bool)
            region=good&(nearest<=8.);target_regions[c]=ref[region];apo_regions[c]=apo[region]
        chain_counts={cutoff_key(c):sum(p['cutoffs'][cutoff_key(c)]['atoms']>0 for p in profiles.values()) for c in CUTOFFS}
        involved4=[c for c,p in profiles.items() if p['cutoffs']['4.0']['atoms']>0]
        robust4=[c for c,p in profiles.items() if p['cutoffs']['4.0']['residues']>=2 and p['cutoffs']['4.0']['ligand_atoms']>=2]
        pair_details=[]
        for a,b in combinations(involved4,2):
            sa=chain_masks[a]&(nearest<=5.);sb=chain_masks[b]&(nearest<=5.)
            wa=ref[sa].mean(0);wb=ref[sb].mean(0);ang=angle_at_ligand(wa,wb,lc)
            target_gap=float(cKDTree(target_regions[a]).query(target_regions[b])[0].min())
            apo_gap=float(cKDTree(apo_regions[a]).query(apo_regions[b])[0].min())
            la,lb=ligand_contacts4[a],ligand_contacts4[b]
            union=int((la|lb).sum());shared=int((la&lb).sum())
            ab=wb-wa;den=ab@ab
            projection=float((lc-wa)@ab/den) if den>1e-12 else None
            offset=float(np.linalg.norm(lc-(wa+projection*ab))) if projection is not None else None
            pair_details.append(dict(chains=[a,b],stored_holo_chains=[holo_chain_names[a],holo_chain_names[b]],
                contact_wall_centroids_A=[wa.tolist(),wb.tolist()],ligand_to_walls_angle_deg=ang,
                centroid_geography=angle_view(ang),target_regional_chain_gap_A=target_gap,apo_same_region_chain_gap_A=apo_gap,
                shared_ligand_atoms_4A=shared,union_ligand_atoms_4A=union,shared_fraction_of_union=shared/union if union else None,
                ligand_centroid_segment_projection=projection,ligand_centroid_line_offset_A=offset))
        dominant=sorted(names,key=lambda c:profiles[c]['cutoffs']['4.0']['atoms'],reverse=True)
        if len(involved4)==0:kind='NO_OBSERVED_CHAIN_WITHIN4A'
        elif len(involved4)==1:
            kind='ONE_CHAIN_CLOSE_OTHER_CHAINS_IN8A' if chain_counts['8.0']>=2 else 'ONE_CHAIN_LOCAL_NEIGHBORHOOD'
        elif len(involved4)==2:kind='TWO_CHAINS_WITHIN4A'
        else:kind='THREE_OR_MORE_CHAINS_WITHIN4A'
        confidence=(bool(lv.all()) and bool(pr['target_alignment_valid'].all()) and
                    all(p['reference_heavy_coverage'] is not None and p['reference_heavy_coverage']>=.95 for p in profiles.values()) and not out['mapping_alert'])
        # The primary pair uses contact counts only, never model outcomes.
        primary=None
        if len(involved4)>=2:
            aa,bb=dominant[:2];primary=next(p for p in pair_details if set(p['chains'])=={aa,bb})
        out.update(status='MEASURED',actual_chain_lengths={c:p['input_residues'] for c,p in profiles.items()},
            reference_ligand_heavy_atoms=len(lp),reference_ligand_complete=bool(lv.all()),
            reference_heavy_coverage=float(valid.sum()/heavy.sum()),reference_alignment_valid=bool(pr['target_alignment_valid'].all()),
            conservative_reference_subset=confidence,ligand_centroid_A=lc.tolist(),ligand_radius_of_gyration_A=float(np.sqrt(np.square(ligand-lc).sum(1).mean())),
            chain_count_by_cutoff=chain_counts,chains_by_cutoff={cutoff_key(t):[c for c,p in profiles.items() if p['cutoffs'][cutoff_key(t)]['atoms']>0] for t in CUTOFFS},
            robust_4A_chain_count=len(robust4),pocket_geography=kind,chains=profiles,pairs=pair_details,primary_contact_pair=primary)
        return out
    except Exception as error:
        out.update(status='TECHNICAL_OR_SCHEMA_GAP',error=type(error).__name__+':'+str(error));return out
    finally:out['CPU_seconds']=time.process_time()-started;out['CUDA_initialized']=torch.cuda.is_initialized()


def describe(values):
    values=[x for x in values if x is not None and np.isfinite(x)]
    if not values:return dict(n=0)
    return dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values)),p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9)),max=float(np.max(values)))


def summarize(rows):
    measured=[x for x in rows if x['status']=='MEASURED']
    def group(xs):
        pairs=[x['primary_contact_pair'] for x in xs if x['primary_contact_pair']]
        return dict(n=len(xs),pocket_geography=dict(Counter(x['pocket_geography'] for x in xs)),
            chain_count_by_cutoff={cutoff_key(t):dict(sorted(Counter(x['chain_count_by_cutoff'][cutoff_key(t)] for x in xs).items())) for t in CUTOFFS},
            robust_at_least_two_chains_4A=sum(x['robust_4A_chain_count']>=2 for x in xs),
            primary_pair_angles=dict(Counter(p['centroid_geography'] for p in pairs)),
            angle_deg=describe([p['ligand_to_walls_angle_deg'] for p in pairs]),
            target_chain_gap_A=describe([p['target_regional_chain_gap_A'] for p in pairs]),
            shared_ligand_fraction=describe([p['shared_fraction_of_union'] for p in pairs]))
    return dict(status='MULTICHAIN_POCKET_GEOGRAPHY_MEASUREMENTS_COMPLETE',n=len(rows),statuses=dict(Counter(x['status'] for x in rows)),
        groups=dict(all_multichain=group(measured),exact_two_chain=group([x for x in measured if x['actual_chain_n']==2]),
            threeplus_chain=group([x for x in measured if x['actual_chain_n']>2]),
            conservative_reference_subset=group([x for x in measured if x['conservative_reference_subset']]),
            mapping_alert_subset=group([x for x in measured if x['mapping_alert']])),
        sequence_composition=dict(Counter(x['sequence_composition'] for x in measured)),
        source_counts=dict(Counter(x['family'] for x in measured)),
        n_mapping_alert=sum(x['mapping_alert'] for x in measured),n_symmetry_risk=sum(x['symmetry_risk'] for x in measured),
        all_CUDA_initialized_false=not any(x['CUDA_initialized'] for x in rows),new_model_calls=0,optimizer_updates=0,PT_changes=0,GPUs=[])


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source-audit',type=Path,required=True)
    p.add_argument('--known-only',action='store_true');a=p.parse_args();out=a.output;out.mkdir(exist_ok=False,parents=True);started=time.time()
    import psutil
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(out/'writer.lock',fcntl.LOCK_EX)]:
            fd=stack.enter_context(path.open('a'));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        reserved=set()
        for pr in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
            aff=pr.info.get('cpu_affinity') or []
            if pr.pid!=os.getpid() and pr.info.get('cmdline') and 0<len(aff)<=32:reserved.update(aff)
        loads=psutil.cpu_percent(interval=.5,percpu=True);cpus=[];cores=set();workers=2 if a.known_only else 8
        for c in sorted(os.sched_getaffinity(0),key=lambda c:loads[c]):
            if c in reserved or loads[c]>=15:continue
            top=Path(f'/sys/devices/system/cpu/cpu{c}/topology');core=((top/'physical_package_id').read_text(),(top/'core_id').read_text())
            if core in cores:continue
            cpus.append(c);cores.add(core)
            if len(cpus)==workers:break
        if len(cpus)!=workers or psutil.virtual_memory().available<128*2**30:raise RuntimeError('RESOURCE_HEADROOM')
        os.sched_setaffinity(0,set(cpus));put(out/'resources.json',dict(pid=os.getpid(),CPUs=cpus,GPUs=[],started_unix=started))
        previous=Path('/data/exp/users/wuzheyu/outputs/evaluations/representative16_allPT_20261104_144259/inventory.json')
        if not a.known_only:put(out/'population_verification.json',verify_population(previous))
        allrows=[json.loads(s) for s in (a.source_audit/'full_screen/cases.jsonl').open()]
        mapping={x['sample_uid'] for x in json.loads((a.source_audit/'delivery/correspondence_candidates.json').read_text())}
        symmetry={x['sample_uid'] for x in json.loads((a.source_audit/'delivery/symmetry_candidates.json').read_text())}
        near={x['sample_uid']:x for s in (a.source_audit/'near_chain_screen/cases.jsonl').open() if (x:=json.loads(s))}
        rows=[]
        for row in allrows:
            n=row['actual_chain_n']
            if n<2 or (a.known_only and row['id'] not in ('6h9v','2xys','1ew9','3uex')):continue
            exact=row.get('exact_sequence_repeat_groups',[]);ng=near.get(row['sample_uid'],{}).get('near_repeat_groups',[])
            if any(len(g)==n for g in exact):kind='ALL_CHAINS_IDENTICAL_OBSERVED_SEQUENCE'
            elif any(len(g)==n for g in ng):kind='ALL_CHAINS_NEAR95_SEQUENCE'
            elif exact or ng:kind='MIXED_WITH_REPEATED_OR_NEAR_CHAIN_GROUPS'
            else:kind='NO_REPEAT_GROUP_UNDER_THIS_SCREEN_NOT_PROOF_OF_HETEROENTITY'
            row.update(_sequence_composition=kind,_mapping_alert=row['sample_uid'] in mapping,_symmetry_risk=row['sample_uid'] in symmetry)
            rows.append(row)
        put(out/'contract.json',dict(total_published_UIDs=len(allrows),n_multichain=len(rows),known_only=a.known_only,
            cutoffs_A=CUTOFFS,primary_close_distance_A=4.,strict_support='each chain >=2 contact residues and >=2 ligand atoms within4A',
            angle_views=dict(same_side_max_deg=60,opposite_side_min_deg=120),wall_centroid_atoms='observed reference heavy atoms within5A',
            conservative_reference_subset='ligand complete, TARGET alignment valid, each chain >=95% heavy atom coverage, no earlier mapping alert',
            statement='Descriptive geometric census only. No hydrogen-bond, BSA, biological-assembly, successful docking or model inference certification. Missing reference is unknown, not a negative contact label.'))
        results=[]
        with (out/'cases.jsonl').open('x') as f,ProcessPoolExecutor(max_workers=workers,initializer=worker_init,initargs=(cpus,)) as pool:
            for result in pool.map(audit,rows,chunksize=4):
                if (out/'stop.request').exists():raise InterruptedError('USER_STOP')
                f.write(json.dumps(result,ensure_ascii=False)+'\n');results.append(result)
                if len(results)%100==0 or len(results)==len(rows):
                    f.flush();put(out/'state.json',dict(status='RUNNING',completed=len(results),total=len(rows),unix=time.time()))
                    print('PROGRESS',len(results),len(rows),flush=True)
        summary=summarize(results)
        summary.update(total_published_UIDs=len(allrows),chain_count_histogram=dict(sorted(Counter(x['actual_chain_n'] for x in allrows).items())),
            CPU_children_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            parent_CPU_seconds=time.process_time(),wall_seconds=time.time()-started)
        put(out/'summary.json',summary);put(out/'completion.json',summary);put(out/'state.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
