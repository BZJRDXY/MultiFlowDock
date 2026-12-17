"""CPU-only, read-only PT census for the 6h9v and 2xys failure templates.

Only audit outputs are written. No model, optimizer, ESM inference, PT repair,
new training population or outcome replacement. Permutations are diagnostic.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
from itertools import permutations, product
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


def fit_rigid(x, y):
    """Proper Kabsch, row-vector convention; same fixed points for every fit."""
    xm, ym = x.mean(0), y.mean(0)
    u, _, vh = np.linalg.svd((x-xm).T @ (y-ym))
    flip = np.eye(3); flip[-1, -1] = np.linalg.det(u @ vh)
    rot = u @ flip @ vh; tr = ym-xm@rot
    rms = float(np.sqrt(np.square(x@rot+tr-y).sum(1).mean()))
    return rms, rot, tr


def assign_at_transform(xyz, other, groups, rot, tr):
    mapping = {}
    for group in groups:
        cost = np.array([[np.square(xyz[a]@rot+tr-other[b]).sum() for b in group] for a in group])
        ii, jj = linear_sum_assignment(cost)
        mapping.update({group[i]:group[j] for i,j in zip(ii,jj)})
    return mapping


def mapping_search(xyz, other, groups, max_enumeration=720, max_seeds=64):
    names = list(xyz); x = np.concatenate([xyz[c] for c in names])
    identity = {c:c for c in names}
    def score(mapping):
        return fit_rigid(x, np.concatenate([other[mapping[c]] for c in names]))
    original, rot0, tr0 = score(identity); best = original; best_map = identity
    space = math.prod(math.factorial(len(g)) for g in groups)
    if space <= max_enumeration:
        choices = ({a:b for g,perm in zip(groups,opts) for a,b in zip(g,perm)}
                   for opts in product(*(permutations(g) for g in groups)))
        for mapping in choices:
            s, _, _ = score(mapping)
            if s < best: best, best_map = s, mapping
        method = 'EXHAUSTIVE_EXACT_SEQUENCE_PERMUTATIONS'
    else:
        starts = [(rot0,tr0)]
        for g in groups:
            for a in g:
                for b in g:
                    if len(starts) >= max_seeds: break
                    _, rot, tr = fit_rigid(xyz[a],other[b]);starts.append((rot,tr))
        for rot,tr in starts:
            last = None
            for _ in range(8):
                mapping = assign_at_transform(xyz,other,groups,rot,tr)
                key = tuple(mapping[c] for c in names)
                s,rot,tr = score(mapping)
                if s < best: best,best_map = s,mapping
                if key == last: break
                last = key
        method = 'BOUNDED_SEEDED_ASSIGNMENT_NOT_GLOBAL_OPTIMUM'
    return dict(original_A=original,best_found_A=best,reduction_A=original-best,
                mapping=best_map,search_method=method,permutation_space=space,fixed_points=len(x))


def self_symmetries(xyz, groups, max_seeds=64):
    """A chain fit alone is insufficient: validate the whole retained receptor."""
    names=list(xyz);x=np.concatenate([xyz[c] for c in names]);seen=set();out=[];seeds=0
    for g in groups:
        for a in g:
            for b in g:
                if a==b:continue
                if seeds>=max_seeds:return out,True
                seeds+=1;_,rot,tr=fit_rigid(xyz[a],xyz[b])
                mapping=assign_at_transform(xyz,xyz,groups,rot,tr)
                key=tuple(mapping[c] for c in names)
                if key in seen or all(mapping[c]==c for c in names):continue
                seen.add(key)
                rms,rot,tr=fit_rigid(x,np.concatenate([xyz[mapping[c]] for c in names]))
                if rms<=2.:
                    out.append(dict(mapping=mapping,rms_A=rms,rot=rot,tr=tr))
    return out,False


def worker_init(cpus):
    os.sched_setaffinity(0,set(cpus))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)


def load(directory,name):
    import torch
    return torch.load(directory/name,map_location='cpu',mmap=True,weights_only=False)


def audit(row):
    import torch
    from scipy.spatial import cKDTree
    start=time.process_time()
    out={k:row[k] for k in ('sample_uid','id','root','index','directory','family','root_build_uid')}
    try:
        d=Path(row['directory']);manifest=json.loads((d/'artifact_manifest.json').read_text())
        if manifest['sample_uid']!=row['sample_uid']:raise ValueError('ARTIFACT_UID_MISMATCH')
        g=load(d,'input/graph.pt');e=load(d,'target/protein_endpoint_target.pt')
        if g['sample_uid']!=row['sample_uid']:raise ValueError('GRAPH_UID_MISMATCH')
        pos=g['prot_res_pos'].double().numpy();holo=e['target_res_frame_t'].double().numpy()
        valid=e['target_res_frame_valid'].bool().numpy() & g['prot_res_has_ca'].bool().numpy()
        valid &= np.isfinite(pos).all(1)&np.isfinite(holo).all(1)
        chains=defaultdict(list)
        for i,c in enumerate(g['prot_res_chain']):chains[str(c)].append(i)
        seqgroups=defaultdict(list)
        for c,ii in chains.items():seqgroups[tuple(g['prot_res_resname'][i] for i in ii)].append(c)
        groups=list(seqgroups.values());repeated=[z for z in groups if len(z)>1]
        out.update(status='MEASURED',n_res=len(pos),actual_chain_n=len(chains),
                   chain_lengths={c:len(ii) for c,ii in chains.items()},exact_sequence_repeat_groups=repeated,
                   valid_residue_points=int(valid.sum()),source_build_uid=manifest['build_uid'],
                   chain_mapping_candidate=False,symmetry_site_risk=False)
        if valid.sum()>=3:out['all_valid_original_best_rigid_RMSD_A']=fit_rigid(pos[valid],holo[valid])[0]
        if not repeated:
            out['template_scope']='NO_EXACT_CHAIN_REPEAT; near-homolog/intrachain/multimodal risks not certified absent'
            return out
        if len(chains)>64:
            out['template_scope']='MORE_THAN64_CHAINS_REQUIRES_SEPARATE_RESOURCE_REVIEW';return out
        chosen={};nfull=0
        for group in groups:
            common=np.logical_and.reduce([valid[chains[c]] for c in group])
            for c in group:chosen[c]=np.array(chains[c],dtype=int)[common];nfull+=len(chosen[c])
        if any(len(v)<3 for v in chosen.values()):
            out['template_scope']='INSUFFICIENT_COMMON_VALID_RESIDUE_POINTS';return out
        x={c:pos[ii] for c,ii in chosen.items()};y={c:holo[ii] for c,ii in chosen.items()}
        original=fit_rigid(np.concatenate(list(x.values())),np.concatenate(list(y.values())))[0]
        if original>=3.:
            mapping=mapping_search(x,y,groups)
            out['correspondence']=mapping
            out['chain_mapping_candidate']=bool(mapping['original_A']>=5 and mapping['best_found_A']<=3
                and mapping['reduction_A']>=3 and mapping['best_found_A']<=.5*mapping['original_A'] and nfull>=50)
        else:
            out['correspondence']=dict(original_A=original,search_method='SKIPPED_ALREADY_BELOW3A',fixed_points=nfull)
        # APO symmetry uses all retained CA points, independently of TARGET validity.
        apo_indices={}
        for group in groups:
            common=np.logical_and.reduce([g['prot_res_has_ca'].numpy()[chains[c]] for c in group])
            for c in group:apo_indices[c]=np.array(chains[c],dtype=int)[common]
        if any(len(v)<3 for v in apo_indices.values()):
            out['template_scope']='INSUFFICIENT_INPUT_CA_FOR_WHOLE_RECEPTOR_SYMMETRY';return out
        sx={c:pos[ii] for c,ii in apo_indices.items()}
        syms,capped=self_symmetries(sx,groups)
        out['symmetry_seeds_capped']=capped;out['whole_receptor_symmetries_under2A']=len(syms)
        if not syms:return out
        atoms=load(d,'input/protein_atom_input.pt');lig=load(d,'target/target_graph.pt')
        reference=e['target_prot_atom_pos_holo_aligned'].numpy();av=e['target_prot_atom_valid'].numpy().astype(bool)
        av &= np.isfinite(reference).all(1)
        lp=lig['target_lig_atom_pos_holo_apo'].numpy();lv=lig['target_lig_atom_valid'].numpy().astype(bool)
        lv &= np.isfinite(lp).all(1)
        if not lv.any() or not av.any():raise ValueError('NO_VALID_REFERENCE_FOR_TARGET_POCKET')
        ri=atoms['prot_atom_res_index'].numpy();truth=np.zeros(len(pos),dtype=bool)
        dist=cKDTree(lp[lv]).query(reference[av],k=1)[0];truth[ri[av][dist<=8.]]=True
        if not truth.any():raise ValueError('NO_GT8_RESIDUES')
        center=pos[truth].mean(0);records=[]
        for sym in syms:
            perm=np.arange(len(pos))
            for ca,cb in sym['mapping'].items():perm[np.array(chains[ca])]=np.array(chains[cb])
            alt=np.zeros_like(truth);alt[perm[np.where(truth)[0]]]=True
            alt_center=pos[alt].mean(0);separation=float(np.linalg.norm(alt_center-center))
            overlap=float((truth&alt).sum()/truth.sum())
            feat=float(np.max(np.abs(g['prot_res_feat'].numpy()-g['prot_res_feat'].numpy()[perm])))
            rec=dict(apo_whole_receptor_RMSD_A=sym['rms_A'],target_alternative_separation_A=separation,
                     GT8_overlap_fraction=overlap,input_residue_feature_max_delta=feat,
                     apo_chain_permutation=sym['mapping'],alternative_center=alt_center.tolist())
            if sym['rms_A']<=.5 and separation>=6 and overlap<=.5:
                rec['risk_under_main_criteria']=True;out['symmetry_site_risk']=True
            records.append(rec)
        out.update(GT8_residues=int(truth.sum()),target_center=center.tolist(),symmetry_alternatives=records,
            template_scope='EXACT_SEQUENCE_REPEAT_WHOLE_RECEPTOR_GEOMETRY; risk is not observed model failure')
        if out['symmetry_site_risk']:
            esm=load(d,'input/protein_esm_input.pt')
            emb=esm.get('esm_res_emb')
            if emb is not None:
                for rec in records:
                    if rec.get('risk_under_main_criteria'):
                        perm=np.arange(len(pos))
                        for ca,cb in rec['apo_chain_permutation'].items():perm[chains[ca]]=chains[cb]
                        rec['ESM_max_delta']=float((emb-emb[perm]).abs().max())
        return out
    except Exception as error:
        out.update(status='TECHNICAL_OR_SCHEMA_GAP',error=type(error).__name__+':'+str(error))
        return out
    finally:
        out['CPU_seconds']=time.process_time()-start
        out['CUDA_initialized']=torch.cuda.is_initialized()


def put(path,data):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--source-tools',type=Path,required=True)
    p.add_argument('--known-only',action='store_true');a=p.parse_args()
    out=a.output;out.mkdir(exist_ok=False,parents=True);started=time.time()
    import psutil
    with ExitStack() as stack:
        cpu_lock=Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock')
        for path,mode in [(cpu_lock,fcntl.LOCK_SH),(out/'writer.lock',fcntl.LOCK_EX)]:
            f=stack.enter_context(path.open('a'));fcntl.flock(f,mode|fcntl.LOCK_NB)
        load_cpu=psutil.cpu_percent(interval=.5,percpu=True);reserved=set()
        for proc in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
            aff=proc.info.get('cpu_affinity') or []
            if proc.pid!=os.getpid() and proc.info.get('cmdline') and 0<len(aff)<=32:reserved.update(aff)
        cpus=[];cores=set()
        for c in sorted(os.sched_getaffinity(0),key=lambda c:(load_cpu[c],c)):
            if c in reserved or load_cpu[c]>15:continue
            top=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
            core=((top/'physical_package_id').read_text(),(top/'core_id').read_text())
            if core in cores:continue
            cpus.append(c);cores.add(core)
            if len(cpus)==a.workers:break
        if len(cpus)!=a.workers or psutil.virtual_memory().available<128*2**30:raise RuntimeError('RESOURCE_HEADROOM_NOT_MET')
        os.sched_setaffinity(0,set(cpus));put(out/'resources.json',dict(pid=os.getpid(),CPUs=cpus,workers=a.workers,GPUs=[],started=started))
        sys.path.insert(0,str(a.source_tools))
        if a.known_only:
            old=Path('/data/exp/users/wuzheyu/outputs/evaluations/representative16_allPT_20261104_144259/inventory.json')
            rows=[r for r in json.loads(old.read_text())['rows'] if r['id'] in ('6h9v','2xys','1b6j','3uex')]
        else:
            from screen_allpt_representative16 import inventory
            put(out/'state.json',dict(status='REFRESHING_PUBLISHED_INVENTORY',unix=time.time()))
            rows=inventory(out)
        put(out/'contract.json',dict(scope='all current published PT unique UIDs; canonical original alias per existing inventory policy',
            n=len(rows),known_only=a.known_only,case_templates=['6h9v','2xys'],model_calls=0,optimizer_updates=0,
            PT_changes=0,GPUs=[],symmetry_risk=dict(whole_receptor_CA_RMSD_max_A=.5,GT8_overlap_max=.5,separation_min_A=6,
            RMSD_sensitivity_A=[.1,.5,1.,2.],separation_sensitivity_A=[6.,12.]),
            mapping_flag=dict(original_min_A=5,best_found_max_A=3,reduction_min_A=3,best_original_ratio_max=.5,min_fixed_points=50),
            warning='exact observed-sequence chain repeats only; partial/near homologs, intrachain repeats and non-symmetric multiple pockets are NOT certified clean; geometry flags are not proven model failures or approved repairs'))
        counts=Counter();results=[]
        with (out/'cases.jsonl').open('x') as file, ProcessPoolExecutor(max_workers=a.workers,initializer=worker_init,initargs=(cpus,)) as pool:
            for result in pool.map(audit,rows,chunksize=4):
                if (out/'stop.request').exists():raise InterruptedError('USER_STOP')
                if psutil.virtual_memory().available<96*2**30:raise RuntimeError('MEMORY_HEADROOM')
                file.write(json.dumps(result,ensure_ascii=False)+'\n');results.append(result)
                counts[result['status']]+=1
                if len(results)%100==0 or len(results)==len(rows):
                    file.flush();put(out/'state.json',dict(status='RUNNING',completed=len(results),total=len(rows),counts=dict(counts),unix=time.time()))
                    print('PROGRESS',len(results),len(rows),dict(counts),flush=True)
        candidates=[x for x in results if x.get('chain_mapping_candidate') or x.get('symmetry_site_risk')]
        put(out/'candidates.json',candidates)
        measured=[x for x in results if x['status']=='MEASURED']
        summary=dict(status='FULL_PUBLISHED_PT_TEMPLATE_SCREEN_COMPLETE',n=len(results),unique_UIDs=len({x['sample_uid'] for x in results}),
            counts=dict(counts),actual_multi=sum(x.get('actual_chain_n',0)>1 for x in measured),
            exact_repeat_cases=sum(bool(x.get('exact_sequence_repeat_groups')) for x in measured),
            mapping_candidates=sum(bool(x.get('chain_mapping_candidate')) for x in results),
            symmetry_risk_candidates=sum(bool(x.get('symmetry_site_risk')) for x in results),
            combined_candidates=len(candidates),model_calls=0,optimizer_updates=0,GPUs=[],
            worker_case_CPU_seconds=sum(x['CPU_seconds'] for x in results),
            all_child_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            parent_CPU_seconds=time.process_time(),wall_seconds=time.time()-started)
        put(out/'completion.json',summary);put(out/'state.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        if '--output' in sys.argv:
            p=Path(sys.argv[sys.argv.index('--output')+1])
            if p.is_dir():put(p/'failure.json',dict(status='TECHNICAL_PAUSE',traceback=traceback.format_exc(),unix=time.time()))
        raise
