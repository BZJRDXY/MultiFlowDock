"""Extend the fixed case-template audit to >=95%-identity observed chains.

Missing loops/termini can make homomer chains non-identical. These are weaker
homology/geometry flags, never a declaration of exact input indistinguishability.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl,json,resource,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from audit_allpt_case_patterns import load,worker_init,mapping_search,self_symmetries,fit_rigid,put

AA=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV'))


def align_indices(a,b):
    if a==b:return dict(zip(range(len(a)),range(len(b))))
    if min(len(a),len(b))<20 or min(len(a),len(b))/max(len(a),len(b))<.9:return None
    from Bio.Align import PairwiseAligner
    alg=PairwiseAligner();alg.mode='global';alg.match_score=2;alg.mismatch_score=-1
    alg.open_gap_score=-3;alg.extend_gap_score=-.2
    aln=alg.align(a,b)[0];pairs=[]
    for (i,j),(k,l) in zip(*aln.aligned):pairs.extend(zip(range(i,j),range(k,l)))
    matches={i:j for i,j in pairs if a[i]==b[j] and a[i]!='X'}
    if len(matches)/max(1,len(pairs))<.95 or len(pairs)/max(len(a),len(b))<.9:return None
    return matches


def audit_near(row):
    import torch
    start=time.process_time();out={k:row[k] for k in ('sample_uid','id','family','directory','root','index','n_res','actual_chain_n')}
    out.update(status='MEASURED',chain_mapping_candidate=False,symmetry_site_risk=False)
    try:
        if row['actual_chain_n']>64:out['scope']='CHAIN_COUNT_OVER64_NOT_AUDITED';return out
        d=Path(row['directory']);g=load(d,'input/graph.pt');e=load(d,'target/protein_endpoint_target.pt')
        chains=defaultdict(list)
        for i,c in enumerate(g['prot_res_chain']):chains[c].append(i)
        seq={c:''.join(AA.get(g['prot_res_resname'][i],'X') for i in ii) for c,ii in chains.items()}
        groups=[];index_maps={};anchors=[];pairs=0
        for c in sorted(chains,key=lambda c:(-len(chains[c]),c)):
            placed=False
            for gi,anchor in enumerate(anchors):
                pairs+=1
                if pairs>256:out['scope']='ALIGNMENT_PAIR_BUDGET_EXCEEDED_NOT_CERTIFIED_CLEAN';return out
                mp=align_indices(seq[anchor],seq[c])
                if mp is not None:
                    groups[gi].append(c);index_maps[c]=mp;placed=True;break
            if not placed:
                anchors.append(c);groups.append([c]);index_maps[c]=dict(zip(range(len(seq[c])),range(len(seq[c]))))
        near_groups=[group for group in groups if len(group)>1 and len({seq[c] for c in group})>1]
        if not near_groups:out['scope']='NO_ADDITIONAL_NEAR_CHAIN_GROUP';return out
        out['near_repeat_groups']=near_groups
        valid=e['target_res_frame_valid'].numpy().astype(bool)&g['prot_res_has_ca'].numpy().astype(bool)
        chosen={};apo_chosen={}
        for group in groups:
            common=set.intersection(*(set(index_maps[c]) for c in group))
            apo_common=[k for k in sorted(common) if all(bool(g['prot_res_has_ca'][chains[c][index_maps[c][k]]]) for c in group)]
            target_common=[k for k in apo_common if all(valid[chains[c][index_maps[c][k]]] for c in group)]
            for c in group:
                chosen[c]=np.array([chains[c][index_maps[c][k]] for k in target_common],dtype=int)
                apo_chosen[c]=np.array([chains[c][index_maps[c][k]] for k in apo_common],dtype=int)
        if any(len(v)<3 for v in chosen.values()):out['scope']='INSUFFICIENT_COMMON_VALID_POINTS';return out
        pos=g['prot_res_pos'].double().numpy();holo=e['target_res_frame_t'].double().numpy()
        xx={c:pos[ii] for c,ii in chosen.items()};yy={c:holo[ii] for c,ii in chosen.items()}
        orig=fit_rigid(np.concatenate(list(xx.values())),np.concatenate(list(yy.values())))[0]
        coverage=sum(map(len,chosen.values()))/len(pos);out['fixed_point_coverage']=coverage
        if orig>=3:
            mp=mapping_search(xx,yy,groups);out['correspondence']=mp
            out['chain_mapping_candidate']=bool(orig>=5 and mp['best_found_A']<=3 and mp['reduction_A']>=3 and mp['best_found_A']<=.5*orig and coverage>=.8 and mp['fixed_points']>=50)
        else:out['correspondence']=dict(original_A=orig,search_method='SKIPPED_ALREADY_BELOW3A')
        sx={c:pos[ii] for c,ii in apo_chosen.items()}
        if any(len(v)<3 for v in sx.values()):out['scope']='INSUFFICIENT_INPUT_POINTS';return out
        syms,capped=self_symmetries(sx,groups);out['symmetry_seeds_capped']=capped
        out['whole_receptor_symmetries_under2A']=len(syms)
        if syms:
            atoms=load(d,'input/protein_atom_input.pt');lig=load(d,'target/target_graph.pt')
            ref=e['target_prot_atom_pos_holo_aligned'].numpy();av=e['target_prot_atom_valid'].numpy().astype(bool)&np.isfinite(ref).all(1)
            lp=lig['target_lig_atom_pos_holo_apo'].numpy();lv=lig['target_lig_atom_valid'].numpy().astype(bool)&np.isfinite(lp).all(1)
            truth=np.zeros(len(pos),dtype=bool);dist=cKDTree(lp[lv]).query(ref[av])[0]
            truth[atoms['prot_atom_res_index'].numpy()[av][dist<=8]]=True
            center=pos[truth].mean(0);out['target_center']=center.tolist();records=[]
            for sym in syms:
                perm=np.full(len(pos),-1,dtype=int)
                for c,b in sym['mapping'].items():perm[apo_chosen[c]]=apo_chosen[b]
                covered=truth&(perm>=0);target_coverage=float(covered.sum()/truth.sum())
                if not covered.any():continue
                alt=np.zeros_like(truth);alt[perm[np.where(covered)[0]]]=True
                ac=pos[alt].mean(0);sep=float(np.linalg.norm(ac-center));overlap=float((alt&truth).sum()/truth.sum())
                risk=bool(sym['rms_A']<=.5 and sep>=6 and overlap<=.5 and target_coverage>=.9 and sum(map(len,apo_chosen.values()))>=.8*len(pos))
                records.append(dict(apo_whole_receptor_RMSD_A=sym['rms_A'],target_alternative_separation_A=sep,GT8_overlap_fraction=overlap,
                    target_mapping_coverage=target_coverage,risk_under_main_criteria=risk,apo_chain_permutation=sym['mapping'],alternative_center=ac.tolist()))
                out['symmetry_site_risk']|=risk
            out['symmetry_alternatives']=records
        out['scope']='NEAR_IDENTICAL_CHAINS; sequence/geometry screen, not exact input symmetry or proven model failure'
        return out
    except Exception as error:
        out.update(status='TECHNICAL_OR_SCHEMA_GAP',error=type(error).__name__+':'+str(error));return out
    finally:
        out['CPU_seconds']=time.process_time()-start;out['CUDA_initialized']=torch.cuda.is_initialized()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit-root',type=Path,required=True);a=ap.parse_args()
    root=a.audit_root;out=root/'near_chain_screen';out.mkdir(exist_ok=False);start=time.time()
    import psutil
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(out/'writer.lock',fcntl.LOCK_EX)]:
            fd=stack.enter_context(path.open('a'));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        reserved=set()
        for p in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
            cpus=p.info.get('cpu_affinity') or []
            if p.pid!=os.getpid() and p.info.get('cmdline') and 0<len(cpus)<=32:reserved.update(cpus)
        loads=psutil.cpu_percent(interval=.5,percpu=True)
        cpus=[c for c in sorted(os.sched_getaffinity(0),key=lambda c:loads[c]) if c not in reserved and loads[c]<15][:8]
        if len(cpus)!=8 or psutil.virtual_memory().available<128*2**30:raise RuntimeError('NO_RESOURCE_HEADROOM')
        os.sched_setaffinity(0,set(cpus));put(out/'resources.json',dict(pid=os.getpid(),CPUs=cpus,GPUs=[],start_unix=start))
        rows=[x for l in (root/'full_screen/cases.jsonl').open() if (x:=json.loads(l)).get('actual_chain_n',0)>1]
        put(out/'contract.json',dict(n=len(rows),identity_min=.95,alignment_coverage_min=.9,max_chain_pairs=256,
            target_pocket_mapping_coverage_min=.9,whole_receptor_point_coverage_min=.8,read_only=True,GPUs=[]))
        results=[]
        with (out/'cases.jsonl').open('x') as f,ProcessPoolExecutor(max_workers=8,initializer=worker_init,initargs=(cpus,)) as pool:
            for result in pool.map(audit_near,rows,chunksize=4):
                f.write(json.dumps(result)+'\n');results.append(result)
                if len(results)%100==0 or len(results)==len(rows):
                    f.flush();put(out/'state.json',dict(status='RUNNING',completed=len(results),total=len(rows),unix=time.time()))
                    print('PROGRESS',len(results),len(rows),flush=True)
        summary=dict(status='NEAR_CHAIN_TEMPLATE_SCREEN_COMPLETE',n=len(results),counts=dict(Counter(x['status'] for x in results)),
            near_group_cases=sum(bool(x.get('near_repeat_groups')) for x in results),mapping_candidates=sum(x.get('chain_mapping_candidate',False) for x in results),
            symmetry_candidates=sum(x.get('symmetry_site_risk',False) for x in results),scope_counts=dict(Counter(x.get('scope') for x in results)),
            CPU_children_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            parent_CPU_seconds=time.process_time(),wall_seconds=time.time()-start,GPUs=[],model_calls=0,PT_changes=0)
        put(out/'completion.json',summary);put(out/'state.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
