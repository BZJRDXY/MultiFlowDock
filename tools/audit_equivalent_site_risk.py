"""Refresh existing symmetry-site audit against fixed UID population, CPU only.

Reuses completed whole-population measurements. INPUT/atom verification is
limited to the tightest repeated-chain subset; no model or data modification.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')


def put(path,value):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)


def initialize():
    import torch
    torch.set_num_threads(1)


def verify(row):
    import torch
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_dp53 import build_pocket_targets
    value={k:row[k] for k in ('sample_uid','id','root','index','source_build_uid','actual_chain_n')}
    value['mapping_warning']=row.get('chain_mapping_candidate',False)
    try:
        sample=StrictPTV2Loader(row['root'],profile='input_only').load_index(row['index'])
        x=sample.inputs
        if str(x['build_uid'])!=row['source_build_uid']:raise ValueError('INPUT_VERSION_CHANGED')
        names=list(dict.fromkeys(map(str,x['prot_res_chain'])))
        chains={c:torch.tensor([i for i,v in enumerate(x['prot_res_chain']) if str(v)==c]) for c in names}
        pos=x['prot_res_pos'].double();ri=x['prot_atom_res_index'].long()
        lookup={(int(r),str(n)):i for i,(r,n) in enumerate(zip(ri,x['prot_atom_name']))}
        details=[]
        for old in row['symmetry_alternatives']:
            if not(old.get('risk_under_main_criteria') and old['apo_whole_receptor_RMSD_A']<=.01
                   and old.get('input_residue_feature_max_delta')==0 and old.get('ESM_max_delta')==0):continue
            p=torch.empty(len(pos),dtype=torch.long)
            for c,d in old['apo_chain_permutation'].items():
                if len(chains[c])!=len(chains[d]):raise ValueError('CORRESPONDENCE_LENGTH_CHANGED')
                p[chains[c]]=chains[d]
            a=pos-pos.mean(0);b=pos[p]-pos.mean(0)
            u,_,vh=torch.linalg.svd(a.T@b);fix=torch.eye(3,dtype=torch.double);fix[-1,-1]=torch.det(u@vh)
            rotation=u@fix@vh;tr=pos.mean(0)-pos.mean(0)@rotation
            err=(pos@rotation+tr-pos[p]).norm(dim=-1)
            fields=('prot_res_feat','esm_res_emb','prot_res_is_modified','prot_res_has_ca','prot_res_bb_complete',
                    'prot_res_frame_input_valid','prot_res_frame_action_valid')
            changed=[k for k in fields if not torch.equal(x[k],x[k][p])]
            d=dict(chain_map=old['apo_chain_permutation'],residue_rmsd_A=float(err.square().mean().sqrt()),
                residue_max_A=float(err.max()),residue_features_exact=not changed,feature_mismatches=changed,
                residue_chemistry_exact=all(x['prot_res_resname'][i]==x['prot_res_resname'][j] for i,j in enumerate(p.tolist())),
                old_site_separation_A=old['target_alternative_separation_A'],old_overlap=old['GT8_overlap_fraction'],
                permutation=p.tolist())
            try:ap=torch.tensor([lookup[(int(p[r]),str(n))] for r,n in zip(ri,x['prot_atom_name'])])
            except KeyError:
                d['atom_inventory_exact']=False;details.append(d);continue
            d['atom_inventory_exact']=True
            ae=(x['prot_atom_pos_apo'].double()@rotation+tr-x['prot_atom_pos_apo'][ap].double()).norm(dim=-1)
            d.update(atom_rmsd_A=float(ae.square().mean().sqrt()),atom_max_A=float(ae.max()),
                atom_features_exact=torch.equal(x['prot_atom_feat'],x['prot_atom_feat'][ap]))
            edge=x['prot_atom_bond_index'].long();order=x['prot_atom_bond_order'];arom=x['prot_atom_bond_is_aromatic']
            before=Counter((int(a),int(b),float(o),bool(z)) for a,b,o,z in zip(edge[0],edge[1],order,arom))
            after=Counter((int(a),int(b),float(o),bool(z)) for a,b,o,z in zip(ap[edge[0]],ap[edge[1]],order,arom))
            d['covalent_topology_exact']=before==after
            re=x['prot_res_edge_index'].long();key=re[0]*len(pos)+re[1];pk=p[re[0]]*len(pos)+p[re[1]]
            d['residue_edge_multiset_exact']=torch.equal(key.sort().values,pk.sort().values)
            details.append(d)
        profile=json.loads((Path(row['root'])/'root_manifest.json').read_text())['profile']
        sample=StrictPTV2Loader(row['root'],profile=profile).load_index(row['index'])
        packed=collate_strict_pt_v2([sample]);target=build_pocket_targets(packed.inputs,packed.targets)
        for d in details:
            p=torch.tensor(d.pop('permutation'));other=target.pocket[p]
            d.update(target_overlap=int((target.pocket&other).sum()),target_n=int(target.pocket.sum()),
                target_overlap_fraction=float((target.pocket&other).sum()/target.pocket.sum()),
                actual_site_separation_A=float((pos[other].mean(0)-pos[target.pocket].mean(0)).norm()))
        value.update(status='MEASURED',alternatives=details,CUDA_initialized=torch.cuda.is_initialized())
    except Exception as exc:value.update(status='UNRESOLVED',error=repr(exc))
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root',type=Path,required=True)
    parser.add_argument('--fixed-uids',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    fixed={json.loads(x)['sample_uid'] for x in args.fixed_uids.read_text().splitlines()}
    if len(fixed)!=38817:raise ValueError('FIXED_POPULATION_CHANGED')
    full={v['sample_uid']:v for x in (args.audit_root/'full_screen/cases.jsonl').read_text().splitlines() if (v:=json.loads(x))['sample_uid'] in fixed}
    near={v['sample_uid']:v for x in (args.audit_root/'near_chain_screen/cases.jsonl').read_text().splitlines() if (v:=json.loads(x))['sample_uid'] in fixed}
    if set(full)!=fixed:raise ValueError('FIXED_UID_NOT_COVERED_BY_EXISTING_AUDIT')
    candidates={uid for uid,v in full.items() if v.get('symmetry_site_risk')}
    candidates.update(uid for uid,v in near.items() if v.get('symmetry_site_risk'))
    roots={};same=[];changed=[]
    for uid in sorted(candidates):
        row=full[uid]
        root=row['root']
        if root not in roots:roots[root]=json.loads((Path(root)/'root_manifest.json').read_text())
        current=roots[root]['samples'][row['index']]
        if current['sample_uid']!=uid:raise ValueError('UID_INDEX_CHANGED')
        # Version-bound prior measurements may be reused only when sample
        # build is unchanged. Changed candidates remain explicitly unresolved.
        (same if current['build_uid']==row['source_build_uid'] else changed).append(row)
    tight=[v for v in same if any(a.get('risk_under_main_criteria') and a['apo_whole_receptor_RMSD_A']<=.01
        and a.get('input_residue_feature_max_delta')==0 and a.get('ESM_max_delta')==0 for a in v.get('symmetry_alternatives',[]))]
    put(out/'population.json',dict(fixed_UID_n=len(fixed),multichain=sum(v.get('actual_chain_n',0)>1 for v in full.values()),
        old_exact_risk=sum(v.get('symmetry_site_risk',False) for v in full.values()),
        old_near_risk=sum(v.get('symmetry_site_risk',False) for v in near.values()),
        candidate_union=len(candidates),current_build_unchanged=len(same),current_build_changed=len(changed),
        changed_candidates=[{'id':v['id'],'UID':v['sample_uid']} for v in changed],tight_candidates=len(tight),
        tight_chains=dict(Counter(v['actual_chain_n'] for v in tight)),NN_calls=0,PT_changes=0))
    put(out/'version_matched_candidates.json',same)
    results=[]
    import fcntl
    with Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:
            for result in pool.map(verify,tight,chunksize=1):
                results.append(result);put(out/'verified_tight_cases.json',results)
    put(out/'completion.json',dict(status='COMPLETE',n=len(results),measured=sum(v['status']=='MEASURED' for v in results),
        unresolved=sum(v['status']!='MEASURED' for v in results),wall_seconds=time.monotonic()-start,
        model_calls=0,optimizer_updates=0,GPUs=[],warning='structural supervision risk, not proven model failures or automatic repair permission'))
    print((out/'population.json').read_text());print((out/'completion.json').read_text())


if __name__=='__main__':main()
