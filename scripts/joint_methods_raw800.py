"""CPU pose/BB/chi statistics of the existing new800 bank, no model forward."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import math
import sys
import time


def main(root, only_system=None, task_heavy=False, output_name='raw800'):
    import numpy as np
    import torch
    from rdkit import Chem
    import shortcheck_joint_coordinates as c
    torch.set_num_threads(1)
    E=Path('/data/exp/users/wuzheyu/outputs/evaluations');bank=E/'rl_representative40_20seed_50800_20261016'
    inventory=json.loads((bank/'final_inventory_800.json').read_text());assert len(inventory)==800
    inputs=json.loads((root/'inputs_frozen.json').read_text())['entries'];meta={v['sample_uid']:v for v in inputs if v['bank']=='new50800' and v['candidate_index']==0};assert len(meta)==40
    by_uid=defaultdict(list)
    for row in inventory:by_uid[row['uid']].append(row)
    records=[];frozen=[];started=time.time()
    for uid,candidates in by_uid.items():
        m=meta[uid]
        if only_system is not None and m['system_index']!=only_system:continue
        if task_heavy:
            from joint_methods_elements import load_meta
            m=load_meta(root/'inputs'/m['name'])
        replay=torch.load(m['replay_input'],map_location='cpu',weights_only=True);x=replay['inputs'];base=Path(m['pt_directory'])
        if task_heavy and 'protein_heavy_mask' in m:x=dict(x,prot_atom_is_heavy=torch.tensor(m['protein_heavy_mask'],dtype=torch.bool))
        y=torch.load(base/'target/target_graph.pt',map_location='cpu',weights_only=True);y.update(torch.load(base/'target/protein_endpoint_target.pt',map_location='cpu',weights_only=True))
        refp=y['target_prot_atom_pos_holo_aligned'].float();refl=y['target_lig_atom_pos_holo_apo'].float();rv=y['target_prot_atom_valid'].bool()&torch.isfinite(refp).all(-1)
        core=c.stable_core(x,rv,allow_partial=True);ri=x['prot_atom_res_index'].long();near=(torch.cdist(refp,refl).amin(-1)<=5)&rv&x['prot_atom_is_heavy'].bool();pocket=set(ri[near].tolist())
        lookup={(int(ri[i]),n.strip()):i for i,n in enumerate(x['prot_atom_name'])};required=[lookup.get((r,n),-1) for r in pocket for n in ['N','CA','C','O']];bb=[i for i in required if i>=0 and bool(rv[i])];bb_complete=len(bb)==len(required) and bool(bb)
        quads=x['prot_chi_quad'].long();inp=x['prot_chi_input_valid'].bool();cr=x['prot_chi_res_index'].long();theta,cm=c.chi_geometry(refp,quads,rv,inp);period=x['prot_chi_period_rad'].float();req=inp&torch.tensor([int(r) in pocket for r in cr]);obs=req&cm
        mol=Chem.SDMolSupplier(str(root/'inputs'/m['name']/'raw_ligand.sdf'),removeHs=False)[0];perms,truncated=c.ligand_automorphism_permutations(mol)
        frozen.append(dict(uid=uid,core_indices=core.tolist(),R5_residues=sorted(pocket),BB_required=required,chi_required=int(req.sum()),symmetry_truncated=truncated))
        assert sorted(q['candidate'] for q in candidates)==list(range(20))
        for item in candidates:
            pred=torch.load(item['path'],map_location='cpu',weights_only=True);assert pred['sample_uid']==uid and pred['seed']==item['seed']
            p=pred['final_prot_atom_pos'].float();l=pred['final_lig_atom_pos'].float();valid=pred['final_prot_atom_valid'].bool()
            row=dict(uid=uid,system_index=m['system_index'],candidate_index=item['candidate'],seed=item['seed'],path=item['path'],stratum=m['stratum'],receptor_group=m['receptor_group'],checkpoint=50800)
            try:
                if truncated:raise ValueError('SYMMETRY_ENUMERATION_TRUNCATED')
                assert bool(valid[core].all()),'CORE_MISSING'
                pf,lf=c.fit(p,l,refp,core);lab=c.quality_labels(x,y,l,p,valid,perms,fit_mode='apo_dense_common_core')
                angles,present=c.chi_geometry(p,quads,valid,inp);error=((angles-theta+period/2)%period-period/2).abs()*180/math.pi
                use=obs&present;rr=[float(error[use&(cr==r)].mean()) for r in pocket if bool((use&(cr==r)).any())]
                row.update(ligand_rmsd_corefit_a=lab['rmsd'],pose_under2=lab['rmsd']<2,bb_R5_rmsd_a=float((pf[bb]-refp[bb]).square().sum(-1).mean().sqrt()) if bb_complete and bool(valid[bb].all()) else None,chi_R5_residue_macro_mae_deg=sum(rr)/len(rr) if rr and bool(present[req].all()) and bool(cm[req].all()) else None,chi_required=int(req.sum()),chi_observed=int(use.sum()),status='MEASURED')
            except Exception as ex:row.update(status='NA',error=str(ex))
            records.append(row)
        print('RAW800',len(records),flush=True)
    if only_system is not None:
        previous=json.loads((root/'raw800/rows.json').read_text());replacement={(r['uid'],r['candidate_index']):r for r in records}
        records=[replacement.get((r['uid'],r['candidate_index']),r) for r in previous]
        prior_sets=json.loads((root/'raw800/frozen_evaluation_sets.json').read_text());new_sets={q['uid']:q for q in frozen};frozen=[new_sets.get(q['uid'],q) for q in prior_sets]
    out=root/output_name;out.mkdir(exist_ok=False)
    (out/'rows.json').write_text(json.dumps(records,indent=2)+'\n');(out/'frozen_evaluation_sets.json').write_text(json.dumps(frozen,indent=2)+'\n')
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (out/'rows.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    systems=[]
    for uid,rr in by_uid.items():
        data=[r for r in records if r['uid']==uid];ok=[r for r in data if r['status']=='MEASURED'];systems.append(dict(uid=uid,requested=20,measured=len(ok),confirmed_S2=sum(bool(r.get('pose_under2')) for r in data),fraction_S2=sum(bool(r.get('pose_under2')) for r in data)/20,candidate0=next(r for r in data if r['candidate_index']==0)))
    (out/'summary.json').write_text(json.dumps(dict(requested=800,systems=systems,All20_system_equal_S2=float(np.mean([v['fraction_S2'] for v in systems])),candidate0_confirmed_S2=sum(v['candidate0'].get('pose_under2',False) for v in systems),scope='Existing new800 raw only; coordinate pose/BB/chi; community chemistry/geometry measured only on the fixed postprocessing subset, no All20 postprocessing claim',wall_seconds=time.time()-started,no_model_forward=True),indent=2)+'\n')


if __name__=='__main__':main(Path(sys.argv[1]))
