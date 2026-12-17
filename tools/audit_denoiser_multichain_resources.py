"""CPU-only size/motion/context audit; no model or dataset changes.

Context size is a near-bound proxy (apo + measured reference ligand), NOT the
actual graph or peak of a randomly corrupted training state.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def measure(row):
    import torch
    import numpy as np
    from scipy.spatial import cKDTree
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    torch.set_num_threads(1)
    profile=json.loads((Path(row['root'])/'root_manifest.json').read_text())['profile']
    s=StrictPTV2Loader(row['root'],profile=profile).load_index(row['index'])
    x,y=s.inputs,s.targets
    chains=np.array(x['prot_res_chain']);ri=x['prot_atom_res_index'].numpy()
    ca=np.array([str(n)=='CA' for n in x['prot_atom_name']]);valid=y['target_prot_atom_valid'].bool().numpy()
    apo=x['prot_atom_pos_apo'].numpy();holo=y['target_prot_atom_pos_holo_aligned'].numpy()
    lig=y['target_lig_atom_pos_holo_apo'][y['target_lig_atom_valid'].bool()].numpy()
    heavy=x['prot_atom_is_heavy'].bool().numpy()
    reference_contact=valid&heavy
    d=cKDTree(lig).query(holo[reference_contact])[0]
    pocket=np.zeros(len(chains),dtype=bool);pocket[np.unique(ri[reference_contact][d<=8])]=True
    current_near=cKDTree(lig).query(apo)[0]<=12
    near=pocket.copy();near[np.unique(ri[current_near])]=True
    result=dict(id=row['id'],UID=row['sample_uid'],chain_n=len(set(chains)),residue_n=len(chains),
        ligand_atoms=len(lig),protein_atoms=len(apo),GT8_residues=int(pocket.sum()),
        near_bound_local_residue_proxy=int(near.sum()),near_bound_local_atom_proxy=int(near[ri].sum()),chains=[])
    for name in dict.fromkeys(chains):
        idx=ca&valid&(chains[ri]==name);error=np.linalg.norm(holo[idx]-apo[idx],axis=-1)
        resmask=chains==name;actions=x['prot_res_frame_action_valid'].bool().numpy()[resmask]
        result['chains'].append(dict(chain=str(name),n=int(resmask.sum()),valid_CA=len(error),
            shared_frame_CA_RMSD_A=float(np.sqrt(np.mean(error**2))) if len(error) else None,
            CA_displacement_gt1A=int((error>1).sum()),CA_displacement_gt2A=int((error>2).sum()),
            frame_action_n=int(actions.sum()),GT8_n=int((resmask&pocket).sum()),
            near_bound_local_proxy_n=int((resmask&near).sum())))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--uids',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ids=set(json.loads(a.uids.read_text()));controls={'1ew9','1dqx','6oxx','3vdc','7bka','3m3r','3n2c'}
    audit=Path('/data/exp/users/wuzheyu/outputs/evaluations/trunk_case_template_audit_20261110_1110/full_screen/cases.jsonl')
    rows=[]
    with audit.open() as f:
        for line in f:
            row=json.loads(line)
            if row['sample_uid'] in ids or row['id'] in controls:rows.append(row)
    a.output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:results=list(pool.map(measure,rows))
    (a.output/'cases.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(samples=len(results),quarantined=sum(x['UID'] in ids for x in results),NN_calls=0,CUDA=False)))
    for x in results:
        if x['id'] in controls:print(json.dumps(x))


if __name__=='__main__':main()
