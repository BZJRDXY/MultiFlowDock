#!/usr/bin/env python3
"""Run deterministic tests and emit measured numerical tolerances."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import argparse, json, subprocess
import numpy as np, torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolTransforms
from multiflowdock.chemistry.torsion_v2.conformer import CanonicalConformerProtocol, build_canonical_conformer_candidate
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.chemistry.torsion_v2.reachability import measure_reachability, ReachabilityProtocol
from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy, apply_torsion_v2_torch


def rdkit_apply(mol, xyz, topology, angles):
    work=Chem.Mol(mol); work.RemoveAllConformers(); c=Chem.Conformer(work.GetNumAtoms())
    for i,p in enumerate(xyz): c.SetAtomPosition(i,tuple(map(float,p)))
    work.AddConformer(c); conf=work.GetConformer()
    for tid in sorted(range(len(topology.actions)),key=lambda i:topology.actions[i].apply_order):
        q=topology.actions[tid].quad
        rdMolTransforms.SetDihedralRad(conf,*q,rdMolTransforms.GetDihedralRad(conf,*q)+float(angles[tid]))
    return np.asarray(conf.GetPositions(),dtype=np.float64)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output','--metrics-out',dest='output',type=Path,required=True); args=ap.parse_args()
    proc=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests/torsion_v2','-p','test_*.py','-v'],text=True,capture_output=True)
    metrics={"unittest_returncode":proc.returncode,"unittest_stdout":proc.stdout,"unittest_stderr":proc.stderr,"rdkit_version":str(rdBase.rdkitVersion),"torch_version":str(torch.__version__),"cases":{}}
    for name,smiles,angles in [('single','CCCC',[0.25]),('nested','CCCCC',[0.4,-0.7]),('disjoint','CCc1ccccc1CC',[0.35,-0.55])]:
        mol,top=build_torsion_v2_topology(Chem.MolFromSmiles(smiles)); seed=build_canonical_conformer_candidate(mol,protocol=CanonicalConformerProtocol(num_confs=4,random_seed=20260803)).xyz; a=np.asarray(angles)
        n,nr=apply_torsion_v2_numpy(seed,top,a,strict=True); t,tr=apply_torsion_v2_torch(torch.tensor(seed,dtype=torch.float64),top,torch.tensor(a,dtype=torch.float64),strict=True); r=rdkit_apply(mol,seed,top,a)
        restored,_=apply_torsion_v2_numpy(n,top,a,strict=True,inverse=True)
        reach=measure_reachability(mol,top,seed,n,protocol=ReachabilityProtocol(optimizer_n_starts=1,optimizer_maxiter=20,symmetry_max_matches=32))
        metrics['cases'][name]={"numpy_torch_max_abs":float(np.max(np.abs(n-t.numpy()))),"numpy_rdkit_max_abs":float(np.max(np.abs(n-r))),"inverse_max_abs":float(np.max(np.abs(restored-seed))),"torsion_order_max_abs":float(reach.torsion_order_error),"bond_length_max_abs":float(reach.bond_length_max_abs_error),"bond_angle_max_abs_rad":float(reach.bond_angle_max_abs_error_rad),"centroid_shift_none":float(np.linalg.norm(n.mean(0)-seed.mean(0))),"numpy_report":nr.payload(),"torch_report":tr.payload()}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(metrics,indent=2,sort_keys=True)+'\n')
    print(args.output)
    if proc.returncode: print(proc.stdout); print(proc.stderr,file=sys.stderr); raise SystemExit(proc.returncode)
if __name__=='__main__': main()

