#!/usr/bin/env python3
"""Reproduce the immutable legacy torsion baseline without changing code/data."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import argparse, json, platform
import numpy as np, torch
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors
from multiflowdock.chemistry.ligand import ROTATABLE_BOND_SMARTS, rotatable_bonds, build_torsion_groups, torsion_dihedral_quads
from multiflowdock.geometry.torsion import apply_torsions
from multiflowdock.geometry.torsion_torch import apply_torsions_inplace
from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy, wrap_to_pi


def embed(smiles):
    m=Chem.AddHs(Chem.MolFromSmiles(smiles)); p=AllChem.ETKDGv3(); p.randomSeed=20260803; AllChem.EmbedMolecule(m,p); AllChem.MMFFOptimizeMolecule(m,maxIters=200); return Chem.RemoveHs(m)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output','--out',dest='output',type=Path,required=True); args=ap.parse_args()
    molecules={}
    for name,s in [('butane','CCCC'),('amide','CCNC(=O)C'),('ester','CCOC(=O)C')]:
        no=Chem.MolFromSmiles(s); ex=Chem.AddHs(Chem.MolFromSmiles(s))
        def counts(m): return {'legacy_bonds':[list(sorted(x)) for x in rotatable_bonds(m)],'public_strict_count':int(rdMolDescriptors.CalcNumRotatableBonds(m,rdMolDescriptors.NumRotatableBondsOptions.Strict)),'public_strict_linkages_count':int(rdMolDescriptors.CalcNumRotatableBonds(m,rdMolDescriptors.NumRotatableBondsOptions.StrictLinkages))}
        molecules[name]={'smiles':s,'no_h':counts(no),'explicit_h':counts(ex)}
    m=embed('CCCC'); xyz=np.asarray(m.GetConformer().GetPositions(),dtype=np.float64); groups=build_torsion_groups(m,rotatable_bonds(m)); quads=torsion_dihedral_quads(m,groups); bonds=np.asarray([g.bond for g in groups],dtype=np.int64); angle=np.asarray([10.0]); theta0,_=signed_dihedral_from_coords_numpy(xyz,quads)
    n=apply_torsions(xyz,[g.group for g in groups],angle,torsion_bonds=bonds); theta_n,_=signed_dihedral_from_coords_numpy(n,quads)
    t=torch.tensor(xyz,dtype=torch.float64); gt=torch.zeros(sum(len(g.group) for g in groups),dtype=torch.long); gi=[]
    pos=0
    for k,g in enumerate(groups): gt[pos:pos+len(g.group)]=k; gi.extend(g.group); pos+=len(g.group)
    apply_torsions_inplace(t,torch.tensor(bonds),gt,torch.tensor(gi),torch.tensor(np.deg2rad(angle),dtype=torch.float64)); theta_t,_=signed_dihedral_from_coords_numpy(t.numpy(),quads)
    deg=t.clone(); a,b=map(int,bonds[0]); deg[b]=deg[a]; before=deg.clone(); apply_torsions_inplace(deg,torch.tensor(bonds),gt,torch.tensor(gi),torch.tensor([0.3],dtype=torch.float64))
    empty=t.clone(); before_empty=empty.clone(); apply_torsions_inplace(empty,torch.tensor(bonds),torch.zeros(0,dtype=torch.long),torch.zeros(0,dtype=torch.long),torch.tensor([0.3],dtype=torch.float64))
    report={'runtime':{'python':platform.python_version(),'rdkit':str(rdBase.rdkitVersion),'torch':str(torch.__version__)},'legacy_rotatable_bond_smarts':str(ROTATABLE_BOND_SMARTS),'private_smarts_available':bool(getattr(rdMolDescriptors,'_CalcNumRotatableBonds_smarts',None)),'molecules':molecules,'signed_update':{'requested_delta_rad':float(np.deg2rad(10.0)),'legacy_numpy_observed_delta_rad':float(wrap_to_pi(theta_n[0]-theta0[0])),'legacy_torch_observed_delta_rad':float(wrap_to_pi(theta_t[0]-theta0[0]))},'silent_noop':{'degenerate_axis_max_abs_change':float(torch.max(torch.abs(deg-before)).item()),'empty_group_max_abs_change':float(torch.max(torch.abs(empty-before_empty)).item())},'code_evidence':{'legacy_enumerator':'multiflowdock/chemistry/ligand.py::rotatable_bonds','legacy_numpy_updater':'multiflowdock/geometry/torsion.py::apply_torsions','legacy_torch_updater':'multiflowdock/geometry/torsion_torch.py::apply_torsions_inplace','fullpose_target':'multiflowdock/train/trainer_se3torsion_fm.py::_build_rdkit_torsion_fullpose_delta_v2','loss_mask':'multiflowdock/train/trainer_se3torsion_fm.py torsion_loss_use_valid_mask'}}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n'); print(args.output)
if __name__=='__main__': main()

