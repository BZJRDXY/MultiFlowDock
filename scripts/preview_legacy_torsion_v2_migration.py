#!/usr/bin/env python3
"""Preview a legacy→V2 torsion migration; never rewrites the legacy graph/PT."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import argparse, json
import torch
from rdkit import Chem
from multiflowdock.chemistry.torsion_v2.enumeration import comparison_payload
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.chemistry.torsion_v2.validator import validate_torsion_topology_strict


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--identity-sdf',type=Path,required=True); ap.add_argument('--legacy-graph',type=Path); ap.add_argument('--report','--report-out',dest='report',type=Path,required=True); ap.add_argument('--candidate-sidecar','--candidate-sidecar-out',dest='candidate_sidecar',type=Path); args=ap.parse_args()
    identity=args.identity_sdf.resolve(); report=args.report.resolve(); legacy=args.legacy_graph.resolve() if args.legacy_graph else None; side=args.candidate_sidecar.resolve() if args.candidate_sidecar else None
    for output in (report,side):
        if output is not None and output in {identity,legacy}:
            raise ValueError('output path must not overwrite an input')
    mol=next(m for m in Chem.SDMolSupplier(str(identity),removeHs=False,sanitize=True) if m is not None)
    heavy,top=build_torsion_v2_topology(mol); validation=validate_torsion_topology_strict(heavy,top)
    legacy_payload=torch.load(legacy,map_location='cpu',weights_only=False) if legacy else None
    old_bonds=[]
    if isinstance(legacy_payload,dict) and 'rotatable_bonds' in legacy_payload:
        old_bonds=torch.as_tensor(legacy_payload['rotatable_bonds']).reshape(-1,2).tolist()
    payload={'mode':'READ_ONLY_MIGRATION_PREVIEW','identity_sdf':str(identity),'legacy_graph':str(legacy) if legacy else None,'legacy_rotatable_bonds':old_bonds,'enumeration':comparison_payload(heavy),'v2_topology':top.payload(),'validation':validation.payload(),'legacy_rewritten':False}
    report.parent.mkdir(parents=True,exist_ok=True); report.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    if side is not None:
        side.parent.mkdir(parents=True,exist_ok=True); torch.save(top.tensor_payload(),side)
    print(report)
if __name__=='__main__': main()

