"""Review three explicit four-instance PTs against official mmCIF coordinates.

No PT changes. Source-selected references are loss/evaluation metadata only.
Checks thresholds are fixed before reading results, not fitted to model scores.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-cache',type=Path);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import torch
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_dp53 import build_pocket_targets
    from multiflowdock.train.static_instance_policy import validate_input_policy,PROTOCOL
    torch.set_num_threads(1)
    limits=dict(source_to_PT_CA_RMSD_A=.02,original_ligand_RMSD_A=.02,
                alternate_ligand_RMSD_A=1.,alternate_pocket_IoU=.85,
                INPUT_residue_max_A=.02,INPUT_atom_max_A=.02)
    (out/'limits.json').write_text(json.dumps(limits,indent=2))
    old=Path('/data/exp/users/wuzheyu/outputs/evaluations/equivalent_site_current38817_audit_20261115_v2')
    rows=[r for r in json.loads((old/'verified_tight_cases.json').read_text()) if r['id'] in ('3vdc','3vdb','3muz')]
    policies={};reports=[];panel=[]
    def fit(a,b):
        u,_,vh=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));d=np.eye(3);d[-1,-1]=np.linalg.det(u@vh)
        rr=u@d@vh;tt=b.mean(0)-a.mean(0)@rr;return rr,tt,float(np.sqrt(((a@rr+tt-b)**2).sum(-1).mean()))
    def assignment(a,b):
        if len(a)!=len(b):return float('inf')
        costs=((a[:,None]-b[None,:])**2).sum(-1);i,j=linear_sum_assignment(costs)
        return float(np.sqrt(costs[i,j].mean()))
    for row in rows:
        id=row['id'];url=f'https://files.rcsb.org/download/{id.upper()}.cif'
        path=out/(id+'.cif');cached=args.source_cache/(id+'.cif') if args.source_cache else None
        path.write_bytes(cached.read_bytes() if cached is not None and cached.exists() else urllib.request.urlopen(url,timeout=60).read())
        cif=MMCIF2Dict(str(path));columns={k.split('.',1)[1]:v for k,v in cif.items() if k.startswith('_atom_site.')}
        protein={};ligands=defaultdict(dict)
        for i in range(len(columns['id'])):
            if columns.get('pdbx_PDB_model_num',['1']*len(columns['id']))[i]!='1':continue
            if columns['type_symbol'][i] in ('H','D'):continue
            if columns['label_alt_id'][i] not in ('.','?','A'):continue
            xyz=np.array([float(columns[k][i]) for k in ('Cartn_x','Cartn_y','Cartn_z')])
            chain=columns['auth_asym_id'][i];seq=columns['auth_seq_id'][i];ic=columns['pdbx_PDB_ins_code'][i]
            ic='_' if ic in ('.','?','') else ic
            name=columns['auth_atom_id'][i];comp=columns['label_comp_id'][i]
            if columns['group_PDB'][i]=='ATOM':protein[(chain,seq,ic,name)]=xyz
            elif comp not in ('HOH','DMS','MG','NA'):
                ligands[(comp,chain,seq,ic)][name]=(xyz,columns['type_symbol'][i])
        profile=json.loads((Path(row['root'])/'root_manifest.json').read_text())['profile']
        raw=StrictPTV2Loader(row['root'],profile=profile).load_index(row['index']);x=raw.inputs
        packed=collate_strict_pt_v2([raw]);y=packed.targets;t=build_pocket_targets(packed.inputs,y)
        directory=Path(row['root'])/'samples'/id
        provenance=torch.load(directory/'target/alignment_target_provenance.pt',map_location='cpu',weights_only=False)
        mapping=provenance['target_mapped_holo_res_keys']
        source=[];dest=[]
        for i,(ri,name) in enumerate(zip(x['prot_atom_res_index'].tolist(),x['prot_atom_name'])):
            if name!='CA' or not bool(y['target_prot_atom_valid'][i]) or not mapping[ri]:continue
            chain,seq,ic=mapping[ri].split(':');key=(chain,seq,ic,'CA')
            if key in protein:source.append(protein[key]);dest.append(y['target_prot_atom_pos_holo_aligned'][i].numpy())
        if len(source)<.9*row.get('n_res',len(x['prot_res_pos'])):raise ValueError('SOURCE_CA_COVERAGE_LOW:'+id)
        rr,tt,ca=fit(np.array(source),np.array(dest))
        if ca>limits['source_to_PT_CA_RMSD_A']:raise ValueError('SOURCE_CA_FRAME_MISMATCH:'+id+':'+str(ca))
        reference=y['target_lig_atom_pos_holo_apo'].numpy()
        candidates=[]
        for key,atoms in ligands.items():
            if len(atoms)==len(reference):
                coords=np.array([v[0] for v in atoms.values()])@rr+tt
                candidates.append((assignment(reference,coords),key,coords,atoms))
        error,key,_,_=min(candidates,key=lambda a:a[0]);comp=key[0]
        if error>limits['original_ligand_RMSD_A']:raise ValueError('PT_TARGET_LIGAND_NOT_SOURCE_INSTANCE:'+id)
        instances=[a for a in candidates if a[1][0]==comp]
        if len(instances)<4:raise ValueError('SOURCE_LESS_THAN_FOUR_COMPLETE_SAME_CCD_INSTANCES:'+id)
        atomsets=[set((k,v[1]) for k,v in a[3].items()) for a in instances]
        if any(v!=atomsets[0] for v in atomsets):raise ValueError('SOURCE_INSTANCE_ATOM_CHEMISTRY_DIFFERS:'+id)
        # Source assembly must actually include all four input-matched protein
        # chains and their complete ligand instances, not four images in unrelated assemblies.
        assemblies=list(zip(cif['_pdbx_struct_assembly_gen.assembly_id'],cif['_pdbx_struct_assembly_gen.oper_expression'],cif['_pdbx_struct_assembly_gen.asym_id_list']))
        source_labels=set(columns['label_asym_id'][i] for i in range(len(columns['id']))
            if columns['auth_asym_id'][i] in {k[1][1] for k in instances} and columns['group_PDB'][i]=='ATOM')
        ligand_labels=set(columns['label_asym_id'][i] for i in range(len(columns['id'])) if columns['label_comp_id'][i]==comp)
        matching=[a for a in assemblies if source_labels|ligand_labels <= set(a[2].split(','))]
        if not matching:raise ValueError('FOUR_INSTANCES_NOT_IN_SAME_DECLARED_ASSEMBLY:'+id)
        assembly=id+':assembly:'+matching[0][0]
        apo=x['prot_res_pos'].double().numpy();target_center=apo[t.pocket.numpy()].mean(0)
        operations=[dict(id='original',source_to_instance=list(range(len(apo))))]
        keys=[(str(c),int(s),str(ic)) for c,s,ic in zip(x['prot_res_chain'],x['prot_res_resseq'],x['prot_res_icode'])]
        lookup={key:i for i,key in enumerate(keys)}
        for i,alt in enumerate(row['alternatives']):
            p=[lookup[(alt['chain_map'][c],s,ic)] for c,s,ic in keys]
            operations.append(dict(id='instance_'+str(i+1),source_to_instance=p))
        records=[];used=set()
        heavy=x['prot_atom_is_heavy'].bool().numpy();valid=y['target_prot_atom_valid'].bool().numpy()&heavy
        endpoint=y['target_prot_atom_pos_holo_aligned'].numpy();atomri=x['prot_atom_res_index'].numpy()
        for op in operations:
            p=np.array(op['source_to_instance']);r2,t2,_=fit(apo,apo[p])
            projected=reference@r2+t2
            best=min(instances,key=lambda a:assignment(projected,a[2]));e=assignment(projected,best[2])
            if best[1] in used or e>limits['alternate_ligand_RMSD_A']:raise ValueError('SOURCE_INSTANCE_MAP_NOT_UNIQUE_OR_GEOMETRICALLY_COMPATIBLE:'+id+':'+str(e))
            used.add(best[1]);actual=np.zeros(len(apo),dtype=bool)
            distance=cKDTree(best[2]).query(endpoint[valid])[0];actual[np.unique(atomri[valid][distance<=8])]=True
            mapped=t.pocket.numpy()[np.argsort(p)]
            iou=float((actual&mapped).sum()/max(1,(actual|mapped).sum()))
            if iou<limits['alternate_pocket_IoU']:raise ValueError('MEASURED_POCKET_DIFFERS_FROM_MAPPED_REFERENCE:'+id+':'+str(iou))
            site=':'.join(best[1]);op['site_id']=site
            op['measured_source']=dict(assembly_id=assembly,ligand_identity=comp,
                ligand_instance=site,site_id=site)
            records.append(dict(map_id=op['id'],source_instance=site,ligand_RMSD_A=e,measured_pocket_n=int(actual.sum()),mapped_pocket_n=int(mapped.sum()),IoU=iou))
        policy=dict(protocol=PROTOCOL,sample_uid=row['sample_uid'],build_uid=row['source_build_uid'],status='source_supported',
            evidence=[str(path),str(out/'review.json')],reviewed_by='Plus source-coordinate audit 2026-11-16',
            source_instance_evidence=[url,'PT target and all four measured ligand instances coordinate-matched in same declared assembly'],
            geometry_limits_A=dict(residue_max=.02,atom_max=.02),references=operations)
        trainrow=dict(UID=row['sample_uid'],id=id,root=row['root'],input_index=row['index'],build_uid=row['source_build_uid'],
            actual_chain_n=4,n_res=len(apo),ligand_heavy_atoms=len(reference))
        validation=validate_input_policy(policy,x,trainrow)
        reports.append(dict(id=id,source=url,source_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_CA_n=len(source),source_CA_RMSD_A=ca,original_ligand_RMSD_A=error,component=comp,assembly=assembly,
            source_same_chemical_instances=len(instances),selected_corresponding_instances=len(used),
            reference_operations=records,policy_checks=validation['diagnostics'],
            limitation='mapped reference supervision approximates measured site geometry; not atomically identical conformations or affinity equivalence'))
        policies[row['sample_uid']]=policy;panel.append(trainrow)
        (out/'review.json').write_text(json.dumps(reports,indent=2));print('REVIEW_PASS',id,json.dumps(reports[-1]),flush=True)
    (out/'policies.json').write_text(json.dumps(policies,indent=2));(out/'panel3.json').write_text(json.dumps(dict(training=panel),indent=2))
    (out/'completion.json').write_text(json.dumps(dict(status='SOURCE_SUPPORTED',samples=len(panel),NN_calls=0,PT_changes=0)))


if __name__=='__main__':main()
