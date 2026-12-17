"""Resolve clear same-PDB holo conflicts, without filtering on apo similarity.

Different apo PTs remain. Compare only repeated PDB entries, ignoring charge,
aromaticity notation and atom ordering in the coarse ligand connectivity check.
Prefer the official PDBbind ligand, then the more completely observed holo.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
import torch
from Bio import Align
from scipy.spatial import cKDTree


def coarse_molecule(mol, order=None):
    if mol is None:
        raise ValueError('UNREADABLE_LIGAND_STRUCTURE')
    order = order if order is not None else [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    out=Chem.RWMol(); mapping={}
    for old in order:
        atom=Chem.Atom(mol.GetAtomWithIdx(int(old)).GetAtomicNum()); atom.SetNoImplicit(True)
        mapping[int(old)]=out.AddAtom(atom)
    for bond in mol.GetBonds():
        a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if a in mapping and b in mapping:out.AddBond(mapping[a],mapping[b],Chem.BondType.SINGLE)
    result=out.GetMol(); result.UpdatePropertyCache(strict=False)
    return result,Chem.MolToSmiles(result,canonical=True,isomericSmiles=False)


def fit(source,target):
    source=np.asarray(source); target=np.asarray(target)
    a,b=source.mean(0),target.mean(0)
    u,_,v=np.linalg.svd((source-a).T@(target-b))
    if np.linalg.det(u@v)<0:u[:,-1]*=-1
    rotation=u@v; translation=b-a@rotation
    rmsd=float(np.sqrt(np.mean(np.sum((source@rotation+translation-target)**2,axis=-1))))
    return rotation,translation,rmsd


def holo_pairs(item, reference):
    """Compare observed holo sequences, not cache-local author numbering.

    Native-coordinate anchors disambiguate equivalent/renamed chains. A unique
    high-identity sequence alignment extends those anchors to differing atoms.
    Uncertain correspondences are not grounds for excluding a formal PT.
    """
    def chains(x):
        out=defaultdict(list)
        for key in x['ca']:
            out[key.split(':')[0]].append(key)
        return out
    source, target=chains(item), chains(reference)
    sk=list(item['ca']); tk=list(reference['ca'])
    sx=np.array([item['native_ca'][k] for k in sk]); tx=np.array([reference['native_ca'][k] for k in tk])
    distances, nearest=cKDTree(tx).query(sx)
    _, reverse=cKDTree(sx).query(tx)
    anchors=[(sk[i],tk[j]) for i,(distance,j) in enumerate(zip(distances,nearest))
             if distance < .02 and reverse[j]==i and item['resname'][sk[i]]==reference['resname'][tk[j]]]
    # Near-complete identical deposited coordinates are stronger evidence than
    # a sequence alignment that may attach unmatched terminal fragments wrongly.
    if len(anchors)>=10 and len(anchors)>=.95*min(len(sk),len(tk)):
        return anchors,'near_complete_identical_native_holo_coordinates'
    votes=Counter((s.split(':')[0],t.split(':')[0]) for s,t in anchors)
    aligner=Align.PairwiseAligner(mode='global',match_score=2,mismatch_score=-1,open_gap_score=-3,extend_gap_score=-.1)
    pairs=[]; used=set()
    aa={'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M'}
    for schain, keys in source.items():
        candidates=sorted([(votes[schain,t],t) for t in target if t not in used],reverse=True)
        if not candidates:continue
        if candidates[0][0]>=3 and (len(candidates)==1 or candidates[0][0]>candidates[1][0]):
            tchain=candidates[0][1]
        elif schain in target and schain not in used:
            tchain=schain
        else:continue
        other=target[tchain]
        seq=''.join(aa.get(item['resname'][k],'X') for k in keys)
        tseq=''.join(aa.get(reference['resname'][k],'X') for k in other)
        results=iter(aligner.align(seq,tseq)); first=next(results,None); second=next(results,None)
        if first is None or (second is not None and not np.array_equal(first.indices,second.indices)):continue
        proposed=[(keys[i],other[j]) for i,j in first.indices.T if i>=0 and j>=0]
        if not proposed:continue
        identity=sum(item['resname'][s]==reference['resname'][t] for s,t in proposed)/len(proposed)
        chain_anchors=[p for p in anchors if p[0] in keys and p[1] in other]
        supported=(len(chain_anchors)>=3 and sum(p in set(proposed) for p in chain_anchors)/len(chain_anchors)>=.9)
        if identity>=.95 and (supported or (identity>=.99 and len(proposed)>=.95*min(len(keys),len(other)))):
            pairs.extend(proposed);used.add(tchain)
    if len(pairs)>=10:return pairs,'unique_observed_sequence_alignment'
    return anchors,'native_coordinate_anchors_only'


def official_pose_rmsd(item, molecules):
    values=[]
    for mol in molecules:
        coarse,signature=coarse_molecule(mol)
        if signature!=item['signature']:continue
        coords=mol.GetConformer().GetPositions()[[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]]
        mappings=coarse.GetSubstructMatches(item['mol'],uniquify=False,maxMatches=2048)
        if mappings:
            values.append(min(float(np.sqrt(np.mean(np.sum((item['native_ligand']-coords[list(m)])**2,axis=1)))) for m in mappings))
    return min(values) if values else None


def descriptor(row,roots):
    root=Path(row['pt_root'])
    if str(root) not in roots:
        roots[str(root)]=json.loads((root/'root_manifest.json').read_text())
    rm=roots[str(root)]; sample=rm['samples'][row['pt_index']]; directory=root/'samples'/sample['sample_directory']
    aid=Path(rm['aidocking_root'].replace('/home/dataset-local/data_local/wuzheyu/','/data/fast2/users/wuzheyu/'))/'samples'/sample['sample_directory']
    graph=torch.load(directory/'input/graph.pt',map_location='cpu',weights_only=True)
    target=torch.load(directory/'target/target_graph.pt',map_location='cpu',weights_only=True)
    protein=torch.load(directory/'input/protein_atom_input.pt',map_location='cpu',weights_only=True)
    endpoint=torch.load(directory/'target/protein_endpoint_target.pt',map_location='cpu',weights_only=True)
    alignment=torch.load(directory/'target/alignment_target_provenance.pt',map_location='cpu',weights_only=True)
    # PT canonical indices refer to the identity artifact, not an independently
    # ordered source target SDF. Coordinates below already use PT canonical order.
    mol=Chem.MolFromMolFile(str(aid/'input/ligand_identity.sdf'),sanitize=False,removeHs=False,strictParsing=False)
    order=torch.as_tensor(graph['ligand_canonical_heavy_to_artifact_atom']).tolist()
    molecule,signature=coarse_molecule(mol,order)
    ligand=torch.as_tensor(target['target_lig_atom_pos_holo_apo']).numpy()
    if molecule.GetNumAtoms()!=len(ligand) or not np.isfinite(ligand).all():
        raise ValueError('LIGAND_ATOM_ORDER_OR_GEOMETRY_INVALID')
    keys=alignment['target_mapped_holo_res_keys']; ca={}; resname={}
    for i,(name,res) in enumerate(zip(protein['prot_atom_name'],protein['prot_atom_res_index'])):
        if str(name).strip()=='CA' and bool(endpoint['target_prot_atom_valid'][i]):
            key=keys[int(res)]
            if key:
                ca[str(key)]=torch.as_tensor(endpoint['target_prot_atom_pos_holo_aligned'][i]).numpy()
                resname[str(key)]=str(protein['prot_res_resname'][int(res)])
    if not ca or not all(np.isfinite(x).all() for x in ca.values()):
        raise ValueError('HOLO_CA_INVALID')
    rotation=torch.as_tensor(alignment['target_alignment_R']).numpy()
    translation=torch.as_tensor(alignment['target_alignment_t']).numpy()
    return dict(mol=molecule,signature=signature,ligand=ligand,ca=ca,resname=resname,
                native_ligand=(ligand-translation)@rotation,
                native_ca={k:(v-translation)@rotation for k,v in ca.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--official-molecules',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--clear-rmsd-a',type=float,default=2.)
    a=ap.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    RDLogger.DisableLog('rdApp.*'); torch.set_num_threads(2)
    manifest=json.loads(a.manifest.read_text())
    with gzip.open(a.official_molecules,'rt',encoding='utf8') as f:official=json.load(f)
    signatures=defaultdict(set); molecules=defaultdict(list)
    for row in official['rows']:
        for ligand in row['ligand_files']:
            try:
                mol=Chem.MolFromMolBlock(ligand['molblock'],sanitize=False,removeHs=False,strictParsing=False)
                signatures[row['pdb']].add(coarse_molecule(mol)[1])
                molecules[row['pdb']].append(mol)
            except (ValueError,RuntimeError):pass
    groups=defaultdict(list)
    for row in manifest['rows']:groups[row['pdb']].append(row)
    retained=[]; decisions=[]; stats=Counter(); roots={}
    for number,(pdb,rows) in enumerate(sorted(groups.items()),1):
        if len(rows)==1:
            retained.extend(rows);stats['single_pt_pdb']+=1;continue
        versions=[]
        for row in rows:
            try:
                item=descriptor(row,roots)
                item['row']=row;item['official_match']=item['signature'] in signatures[pdb]
                item['official_pose_rmsd_a']=official_pose_rmsd(item,molecules[pdb])
                versions.append(item)
            except (ValueError,RuntimeError,KeyError,FileNotFoundError) as exc:
                # A failed comparison is not evidence that a formal PT is wrong.
                retained.append(row);stats['comparison_unavailable_retained']+=1
                decisions.append(dict(pdb=pdb,sample_uid=row['sample_uid'],pt_root=row['pt_root'],action='retain_comparison_unavailable',reason=str(exc)))
        if not versions:continue
        reference=max(versions,key=lambda x:(x['official_match'],x['official_pose_rmsd_a'] is not None and x['official_pose_rmsd_a']<.5,len(x['ca'])))
        trusted=reference['row']
        unresolvable_ligands=len({x['signature'] for x in versions})>1 and bool(signatures[pdb]) and not any(x['official_match'] for x in versions)
        for item in versions:
            row=item['row']; reason=None; comparison={}
            if unresolvable_ligands:
                reason='conflicting_ligand_versions_none_correspond_to_label_source'
            elif item['signature']!=reference['signature']:
                if reference['official_match']:
                    reason='different_ligand_connectivity_from_official_pdbbind_matched_reference'
                else:
                    stats['unresolved_ligand_conflict_retained']+=1
                    comparison['unresolved_ligand_conflict']=True
            elif item is not reference:
                pairs,method=holo_pairs(item,reference)
                comparison['common_holo_ca']=len(pairs);comparison['protein_correspondence']=method
                if len(pairs)>=10:
                    rotation,translation,rmsd=fit([item['ca'][s] for s,t in pairs],[reference['ca'][t] for s,t in pairs])
                    mappings=reference['mol'].GetSubstructMatches(item['mol'],uniquify=False,maxMatches=2048)
                    comparison['protein_ca_rmsd_a']=rmsd
                    if mappings:
                        ligand=item['ligand']@rotation+translation
                        ligand_rmsd=min(float(np.sqrt(np.mean(np.sum((ligand-reference['ligand'][list(mapping)])**2,axis=-1)))) for mapping in mappings)
                        comparison['ligand_protein_aligned_rmsd_a']=ligand_rmsd
                        if len(mappings)<2048 and (rmsd>a.clear_rmsd_a or ligand_rmsd>a.clear_rmsd_a):
                            reason='clear_holo_geometry_conflict_keep_official_or_more_complete_holo_reference'
                    else:stats['atom_mapping_comparison_unavailable']+=1
                else:stats['insufficient_shared_holo_ca_retained']+=1
            if reason:
                stats['excluded_'+reason]+=1
            else:
                retained.append(row);stats['duplicate_pdb_pt_retained']+=1
            decisions.append(dict(pdb=pdb,pt_root=row['pt_root'],pt_index=row['pt_index'],sample_uid=row['sample_uid'],
                action='exclude_from_new_training_manifest' if reason else 'retain',reason=reason,
                reference_pt_root=trusted['pt_root'],reference_pt_index=trusted['pt_index'],
                reference_official_ligand_match=reference['official_match'],
                official_native_pose_rmsd_a=item['official_pose_rmsd_a'],
                reference_official_native_pose_rmsd_a=reference['official_pose_rmsd_a'],
                reference_observed_holo_ca=len(reference['ca']),**comparison))
        if number%250==0:print('[HOLO_CHECK]',number,len(groups),'retained=',len(retained),'stats=',dict(stats),flush=True)
    retained.sort(key=lambda r:(r['pt_root'],r['pt_index']))
    manifest['rows']=retained
    manifest['duplicate_policy']='retain_remaining_rows_after_recorded_holo_conflict_review'
    manifest['holo_duplicate_policy']=dict(clear_rmsd_a=a.clear_rmsd_a,reference='official_pdbbind_coarse_ligand_connectivity_then_native_pose_agreement_then_observed_holo_CA_count',
        ligand_comparison='element_connectivity_only_no_charge_aromaticity_stereochemistry_gate',
        unresolvable_comparisons='retained_and_explicitly_reported',apo_similarity_used=False,
        official_molecules=str(a.official_molecules),
        official_molecules_sha256=hashlib.sha256(a.official_molecules.read_bytes()).hexdigest())
    report=dict(input_samples=sum(len(v) for v in groups.values()),training_pt_count=len(retained),
        unique_pdb_count=len({r['pdb'] for r in retained}),endpoints=dict(Counter(r['endpoint'] for r in retained)),
        relations=dict(Counter(r['relation'] for r in retained)),stats=dict(stats),
        input_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        all_rows_training=True,validation_samples=0,test_samples=0)
    a.output_dir.mkdir(parents=True)
    for name,obj in [('manifest.json',manifest),('summary.json',report),('holo_comparisons.json',decisions)]:
        (a.output_dir/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
