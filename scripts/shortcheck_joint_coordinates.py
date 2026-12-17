"""Fixed-mapping evaluation/export only; references never enter optimization."""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np
import torch
from rdkit import Chem

R=Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016')
S=R/'shortcheck4_20261016_2124'
F=Path('/data/exp/users/wuzheyu/outputs/evaluations/dynamic_continuous_gpu3_20261015/source')
sys.path[:0]=[str(F),str(F/'scripts')]
from multiflowdock.data_v2.pose_quality import stable_core,quality_labels
from multiflowdock.models.terminal_complex_quality import chi_geometry
from multiflowdock.dynamic_v2.evaluation import _proper_kabsch,ligand_automorphism_permutations
torch.set_num_threads(1)


def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def finite(v):
    n=float(v)
    return n if math.isfinite(n) else None


def fit(p,l,ref,core):
    a,b=p[core].float(),ref[core].float()
    if any(float(torch.linalg.svdvals(z-z.mean(0))[1])<1e-3 for z in [a,b]):raise ValueError('DEGENERATE_CORE')
    rot,_=_proper_kabsch(a,b)
    return (p-a.mean(0))@rot.T+b.mean(0),(l-a.mean(0))@rot.T+b.mean(0)


def write_case(out,source,meta,mol,p,l,valid):
    from joint_methods_elements import atomic_number
    if out.exists():
        stored=np.load(out/'arrays.npz')
        assert np.array_equal(stored['protein'],p,equal_nan=True) and np.array_equal(stored['ligand'],l,equal_nan=True) and np.array_equal(stored['valid'],valid), 'EXISTING_EVALUATION_COPY_DIFFERS:'+str(out)
        return
    out.mkdir(parents=True,exist_ok=False)
    lookup={tuple(k):i for i,k in enumerate(meta['atom_keys'])}
    lines=[];previous=None
    for line in (source/'raw_protein.pdb').read_text().splitlines():
        if line[:6].strip() not in ['ATOM','HETATM']:continue
        if atomic_number(line[76:78].strip())==1:continue
        key=(line[21].strip(),int(line[22:26]),line[26].strip(),line[12:16].strip())
        if key not in lookup:continue
        i=lookup[key]
        if not valid[i]:continue
        if previous is not None and key[0]!=previous:lines.append('TER')
        lines.append(line[:30]+''.join('%8.3f'%v for v in p[i])+line[54:])
        previous=key[0]
    (out/'protein.pdb').write_text('\n'.join(lines)+'\nTER\nEND\n')
    m=Chem.Mol(mol);conf=Chem.Conformer(len(l))
    for i,v in enumerate(l):conf.SetAtomPosition(i,[float(x) for x in v])
    m.RemoveAllConformers();m.AddConformer(conf)
    with Chem.SDWriter(str(out/'ligand.sdf')) as w:w.write(m)
    np.savez_compressed(out/'arrays.npz',protein=np.asarray(p),ligand=np.asarray(l),valid=np.asarray(valid))
    original_heavy=meta.get('protein_heavy_mask',[True]*len(lookup))
    dump(out/'scope.json',dict(original_protein_array_atoms=len(lookup),original_protein_heavy_atoms=sum(original_heavy),observed_protein_heavy_atoms=int(valid.sum()),
        original_isotopic_H_not_exported=sum(not v for v in original_heavy),isotope_specific_physics='not studied; native ordinary H preparation',
        ligand_heavy_atoms=len(l),physical_scope='common original mapped heavy atoms; newly built terminal atoms absent from this public common-atom copy, retained in optimizer physical-system PDB',
        coordinates='no optimization, PDB rounding only, all old hydrogens stripped for uniform Peval',input=str(source)))


def evaluate(name, methods=None, extra_stages=None):
    from joint_methods_elements import load_meta
    start=time.monotonic();source=R/'inputs'/name;meta=load_meta(source)
    replay=torch.load(meta['replay_input'],map_location='cpu',weights_only=True);x=replay['inputs']
    y=torch.load(Path(meta['pt_directory'])/'target/target_graph.pt',map_location='cpu',weights_only=True)
    y.update(torch.load(Path(meta['pt_directory'])/'target/protein_endpoint_target.pt',map_location='cpu',weights_only=True))
    mol=Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0]
    permutations,truncated=ligand_automorphism_permutations(mol)
    if truncated:raise ValueError('SYMMETRY_ENUMERATION_TRUNCATED')
    refp=y['target_prot_atom_pos_holo_aligned'].float();refl=y['target_lig_atom_pos_holo_apo'].float()
    rv=y['target_prot_atom_valid'].bool()&torch.isfinite(refp).all(-1)
    apo=x['prot_atom_pos_apo'].float();core=stable_core(x,rv,allow_partial=True)
    ri=x['prot_atom_res_index'].long();heavy=torch.tensor(meta['protein_heavy_mask'],dtype=torch.bool) if 'protein_heavy_mask' in meta else x['prot_atom_is_heavy'].bool()
    near=(torch.cdist(refp,refl).amin(-1)<=5.)&rv&heavy
    pocket=torch.zeros(int(x['n_res']),dtype=torch.bool);pocket[ri[near]]=True
    atom_lookup={(int(ri[i]),n.strip()):i for i,n in enumerate(x['prot_atom_name'])}
    required_bb=[atom_lookup.get((r,n),-1) for r in pocket.nonzero().flatten().tolist() for n in ['N','CA','C','O']]
    bb=[i for i in required_bb if i>=0 and bool(rv[i])]
    bb_complete=len(bb)==len(required_bb) and bool(bb)
    quads=x['prot_chi_quad'].long();inp=x['prot_chi_input_valid'].bool();cr=x['prot_chi_res_index'].long()
    theta,cm=chi_geometry(refp,quads,rv,inp);period=x['prot_chi_period_rad'].float()
    required_chi=inp&pocket[cr];observed_chi=required_chi&cm
    symmetry={'ASP':[('OD1','OD2')],'GLU':[('OE1','OE2')],'ARG':[('NH1','NH2')],
              'VAL':[('CG1','CG2')],'LEU':[('CD1','CD2')],
              'PHE':[('CD1','CD2'),('CE1','CE2')],'TYR':[('CD1','CD2'),('CE1','CE2')]}
    sc_by_res={}
    for r in pocket.nonzero().flatten().tolist():
        ids=[i for i in range(len(ri)) if int(ri[i])==r and x['prot_atom_name'][i].strip() not in ['N','CA','C','O','OXT'] and heavy[i]]
        if ids:sc_by_res[r]=ids
    raw=np.load(source/'raw_arrays.npz');rawp=torch.tensor(raw['protein']);rawl=torch.tensor(raw['ligand'])
    stages=[('apo',apo,rawl,torch.isfinite(apo).all(-1)),('raw',rawp,rawl,torch.ones(len(rawp),dtype=torch.bool)),('holo',refp,refl,rv)]
    failures=[]
    for method in (methods if methods is not None else ['OpenMM','RosettaLigand','HADDOCK3']):
        candidates=[S/'results'/name/(method+'_retry1'),S/'results'/name/method]
        chosen=next((p for p in candidates if (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('status') in ['OPTIMIZED','OPTIMIZED_PARTIAL_PROTEIN']),None)
        if chosen is None:
            chosen=next((p for p in candidates if (p/'prepared_arrays.npz').exists()),None)
        for stage in ['prepared','optimized']:
            if chosen is None or not (chosen/(stage+'_arrays.npz')).exists():
                failures.append(dict(method=method,stage=stage,reason='NO_MAPPED_STAGE_OUTPUT'));continue
            v=np.load(chosen/(stage+'_arrays.npz'))
            valid=torch.tensor(v['protein_valid']).bool() if 'protein_valid' in v else torch.isfinite(torch.tensor(v['protein'])).all(-1)
            stages.append((method+'_'+stage,torch.tensor(v['protein']).float(),torch.tensor(v['ligand']).float(),valid))
    for stage,path in (extra_stages or []):
        v=np.load(path);p=torch.tensor(v['protein']).float()
        valid=torch.tensor(v['protein_valid']).bool() if 'protein_valid' in v else torch.isfinite(p).all(-1)
        stages.append((stage,p,torch.tensor(v['ligand']).float(),valid))
    out=S/'evaluation'/name;out.mkdir(parents=True,exist_ok=True);records=[]
    for stage,p,l,valid in stages:
        valid=valid&heavy
        # The stable-core INDEX SET is frozen once above, not selected from a candidate.
        if not bool(valid[core].all()):
            records.append(dict(stage=stage,error='FIXED_CORE_ATOM_MISSING',complete_original_heavy_mapping=False))
            write_case(out/stage,source,meta,mol,p.numpy(),l.numpy(),valid.numpy())
            continue
        pf,lf=fit(p,l,refp,core)
        raw_registered_p,raw_registered_l=fit(p,l,rawp,core)
        lab=quality_labels(x,y,l,p,valid,permutations,fit_mode='apo_dense_common_core')
        bberr=finite((pf[bb]-refp[bb]).square().sum(-1).mean().sqrt()) if bb else None
        angles,present=chi_geometry(p,quads,valid,inp)
        err=((angles-theta+period/2)%period-period/2).abs()*180/math.pi
        obs=observed_chi&present
        chi_res=[float(err[obs&(cr==r)].mean()) for r in pocket.nonzero().flatten().tolist() if bool((obs&(cr==r)).any())]
        chi_complete=bool(present[required_chi].all()) and bool(cm[required_chi].all())
        sc_values=[];sc_complete=True
        for r,ids in sc_by_res.items():
            if not bool((valid[ids]&rv[ids]).all()):sc_complete=False;continue
            alternatives=[ids]
            pairs=symmetry.get(meta['protein_resnames'][r],[])
            if pairs and all((r,a) in atom_lookup and (r,b) in atom_lookup for a,b in pairs):
                swap={}
                for a,b in pairs:
                    ia,ib=atom_lookup[(r,a)],atom_lookup[(r,b)];swap[ia]=ib;swap[ib]=ia
                alternatives.append([swap.get(i,i) for i in ids])
            sc_values.append(min(float((pf[ids]-refp[other]).square().sum(-1).mean().sqrt()) for other in alternatives))
        dp=(p-rawp).norm(dim=-1);dl=(l-rawl).norm(dim=-1)
        registered_dp=(raw_registered_p-rawp).norm(dim=-1)
        registered_dl=(raw_registered_l-rawl).norm(dim=-1)
        backbone=torch.tensor([n.strip() in ['N','CA','C','O'] for n in x['prot_atom_name']])&heavy
        sidechain=heavy&~backbone
        nonmobile=torch.tensor([int(r) not in set(meta['buffer_residues']) for r in ri])&heavy
        native_centered=stage.startswith('HADDOCK3') and stage.endswith('_optimized')
        row=dict(stage=stage,ligand_rmsd_corefit_a=lab['rmsd'],ligand_rmsd_fixed_apo_a=None if native_centered else lab['fixed_gauge_rmsd'],
            native_output_coordinate_ligand_rmsd_a=lab['fixed_gauge_rmsd'],
            fixed_apo_gauge_note='NA: native HADDOCK recenters whole complex; exact inverse transform not exported; use common core-fit primary' if native_centered else 'input apo gauge retained',
            pose_under2=lab['rmsd']<2.,bb_R5_rmsd_a=bberr if bb_complete else None,bb_R5_observed_rmsd_a=bberr,
            chi_R5_residue_macro_mae_deg=sum(chi_res)/len(chi_res) if chi_res and chi_complete else None,
            chi_R5_observed_macro_mae_deg=sum(chi_res)/len(chi_res) if chi_res else None,
            sidechain_R5_symmetry_residue_macro_rmsd_a=sum(sc_values)/len(sc_values) if sc_values and sc_complete else None,
            protein_raw_displacement_rms_a=finite(dp[heavy].square().mean().sqrt()),protein_raw_displacement_max_a=finite(dp[heavy].max()),
            protein_BB_raw_displacement_max_a=finite(dp[backbone].max()),protein_SC_raw_displacement_max_a=finite(dp[sidechain].max()) if sidechain.any() else None,
            distant_raw_displacement_max_a=finite(dp[nonmobile].max()) if nonmobile.any() else None,
            protein_raw_registered_displacement_rms_a=finite(registered_dp[heavy].square().mean().sqrt()),
            distant_raw_registered_displacement_max_a=finite(registered_dp[nonmobile].max()) if nonmobile.any() else None,
            ligand_raw_registered_displacement_rms_a=float(registered_dl.square().mean().sqrt()),
            ligand_raw_displacement_rms_a=float(dl.square().mean().sqrt()),ligand_raw_displacement_max_a=float(dl.max()),
            observed_chi=int(obs.sum()),required_chi=int(required_chi.sum()),complete_original_heavy_mapping=bool(valid[heavy].all()),
            original_protein_heavy_atoms=int(heavy.sum()),original_array_atoms=len(heavy),isotopic_H_not_in_public_heavy_scope=int((~heavy).sum()))
        records.append(row)
        write_case(out/stage,source,meta,mol,p.numpy(),l.numpy(),valid.numpy())
    result=dict(name=name,input=meta['candidate_file'],sample_uid=meta['sample_uid'],seed=meta['seed'],checkpoint_step=meta['checkpoint_step'],
        protocol='MFD-JointEval-v1 common original heavy scope; measured holo <=5A; same frozen apo-only core set',
        apo_baseline='apo protein paired with this raw candidate ligand; apo pose fields are not an initial ligand seed baseline',
        core_indices=core.tolist(),pocket_R5_residue_indices=pocket.nonzero().flatten().tolist(),
        bb_required=len(required_bb),bb_observed=len(bb),bb_reference_complete=bb_complete,
        chi_required=int(required_chi.sum()),chi_reference_observed=int(observed_chi.sum()),
        sc_required_residues=len(sc_by_res),symmetry_permutations=len(permutations),records=records,missing_stages=failures,
        wall_seconds=time.monotonic()-start)
    current=out/'coordinates.json'
    if current.exists() and not (out/'coordinates_initial_topoaa_label.json').exists():
        (out/'coordinates_initial_topoaa_label.json').write_bytes(current.read_bytes())
    dump(current,result);print(name,'COORDINATES',len(records),flush=True)


if __name__=='__main__':
    errors=[]
    for name in ['1ecv_00','1ela_02','1ebw_00','1ewj_02']:
        try:evaluate(name)
        except Exception as e:
            import traceback
            errors.append(dict(name=name,error=str(e),traceback=traceback.format_exc()))
    dump(S/'evaluation/coordinate_errors.json',errors)
