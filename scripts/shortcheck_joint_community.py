"""Pinned official/community checks of a saved evaluation copy, never optimizer.

Missing chemistry/tool coverage stays NA; no synthetic joint validity score.
"""
from pathlib import Path
import argparse
import contextlib
import io as stdio
import json
import os
import subprocess
import sys
import time
import traceback

R=Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016')
C=R/'software/community_eval'


def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False,default=str)+'\n')


def heavy_pdb(p):
    from joint_methods_elements import atomic_number
    result={}
    for l in p.read_text().splitlines():
        if l.startswith(('ATOM  ','HETATM')) and atomic_number(l[76:78].strip())>1:
            result[(l[21].strip(),int(l[22:26]),l[26].strip(),l[12:16].strip())]=[float(l[i:i+8]) for i in [30,38,46]]
    return result


def external(cmd,log,timeout=120,stdout_path=None):
    started=time.monotonic()
    if stdout_path:
        with stdout_path.open('w') as f:
            q=subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.PIPE,text=True,timeout=timeout)
        log.write_text(q.stderr)
        txt=''
    else:
        q=subprocess.run([str(x) for x in cmd],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
        txt=q.stdout;log.write_text(txt)
    if q.returncode:raise RuntimeError(str(cmd[0])+'_EXIT_'+str(q.returncode)+'; '+str(log))
    return txt,time.monotonic()-started


def pb(case,ref):
    import pandas as pd
    from posebusters import PoseBusters
    runner=PoseBusters(config='redock',max_workers=1)
    table=runner.bust(mol_pred=case/'ligand.sdf',mol_true=ref/'ligand.sdf',mol_cond=case/'protein.pdb',full_report=True)
    table.to_csv(case/'posebusters_full.csv')
    checks=[]
    # The pinned config owns check membership; numerical diagnostic columns
    # are never cast to pass/fail, and the accuracy module is excluded.
    config=runner.config
    dump(case/'posebusters_config.json',config)
    for module in config['modules']:
        if module.get('function')=='rmsd' or module.get('name')=='rmsd':continue
        for col in module.get('chosen_binary_test_output',[]):
            checks.append(module.get('rename_outputs',{}).get(col,col).lower().replace(' ','_'))
    row=table.iloc[0]
    values={k:(None if k not in row or pd.isna(row[k]) else bool(row[k])) for k in checks if 'rmsd' not in k.lower()}
    result=dict(status='MEASURED',version='0.6.5',scope='redock nonRMSD chemical identity, ligand geometry and PL checks; not protein-native certification',checks=values,
                missing_check_columns=[k for k in checks if k not in row],all_measured_physical_checks_pass=all(values.values()) if values and all(v is not None for v in values.values()) else None)
    from rl_metric_records_v2 import pb_report
    result['nonRMSD_report']=pb_report(result,config)
    result['PB_nonRMSD_all_pass']=result['all_measured_physical_checks_pass']
    return result


def cctbx(case,ref,prior_results=None):
    import iotbx.pdb
    from libtbx.utils import null_out
    from mmtbx.validation import ramalyze,rotalyze,cbetadev,omegalyze
    from mmtbx.model import manager
    from mmtbx.validation.mp_validate_bonds import mp_validate_bonds
    hierarchy=iotbx.pdb.input(file_name=str(case/'protein.pdb')).construct_hierarchy()
    results=dict(prior_results or {})
    for name,cls,kwargs in [
        ('ramalyze',ramalyze.ramalyze,dict(outliers_only=True)),
        ('rotalyze',rotalyze.rotalyze,dict(outliers_only=True)),
        ('cbetadev',cbetadev.cbetadev,dict(outliers_only=True)),
        ('omegalyze',omegalyze.omegalyze,dict(nontrans_only=True))]:
        if name in results:continue
        try:
            results[name]=json.loads(cls(pdb_hierarchy=hierarchy,out=null_out(),**kwargs).as_JSON())
        except Exception as e:results[name]=dict(status='NA',error=str(e))
    try:
        if 'bond_angle' not in results:
            model=manager(model_input=iotbx.pdb.input(file_name=str(case/'protein.pdb')),log=null_out())
            model.set_stop_for_unknowns(False)
            params=manager.get_default_pdb_interpretation_params()
            params.pdb_interpretation.allow_polymer_cross_special_position=True
            params.pdb_interpretation.flip_symmetric_amino_acids=False
            params.pdb_interpretation.clash_guard.nonbonded_distance_threshold=None
            params.pdb_interpretation.restraints_library.cdl=True
            model.process(make_restraints=True,pdb_interpretation_params=params)
            results['bond_angle']=json.loads(mp_validate_bonds(pdb_hierarchy=model.get_hierarchy(),geometry_restraints_manager=model.get_restraints_manager().geometry,outliers_only=True).as_JSON())
    except Exception as e:results['bond_angle']=dict(status='NA',error=str(e))
    dump(case/'cctbx_full.json',results)
    h=case/'Peval_reduce_H.pdb'
    try:
        if 'clashscore2' not in results:
            binary=Path(os.environ.get('COFLOWDOCK_REDUCE_BINARY',str(C/'molprobity/bin/reduce')))
            saved=h.with_name(h.name+'.receipt.json')
            receipt=json.loads(saved.read_text()) if prior_results is not None and saved.exists() else {}
            reusable=receipt.get('returncode')==0 and receipt.get('stop_reason') is None and receipt.get('argv')==[str(binary),'-NOFLIP',str(case/'protein.pdb')] and h.exists()
            if not reusable:external([binary,'-NOFLIP',case/'protein.pdb'],case/'reduce.log',stdout_path=h)
            original=heavy_pdb(case/'protein.pdb');after=heavy_pdb(h)
            assert original==after,'REDUCE_CHANGED_ORIGINAL_HEAVY_COORDINATES_OR_IDENTITY'
            text,_=external([C/'molprobity/bin/molprobity.clashscore2',h,'keep_hydrogens=True','do_flips=False','json=True'],case/'clashscore2.log')
            decoder=json.JSONDecoder();objects=[]
            for i,c in enumerate(text):
                if c=='{':
                    try:
                        value,end=decoder.raw_decode(text[i:])
                        if isinstance(value,dict):objects.append((end,value))
                    except ValueError:pass
            assert objects,'NO_JSON_CLASHSCORE2_OUTPUT'
            results['clashscore2']=max(objects,key=lambda x:x[0])[1]
    except Exception as e:results['clashscore2']=dict(status='NA',error=str(e))
    # Native chiral validation is a separate program; do not invent a chirality metric.
    try:
        if 'chiral_validation' not in results:
            text,_=external([C/'molprobity/bin/python','-m','mmtbx.command_line.chiral_validation',case/'protein.pdb','json=True'],case/'chiral_validation.log')
            decoder=json.JSONDecoder();pos=0 if text.lstrip().startswith('{') else text.rfind('\n{\n')+1
            assert pos>0 or text.lstrip().startswith('{'),'NO_NATIVE_CHIRAL_JSON_AFTER_PHIL_LOG'
            results['chiral_validation']=decoder.raw_decode(text[pos:].lstrip())[0]
    except Exception as e:results['chiral_validation']=dict(status='NA',error=str(e))
    dump(case/'cctbx_full.json',results)
    import libtbx.version
    from mmtbx.programs.probe2 import version as probe_program_version
    return dict(status='MEASURED_PARTIAL',version='cctbx'+libtbx.version.get_version()+'/Reduce4.15/Probe2 '+probe_program_version,
                scope='common original protein atoms; P-P clashscore2; P-L physical contacts in PB; no classic MolProbity aggregate',
                peptide_bond_and_angle='native cdl restraints',hydrogen_protocol='Reduce -NOFLIP; original heavy identity and coordinates verified unchanged',results=results)


def ost(case,ref,connectivity_adapter=False):
    import ost
    from ost import io
    from ost.mol.alg.scoring_base import PDBPrep
    from ost.mol.alg.ligand_scoring_lddtpli import LDDTPLIScorer
    model=PDBPrep(str(case/'protein.pdb'));target=PDBPrep(str(ref/'protein.pdb'))
    def ligand(folder):
        if not connectivity_adapter:return io.LoadEntity(str(folder/'ligand.sdf'),format='sdf').Select('ele != H')
        from ost import mol,geom
        data=json.loads((folder/'ligand_ost_connectivity.json').read_text())
        entity=mol.CreateEntity();editor=entity.EditXCS(mol.BUFFERED_EDIT)
        chain=editor.InsertChain('L');residue=editor.AppendResidue(chain,'LIG',mol.ResNum(1))
        atoms=[editor.InsertAtom(residue,a['name'],geom.Vec3(*a['xyz']),a['element'],1.,0.,True) for a in data['atoms']]
        for a,b in data['bonds']:editor.Connect(atoms[a],atoms[b])
        editor.UpdateICS()
        assert entity.atom_count==len(data['atoms']) and entity.GetBondCount()==len(data['bonds'])
        return entity.Select('ele != H')
    lm=ligand(case);lt=ligand(ref)
    scorer=LDDTPLIScorer(model,target,[lm],[lt],lddt_pli_radius=6.,add_mdl_contacts=True,lddt_pli_thresholds=[.5,1.,2.,4.])
    return dict(status='MEASURED',version=ost.__version__,score_matrix=scorer.score_matrix.tolist(),
        state_matrix=scorer.state_matrix.tolist(),assignment=scorer.assignment,coverage_matrix=scorer.coverage_matrix.tolist(),
        model_cleanup_log=str(scorer.model_cleanup_log),target_cleanup_log=str(scorer.target_cleanup_log),
        model_atoms_before=model.atom_count,model_atoms_after=scorer.model.atom_count,target_atoms_before=target.atom_count,target_atoms_after=scorer.target.atom_count,
        ligand_atoms=lm.atom_count,target_ligand_atoms=lt.atom_count,aux=str(scorer.aux),
        input_adapter='official Entity editor with identical elements/coordinates/connectivity; no original graph/charge/stereo changes; official scorer ignores bond order' if connectivity_adapter else 'official SDF reader',
        scope='official own chain/ligand assignment; common original mapped protein atoms; cleanup retained, bond order not validated by OST')


def plif(case,ref):
    import numpy as np
    from rdkit import Chem
    import prolif as plf
    sys.path.insert(0,str(C/'plif_validity'))
    from plif_utils.system_prep import SystemPrep
    from plif_utils.settings import settings
    def prepare(folder):
        ligand=SystemPrep.ligand_from_file(str(folder/'ligand.sdf'),add_hydrogens=True)
        pqr=folder/'Peval_pdb2pqr.pqr';hpdb=folder/'Peval_pdb2pqr_H.pdb'
        if not hpdb.exists():
            external([C/'plif203/bin/pdb2pqr','--ff=AMBER','--nodebump','--noopt','--keep-chain',
                      '--pdb-output',hpdb,folder/'protein.pdb',pqr],folder/'pdb2pqr.log')
        before=heavy_pdb(folder/'protein.pdb');after=heavy_pdb(hpdb)
        added=set(after)-set(before);lost=set(before)-set(after)
        moved=[k for k in before.keys()&after.keys() if before[k]!=after[k]]
        dump(folder/'pdb2pqr_heavy_check.json',dict(added=[list(k) for k in sorted(added)],lost=[list(k) for k in sorted(lost)],moved=[list(k) for k in sorted(moved)]))
        if added or lost or moved:raise ValueError('PDB2PQR_CHANGED_OR_ADDED_HEAVY_ATOMS; fixed-heavy Peval required')
        prep=SystemPrep();protein=prep.pocket_from_pdb(str(hpdb),ligand)
        bl=ligand.GetConformer().GetPositions().copy();bp=protein.GetConformer().GetPositions().copy()
        prep.mmff_optimize_hydrogens(ligand,protein)
        li=[a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum()>1];pi=[a.GetIdx() for a in protein.GetAtoms() if a.GetAtomicNum()>1]
        assert np.array_equal(bl[li],ligand.GetConformer().GetPositions()[li]) and np.array_equal(bp[pi],protein.GetConformer().GetPositions()[pi]), 'MMFF_CHANGED_HEAVY'
        fp=plf.Fingerprint(settings.interactions,parameters=settings.interaction_parameters,count=True)
        fp.run_from_iterable([plf.Molecule(ligand)],protein,progress=False,n_jobs=1)
        rows=[]
        for (lr,pr),interactions in fp.ifp[0].items():
            for kind,entries in interactions.items():
                rows.append(dict(interaction=kind,chain=pr.chain,residue=int(pr.number),resname=pr.name,count=len(entries)))
        dump(folder/'plif_counts.json',rows)
        return {(r['interaction'],r['chain'],r['residue']):r['count'] for r in rows}
    native=prepare(ref)
    pred=native if case==ref else prepare(case)
    total=sum(native.values());predicted=sum(pred.values());tp=sum(min(n,pred.get(k,0)) for k,n in native.items())
    types={}
    for kind in settings.interactions:
        n=sum(v for k,v in native.items() if k[0]==kind);p=sum(v for k,v in pred.items() if k[0]==kind)
        t=sum(min(v,pred.get(k,0)) for k,v in native.items() if k[0]==kind)
        types[kind]=dict(native=n,predicted=p,true_positive=t,recall=t/n if n else None)
    return dict(status='MEASURED',version=plf.__version__,reference_commit='250e06e70e041339a622339c4addfe33f2b9c2e9',
                native_count=total,predicted_count=predicted,true_positive=tp,count_recall=tp/total if total else None,
                precision=tp/predicted if predicted else None,f1=2*tp/(total+predicted) if total+predicted else None,types=types,
                scope='Errington count settings; fixed mapped chain/residue keys; no chain-to-Z remapping; authoritative ligand graph/charge; PDB2PQR AMBER default no pH truth claim; reference MMFF94s H-only')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['PB','CCTBX','PLIF','OST']);parser.add_argument('case',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('--connectivity-adapter',action='store_true')
    args=parser.parse_args();started=time.monotonic()
    result=dict(status='NA')
    try:
        result=ost(args.case,args.reference,True) if args.connectivity_adapter else globals()[dict(PB='pb',CCTBX='cctbx',PLIF='plif',OST='ost')[args.mode]](args.case,args.reference)
    except Exception as e:
        result=dict(status='NA',error=type(e).__name__+':'+str(e))
        (args.case/(args.mode+'_traceback.log')).write_text(traceback.format_exc())
    result['wall_seconds']=time.monotonic()-started
    dump(args.case/(args.mode+('_connectivity' if args.connectivity_adapter else '')+'.json'),result)
    print(args.mode,args.case.parent.name,args.case.name,result['status'],flush=True)
