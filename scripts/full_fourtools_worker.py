"""Per-combination refinement using existing native algorithms and input-only ROI."""
from pathlib import Path
import json
import os
import re
import resource
import sys
import time
import traceback

SOFT=Path('/data/fast2/users/wuzheyu/software')


def dump(p,v):
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False,default=str));q.replace(p)


def plain_equivalent(mol):
    """Remove only proven redundant Order/InRing query metadata, never guess graph."""
    import numpy as np
    from rdkit import Chem
    if any(a.HasQuery() for a in mol.GetAtoms()):raise ValueError('UNKNOWN_ATOM_QUERY_NO_REWRITE')
    query=[b for b in mol.GetBonds() if b.HasQuery()]
    if not query:return Chem.Mol(mol),dict(applied=False)
    for b in query:
        lines=[x.strip() for x in b.DescribeQuery().splitlines() if x.strip()]
        for s in lines:
            if s=='BondAnd':continue
            m=re.fullmatch(r'BondOrder (\d+) = val',s)
            if m:
                if int(m.group(1))!=int(b.GetBondType()):raise ValueError('QUERY_ORDER_CONFLICT')
                continue
            m=re.fullmatch(r'BondInRing ([01]) (=|!=) val',s)
            if m:
                required=bool(int(m.group(1)))
                if m.group(2)=='!=':required=not required
                if required!=b.IsInRing():raise ValueError('QUERY_RING_CONFLICT')
                continue
            raise ValueError('UNKNOWN_QUERY_NOT_LOSSLESS:'+s)
    rw=Chem.RWMol()
    for a in mol.GetAtoms():rw.AddAtom(Chem.Atom(a))
    for b in mol.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.GetBondType());nb=rw.GetBondWithIdx(b.GetIdx());nb.SetIsAromatic(b.GetIsAromatic());nb.SetIsConjugated(b.GetIsConjugated());nb.SetBondDir(b.GetBondDir())
    out=rw.GetMol()
    for b in mol.GetBonds():
        nb=out.GetBondWithIdx(b.GetIdx());ss=list(b.GetStereoAtoms())
        if ss:nb.SetStereoAtoms(*ss)
        nb.SetStereo(b.GetStereo())
    out.AddConformer(Chem.Conformer(mol.GetConformer()));Chem.SanitizeMol(out)
    atom=lambda m:[(a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetChiralTag(),a.GetIsAromatic(),a.GetNumExplicitHs(),a.GetNoImplicit()) for a in m.GetAtoms()]
    bond=lambda m:[(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.GetBondType(),b.GetIsAromatic(),b.GetStereo(),tuple(b.GetStereoAtoms()),b.GetBondDir()) for b in m.GetBonds()]
    assert atom(out)==atom(mol) and bond(out)==bond(mol)
    assert np.array_equal(out.GetConformer().GetPositions(),mol.GetConformer().GetPositions())
    assert Chem.MolToSmiles(out,isomericSmiles=True)==Chem.MolToSmiles(mol,isomericSmiles=True)
    return out,dict(applied=True,scope='only true redundant BondOrder/BondInRing, exact atom/bond/stereo/charge/aromaticity/order/coordinates verified',query_bond_count=len(query),original_query_descriptions=[b.DescribeQuery() for b in query])


def protein_mapping(native,path,meta,raw,permit_name_bijection=False):
    import numpy as np
    atoms=native.pdb_atoms(path);parsed={tuple(a['key']):a for a in atoms};keys=[tuple(k) for k in meta['atom_keys']];out=np.array([parsed.get(k,dict(xyz=[np.nan]*3))['xyz'] for k in keys]);valid=np.isfinite(out).all(-1);mapping={k:k for k in keys};swaps=[]
    if permit_name_bijection and valid.all():
        # Only the already witnessed O/OXT template renaming is recognized.
        for i,k in enumerate(keys):
            if k[3]!='O':continue
            alt=(*k[:3],'OXT')
            if alt not in parsed or alt not in mapping:continue
            j=keys.index(alt)
            if np.max(np.abs(out[i]-raw[j]))<.00001 and np.max(np.abs(out[j]-raw[i]))<.00001:
                mapping[k]=alt;mapping[alt]=k;swaps.append([list(k),list(alt)]);out[[i,j]]=out[[j,i]]
    extras=[list(k) for k in parsed if k not in mapping]
    return out,valid,mapping,dict(terminal_O_OXT_exact_input_bijections=swaps,unmapped_added_heavy_keys=extras,observed_original=int(valid.sum()),required_original=len(keys))


def run(root,jid):
    import numpy as np
    from rdkit import Chem
    from meeko import Polymer
    import shortcheck_joint_external as native
    from joint_postprocess_guard import run_bounded
    from native_tree import forward_reference_tree,instrument
    jobs=json.loads((root/'jobs.json').read_text());job=next(j for j in jobs if j['id']==jid);name=job['candidate'];method=job['method'];source=root/'inputs'/name;out=Path(os.environ['FOURTOOLS_ATTEMPT_DIR']);meta=json.loads((source/'input.json').read_text());raw=np.load(source/'raw_arrays.npz');cpus=[int(v) for v in os.environ['FOURTOOLS_CPUS'].split(',')];os.sched_setaffinity(0,set(cpus));gpu=os.environ.get('FOURTOOLS_PHYSICAL_GPU','')
    rec=dict(status='STARTED',name=name,method=method,seed=20261024,candidate_id=name,commands=[],timings={},numeric_path='GNINA_GPU_v1' if method=='GNINA' else 'CPU_v1',physical_gpu=gpu or None,CPU_affinity=cpus,source_raw_identity_check='frozen population exact source SHA and atom order at preparation; original source read-only',prior_smoke_reuse='not reused: uniform full-run threading/build path and GPU cohort, fresh bounded attempt; no new Raw candidate generated')
    if os.environ.get('FOURTOOLS_EFBIG_RECOVERY')=='1':
        import hashlib
        reference=json.loads((source/'source_reference.json').read_text())
        if method!='Vina':raise ValueError('EFBIG_RECOVERY_ONLY_VINA')
        for filename,key in [('raw_protein.pdb','raw_protein_sha256'),('raw_ligand.sdf','raw_ligand_sha256')]:
            if hashlib.sha256((source/filename).read_bytes()).hexdigest()!=reference[key]:raise ValueError('FROZEN_RAW_SOURCE_CHANGED:'+filename)
        rec['recovery_source_SHA_reverified']=True
    def command(cmd,cwd,log,timeout,record,stage):
        cmd=[str(v) for v in cmd]
        if method=='RosettaLigand' and stage=='optimization':
            ft=out/'forward.foldtree';tree=forward_reference_tree(out/'complex_input.pdb',ft);dump(out/'FoldTree_construction.json',tree);(out/'protocol.xml').write_text(instrument((out/'protocol.xml').read_text(),'R1',ft))
            if '-multithreading:total_threads' in cmd:cmd[cmd.index('-multithreading:total_threads')+1]=str(len(cpus))
            cmd+=['-out:levels','protocols.ligand_docking.ligand_options.MinimizeBackbone:500','protocols.ligand_docking.ligand_options.FinalMinimizer:500']
        record['stage']=stage;record['commands'].append(dict(stage=stage,argv=cmd));dump(out/'result.json',record)
        file_limit=None
        if os.environ.get('FOURTOOLS_EFBIG_RECOVERY')=='1' and method=='Vina' and stage=='protein_preparation':
            file_limit=64*2**20
            record['receptor_file_limit_recovery']=dict(native_file_bytes=file_limit,stdout_stderr_bytes=8*2**20,chemistry_and_command_unchanged=True)
        receipt=run_bounded(cmd,cwd,cwd/log,timeout=min(300,timeout),limit=8*2**20,repeat_limit=500,native_file_limit=file_limit)
        record.setdefault('process_receipts',{})[stage]=receipt;record['timings'][stage+'_seconds']=receipt['wall_seconds'];dump(out/'result.json',record)
        if receipt['stop_reason'] or receipt['returncode']:raise RuntimeError(stage+':'+str(receipt['stop_reason'])+':exit'+str(receipt['returncode']))
    native.command=command
    try:
        if method=='RosettaLigand':native.rosetta(SOFT,source,out,meta,rec)
        elif method=='HADDOCK3':native.haddock(SOFT,source,out,meta,rec)
        else:
            mol=Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0]
            if mol is None:raise ValueError('RAW_LIGAND_PARSE_FAILURE')
            if method=='Vina':mol,rewrite=plain_equivalent(mol);dump(out/'lossless_query_recode.json',rewrite)
            hm=Chem.AddHs(mol,addCoords=True);assert np.array_equal(hm.GetConformer().GetPositions()[:len(raw['ligand'])],raw['ligand'])
            with Chem.SDWriter(str(out/'ligand_H.sdf')) as w:w.write(hm)
            if method=='Vina':
                h=SOFT/'haddock3-2026.10.0/bin';command([h/'mk_prepare_ligand.py','-i',out/'ligand_H.sdf','-o',out/'ligand.pdbqt'],out,'ligand_prepare.log',120,rec,'ligand_preparation')
                flex=[]
                for rid in meta['mobile_residues']:
                    if meta['protein_resnames'][rid] in ['ALA','GLY','PRO','CYS']:continue
                    chain,num,icode=meta['protein_residue_keys'][rid]
                    if icode:raise ValueError('ME EKO_FLEX_INSERTION_CODE_NOT_QUALIFIED')
                    flex.append(f'{chain}:{num}')
                cmd=[h/'mk_prepare_receptor.py','--read_pdb',source/'raw_protein.pdb','-o',out/'receptor','-p','-j']
                if flex:cmd+=['-f',','.join(flex)]
                command(cmd,out,'receptor_prepare.log',180,rec,'protein_preparation');rec['flexible_residues']=flex
                polymer=Polymer.from_json((out/'receptor.json').read_text());(out/'typed_input_protein.pdb').write_text(polymer.to_pdb())
                pp,valid,pmap,prep=protein_mapping(native,out/'typed_input_protein.pdb',meta,raw['protein'],True);dump(out/'prepare_mapping.json',prep)
                if not valid.all() or prep['unmapped_added_heavy_keys']:raise ValueError('ME EKO_ADDED_OR_DROPPED_ORIGINAL_HEAVY_NO_FILL')
                if float(np.abs(pp-raw['protein']).max())>.002:raise ValueError('ME EKO_PREPARATION_MOVED_HEAVY_NOT_NAME_BIJECTION')
                np.savez_compressed(out/'prepared_arrays.npz',protein=pp,ligand=raw['ligand'],protein_valid=valid)
                points=[]
                for fn in ['ligand.pdbqt']+(['receptor_flex.pdbqt'] if flex else []):
                    for line in (out/fn).read_text().splitlines():
                        if line.startswith(('ATOM  ','HETATM')):points.append([float(line[k:k+8]) for k in [30,38,46]])
                xyz=np.array(points);lo=xyz.min(0)-4;hi=xyz.max(0)+4;center=(lo+hi)/2;size=hi-lo;assert ((xyz>=lo)&(xyz<=hi)).all()
                cmd=[SOFT/'vina-1.2.7/bin/vina','--receptor',out/('receptor_rigid.pdbqt' if flex else 'receptor.pdbqt'),'--ligand',out/'ligand.pdbqt','--local_only','--cpu',str(len(cpus)),'--seed','20261024','--out',out/'refined.pdbqt']
                if flex:cmd+=['--flex',out/'receptor_flex.pdbqt']
                for key,val in zip(['center_x','center_y','center_z','size_x','size_y','size_z'],list(center)+list(size)):cmd+=['--'+key,str(float(val))]
                dump(out/'box.json',dict(from_original_movable_only=True,padding_A=4,center=center.tolist(),size=size.tolist(),all_inside=True))
                command(cmd,out,'optimization.log',300,rec,'optimization');command([h/'mk_export.py',out/'refined.pdbqt','-j',out/'receptor.json','-s',out/'refined_ligand.sdf','-p',out/'refined_protein.pdb'],out,'export.log',120,rec,'export')
            else:
                if not gpu:raise ValueError('GNINA_REQUIRES_LEASED_GPU_NO_CPU_MIX')
                cmd=[SOFT/'gnina-1.3.3/gnina','-r',source/'raw_protein.pdb','-l',out/'ligand_H.sdf','--device','0','--cpu',str(len(cpus)),'--minimize','--cnn_scoring','refinement','--minimize_iters','20','--seed','20261024','--flexdist_ligand',source/'raw_ligand.sdf','--flexdist','6','--full_flex_output','--out_flex',out/'refined_protein.pdb','-o',out/'refined_ligand.sdf']
                command(cmd,out,'optimization.log',300,rec,'optimization');rec['prepared_boundary']='UNKNOWN native parser not independently exported; no Raw-copy claim';pmap={tuple(k):tuple(k) for k in meta['atom_keys']}
            new=Chem.SDMolSupplier(str(out/'refined_ligand.sdf'),removeHs=False)[0]
            if new is None:raise ValueError('REFINED_LIGAND_PARSE_FAILURE')
            heavy=Chem.RemoveHs(new);base=Chem.RemoveHs(mol)
            if Chem.MolToSmiles(heavy,isomericSmiles=True)!=Chem.MolToSmiles(base,isomericSmiles=True):raise ValueError('OUTPUT_LIGAND_GRAPH_STEREO_CHANGED')
            matches=heavy.GetSubstructMatches(base,uniquify=False,useChirality=True,maxMatches=10001)
            if not matches or len(matches)>10000:raise ValueError('CHEMICAL_MAPPING_AMBIGUITY_OR_ENUMERATION_CAP')
            ll=heavy.GetConformer().GetPositions();perm=min(matches,key=lambda p:float(((ll[list(p)]-raw['ligand'])**2).sum()))
            atoms=native.pdb_atoms(out/'refined_protein.pdb');by={tuple(a['key']):a['xyz'] for a in atoms};reverse={exported:orig for orig,exported in pmap.items()};mapped={reverse.get(k,k):v for k,v in by.items()};protein=np.array([mapped.get(tuple(k),[np.nan]*3) for k in meta['atom_keys']]);valid=np.isfinite(protein).all(-1)
            extras=[list(k) for k in mapped if k not in {tuple(k) for k in meta['atom_keys']}];rec['extra_output_heavy_atoms']=extras
            np.savez_compressed(out/'optimized_arrays.npz',protein=protein,ligand=ll[list(perm)],protein_valid=valid)
            rec.update(status='OPTIMIZED' if valid.all() and not extras else 'OPTIMIZED_PARTIAL_OR_ADDED_PROTEIN',original_protein_heavy_complete=bool(valid.all()),ligand_graph_preserved=True,ligand_index_map=list(perm),score_properties={k:new.GetProp(k) for k in new.GetPropNames() if any(x in k for x in ['CNN','Affinity'])})
        if method=='RosettaLigand' and (out/'prepared_complex.pdb').exists():
            original={tuple(k) for k in meta['atom_keys']};present=[]
            for line in (out/'prepared_complex.pdb').read_text().splitlines():
                if not line.startswith(('ATOM  ','HETATM')) or line[17:20].strip() in ['VRT','LIG']:continue
                element=line[76:78].strip() or line[12:16].strip()[0]
                if element not in ['H','D']:present.append((line[21].strip(),int(line[22:26]),line[26].strip(),line[12:16].strip()))
            extras=[list(k) for k in present if k not in original];rec['prepared_added_protein_heavy_keys']=extras
            if extras:rec['status']='OPTIMIZED_WITH_UNAUTHORIZED_PREP_HEAVY_ADDITION'
        # Revalidate all existing native-array exports; never promote filled or
        # partial structures solely because the executable returned zero.
        for stage in ['prepared','optimized']:
            file=out/(stage+'_arrays.npz')
            if not file.exists():continue
            z=np.load(file);p=z['protein'];l=z['ligand'];v=np.isfinite(p).all(-1)
            if len(p)!=len(meta['atom_keys']) or len(l)!=len(raw['ligand']) or not np.isfinite(l).all():raise ValueError('FINAL_ORIGINAL_LIGAND_OR_PROTEIN_IDENTITY_SHAPE_FAILURE')
            rec[stage+'_coverage']=dict(protein_required=len(p),protein_observed=int(v.sum()),ligand_required=len(l),ligand_observed=len(l),missing_protein_keys=[k for k,ok in zip(meta['atom_keys'],v) if not ok])
            if stage=='prepared' and method!='HADDOCK3' and v.all():
                shift=float(np.abs(p-raw['protein']).max());rec['prepare_protein_max_component_shift_A']=shift
                if shift>.002:rec['status']='OPTIMIZED_WITH_UNAUTHORIZED_PREP_HEAVY_MOVEMENT'
        if (out/'optimized_arrays.npz').exists():
            rec['coordinate_output']=str(out/'optimized_arrays.npz');rec['scientific_complete']=rec['status']=='OPTIMIZED';rec['atomic_output_bytes']=(out/'optimized_arrays.npz').stat().st_size
    except Exception as ex:
        rec.update(status='TECHNICAL_OR_PREPARATION_FAILURE',error=type(ex).__name__+':'+str(ex));(out/'traceback.log').write_text(traceback.format_exc())
    # Software scores are native auxiliary selectors, never cross-method energies.
    if method=='Vina' and (out/'refined.pdbqt').exists():
        text=(out/'refined.pdbqt').read_text();m=re.search(r'REMARK VINA RESULT:\s*([-0-9.]+)',text)
        if not m:
            m=re.search(r'Estimated Free Energy of Binding\s*:\s*([-0-9.]+)',(out/'optimization.log').read_text())
        if m:rec['native_selector']=dict(value=float(m.group(1)),higher_is_better=False,name='Vina affinity within same preparation')
    elif method=='GNINA' and rec.get('score_properties',{}).get('CNNscore') is not None:rec['native_selector']=dict(value=float(rec['score_properties']['CNNscore']),higher_is_better=True,name='GNINA CNNscore')
    elif method=='RosettaLigand' and (out/'scores.sc').exists():
        ss=[l.split() for l in (out/'scores.sc').read_text().splitlines() if l.startswith('SCORE:')]
        if len(ss)>=2 and 'total_score' in ss[0]:rec['native_selector']=dict(value=float(ss[-1][ss[0].index('total_score')]),higher_is_better=False,name='Rosetta total_score within same config')
    dump(out/'result.json',rec);print(name,method,rec['status'],rec.get('error',''),flush=True)


if __name__=='__main__':
    begin=time.time();usage=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN)
    root=Path(sys.argv[2]);jid=int(sys.argv[3]);out=Path(os.environ['FOURTOOLS_ATTEMPT_DIR']);sys.path.insert(0,str(Path(__file__).parent))
    try:run(root,jid)
    finally:
        end=resource.getrusage(resource.RUSAGE_SELF);cc=resource.getrusage(resource.RUSAGE_CHILDREN)
        dump(out/'worker_resource.json',dict(CPU_seconds=(end.ru_utime+end.ru_stime-usage.ru_utime-usage.ru_stime)+(cc.ru_utime+cc.ru_stime-child.ru_utime-child.ru_stime),wall_seconds=time.time()-begin,maxrss_kib=max(end.ru_maxrss,cc.ru_maxrss),unix=time.time()))
