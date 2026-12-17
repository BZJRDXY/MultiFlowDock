"""CPU-only official evaluation of the existing, frozen 7348 Raw terminals.

Uses the existing process-tree guard and shared CPU16 mutex. No model loading,
training, denoising, coordinate optimization, or modification of input evidence.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import traceback
from functools import lru_cache

BASE = Path('/data/exp/users/wuzheyu/outputs/evaluations')
FOUNDATION = BASE/'terminal_quality_foundation_20261019_1620'
SOFTWARE = BASE/'joint_postprocess12_20261016_2016/software'
MODES = dict(PB=SOFTWARE/'mm/bin/python', CCTBX=SOFTWARE/'community_eval/molprobity/bin/python',
             PLIF=SOFTWARE/'community_eval/plif203/bin/python')
GEOMETRY = ['ramalyze','rotalyze','cbetadev','omegalyze','bond_angle','clashscore2','chiral_validation']


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=2)
def config(root):
    # Immutable run configuration shared by forked workers. Do not parse its
    # repeated provenance for each of the three native tools per candidate.
    return read(Path(root)/'config.json')


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.writing')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def usage():
    a = resource.getrusage(resource.RUSAGE_SELF); b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime+a.ru_stime+b.ru_utime+b.ru_stime


def uid_name(uid):
    return uid.split(':')[-1]


def prepare(root):
    """Read-only cache inventory; no native tools and no CPU-lock acquisition."""
    assert not (root/'config.json').exists(), 'EXISTING_RUN_USE_RUN_NOT_PREPARE'
    data = read(FOUNDATION/'inventory.json'); tasks = data['tasks']
    assert len(tasks) == 7348 and len({t['path'] for t in tasks}) == 7348
    measured = {v['path']: v for v in read(FOUNDATION/'candidate_metrics.json')}
    assert set(measured) == {t['path'] for t in tasks}
    old = BASE/'joint_methods64_20261017_0610'
    caches = defaultdict(list)
    for entry in read(old/'inputs_frozen.json')['entries']:
        caches[entry['candidate_file']].append(dict(case=str(old/'evaluation'/entry['name']/'raw'),
                                                  source_entry=entry))
    pilot = BASE/'joint_postprocess12_20261016_2016'
    for p in sorted((pilot/'inputs').glob('*/input.json')):
        e = read(p)
        if e.get('candidate_file'):
            caches[e['candidate_file']].append(dict(case=str(pilot/'shortcheck4_20261016_2124/evaluation'/p.parent.name/'raw'),source_entry=e))
    # Diversity uses source and input size only, never success/physical outcomes.
    cohorts = defaultdict(list)
    for i,t in enumerate(tasks):
        t = dict(t, task_index=i, coordinate_metrics=measured[t['path']], reuse_candidates=caches.get(t['path'],[]))
        cohorts[t['bank']+'/'+t['checkpoint']].append(t)
        tasks[i] = t
    pilot_indices = []; seen_uid = set()
    ordered = {}
    for name, rows in cohorts.items():
        by_uid = {}
        for t in rows: by_uid.setdefault(t['uid'],t)
        rows = sorted(by_uid.values(), key=lambda t:(measured[t['path']]['protein_residues'],
                      measured[t['path']]['ligand_heavy_atoms'],measured[t['path']]['effective_torsions'],t['uid']))
        # Alternating small/large then interior quantiles, deterministic.
        picks=[]
        while rows:
            picks.append(rows.pop(0))
            if rows:picks.append(rows.pop(-1))
            if rows:picks.append(rows.pop(len(rows)//2))
        ordered[name]=picks
    while len(pilot_indices)<32:
        progress=False
        for name in sorted(ordered):
            while ordered[name] and ordered[name][0]['uid'] in seen_uid:ordered[name].pop(0)
            if not ordered[name]:continue
            t=ordered[name].pop(0);pilot_indices.append(t['task_index']);seen_uid.add(t['uid']);progress=True
            if len(pilot_indices)==32:break
        assert progress
    rows_by_uid=data['input_rows']
    cfg=dict(foundation=str(FOUNDATION),tasks=tasks,input_rows=rows_by_uid,pilot_indices=pilot_indices,
        limits=dict(logical_cores=16,CPU_seconds=128*3600,active_wall_seconds=12*3600,new_bytes=32*2**30),
        shared_lock=str(BASE/'joint_diagnosis_cpu16.lock'),
        interim=str(BASE/'joint_rl40_interim_update20_20261019_080354'),
        reduce_binary='/data/exp/users/wuzheyu/outputs/joint_rl40_m0fr_20261018_2330/reduce_status_repair/reduce_status_fixed',
        source_inventory=str(FOUNDATION/'inventory.json'),protocol='MFD-JointEval-v1 Raw community',
        resume_training_authorized=False,created_unix=time.time())
    dump(root/'config.json',cfg)
    counts=Counter(); applicability=[]
    for t in tasks:
        entry=dict(task_index=t['task_index'],path=t['path'],cache_candidates=[])
        for c in t['reuse_candidates']:
            folder=Path(c['case']); statuses={m:read(folder/(m+'.json')).get('status') if (folder/(m+'.json')).exists() else 'ABSENT' for m in MODES}
            entry['cache_candidates'].append(dict(case=str(folder),statuses=statuses,
                 reuse_state='PENDING_EXACT_EXPORTED_INPUT_AND_PROTOCOL_CHECK'))
            for m,s in statuses.items():counts[m+'/'+s]+=1
        if entry['cache_candidates']:applicability.append(entry)
    dump(root/'reuse_inventory.json',dict(terminals=7348,shared_UIDs=len(rows_by_uid),
        candidate_cache_matches=len(applicability),per_tool_unverified_status_counts=dict(counts),
        tasks_without_candidate_cache=7348-len(applicability),rows=applicability,
        scope='Path matches are leads, not verified reuse. Input mapping, raw coordinates and chemistry checked before selecting a cache. Historical4018 entries are not a second population.'))
    dump(root/'state.json',dict(status='PREPARED_WAITING_INTERIM_CPU',terminals=7348,shared_UIDs=len(rows_by_uid),pilot=32))
    print(json.dumps(dict(root=str(root),terminals=7348,shared_UIDs=len(rows_by_uid),candidate_cache_matches=len(applicability),pilot=32)),flush=True)


def export_case(folder, mapping, protein, ligand=None, valid=None):
    import numpy as np
    from rdkit import Chem
    from joint_methods_elements import atomic_number
    folder.mkdir(parents=True,exist_ok=True)
    protein=np.asarray(protein);valid=np.asarray(valid,dtype=bool)&np.isfinite(protein).all(-1)&np.asarray(mapping['heavy'],dtype=bool)
    assert len(protein)==len(mapping['atom_keys'])
    lookup={tuple(k):i for i,k in enumerate(mapping['atom_keys'])};found=set();lines=[];previous=None
    for line in Path(mapping['source_apo']).read_text().splitlines():
        if not line.startswith(('ATOM  ','HETATM')) or atomic_number(line[76:78].strip())==1:continue
        key=(line[21].strip(),int(line[22:26]),line[26].strip(),line[12:16].strip())
        if key not in lookup:continue
        i=lookup[key]
        if not valid[i]:continue
        assert key not in found,'DUPLICATE_SOURCE_HEAVY_ATOM';found.add(key)
        if previous is not None and key[0]!=previous:lines.append('TER')
        lines.append(line[:30]+''.join('%8.3f'%v for v in protein[i])+line[54:]);previous=key[0]
    assert found=={tuple(k) for k,v in zip(mapping['atom_keys'],valid) if v},'MAPPED_SOURCE_ATOM_MISSING'
    pdb='\n'.join(lines)+'\nTER\nEND\n'
    if (folder/'protein.pdb').exists():assert (folder/'protein.pdb').read_text()==pdb,'EXISTING_EXPORT_CHANGED'
    else:(folder/'protein.pdb').write_text(pdb)
    if ligand is not None:
        mol=Chem.SDMolSupplier(mapping['canonical_ligand'],removeHs=False)[0];assert mol is not None
        assert len(ligand)==mol.GetNumAtoms() and np.isfinite(ligand).all()
        conf=Chem.Conformer(len(ligand))
        for i,v in enumerate(ligand):conf.SetAtomPosition(i,[float(x) for x in v])
        mol.RemoveAllConformers();mol.AddConformer(conf)
        if not (folder/'ligand.sdf').exists():
            with Chem.SDWriter(str(folder/'ligand.sdf')) as w:w.write(mol)
    dump(folder/'scope.json',dict(original_array_atoms=len(valid),original_heavy_atoms=sum(mapping['heavy']),
         observed_heavy_atoms=int(valid.sum()),complete_original_heavy_mapping=bool(valid[np.asarray(mapping['heavy'])].all()),
         mapping=str(Path(mapping['canonical_ligand']).parent/'mapping.json'),coordinates='Raw native joint coordinates; PDB/SDF serialization rounding only; no fit, optimization or heavy repair'))
    # Expected PT peptide edges retained independently of native library connectivity.
    pairs=mapping['peptide_atom_pairs'];lengths=[]
    for a,b in pairs:
        lengths.append(float(np.linalg.norm(protein[a]-protein[b])) if valid[a] and valid[b] else None)
    dump(folder/'peptide_continuity.json',dict(expected_atom_pairs=pairs,distances_A=lengths,
         missing=sum(v is None for v in lengths),scope='PT expected peptide C-N pairs; raw distances only, no invented pass threshold. Official bonds/omega supply native outliers.'))


def tool(root, mode, case, reference, deadline):
    from joint_postprocess_guard import run_bounded
    result=case/(mode+'.json')
    if result.exists():return read(result)
    def monitor(pid,elapsed,cpu,rss):
        return 'FULL_PANEL_STOP' if (root/'stop.json').exists() or time.time()>deadline else None
    p=run_bounded([MODES[mode],root/'source/scripts/terminal_community_tools.py',mode,case,reference],root,
        case/(mode+'_full_launcher.log'),timeout=240,monitor=monitor,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 COFLOWDOCK_REDUCE_BINARY=config(root)['reduce_binary']))
    if not result.exists():dump(result,dict(status='NA',error=p['stop_reason'] or 'EXIT_'+str(p['returncode']),technical_failure=True))
    return read(result)


def reference_job(args):
    root,uid,deadline=args;root=Path(root);start=time.time();before=usage()
    receipt=root/'references'/uid_name(uid)/'receipt.json'
    if receipt.exists():return read(receipt)
    folder=receipt.parent
    try:
        if (folder/'mapping.json').exists() and (folder/'apo/scope.json').exists() and (folder/'holo/scope.json').exists():
            assert read(folder/'mapping.json')['UID']==uid
            result=finish_reference(root,uid,folder,deadline)
            result.update(CPU_seconds=usage()-before,wall_seconds=time.time()-start)
            dump(receipt,result);return result
        import torch
        import numpy as np
        from rdkit import Chem
        from types import SimpleNamespace
        from analyze_existing_terminals_for_rl import context
        from evaluate_dynamic_v2_fixed_subset import _load_bound_canonical_ligand
        torch.set_num_threads(1)
        cfg=config(root);row=cfg['input_rows'][uid];t=next(t for t in cfg['tasks'] if t['uid']==uid)
        replay=Path(t['path']).parent/'replay_input.pt';aid={};ctx=context(row,replay,aid);x=ctx['x']
        meta=torch.load(replay,map_location='cpu',weights_only=True)['meta'] if replay.exists() else read(Path(row['directory'])/'artifact_manifest.json')
        mol=_load_bound_canonical_ligand(SimpleNamespace(complex_id=row['raw_sample_id'],meta=meta,inputs=x),aid[row['root']])
        sample=Path(aid[row['root']])/'samples'/row['raw_sample_id'];manifest=read(sample/'artifact_manifest.json');source=sample/manifest['protein_input_relative_path'];assert source.is_file()
        keys=[(str(x['prot_atom_chain'][i]).strip(),int(x['prot_atom_resseq'][i]),str(x['prot_atom_icode'][i]).strip().replace('_',''),str(n).strip()) for i,n in enumerate(x['prot_atom_name'])]
        assert len(set(keys))==len(keys)
        ri=x['prot_atom_res_index'].long();near=(torch.cdist(ctx['p'],ctx['l']).amin(-1)<=5.)&ctx['valid']&ctx['heavy'];r5=set(ri[near].tolist());boundary=set()
        for a,b in x['prot_peptide_res_pair_index'].T.tolist():
            if (a in r5)!=(b in r5):boundary.update([a,b])
        reskeys=[(str(c).strip(),int(n),str(ic).strip().replace('_','')) for c,n,ic in zip(x['prot_res_chain'],x['prot_res_resseq'],x['prot_res_icode'])]
        folder.mkdir(parents=True,exist_ok=True);canonical=folder/'canonical_ligand.sdf'
        with Chem.SDWriter(str(canonical)) as w:w.write(mol)
        mapping=dict(UID=uid,input_row=row,source_apo=str(source),canonical_ligand=str(canonical),atom_keys=keys,
          heavy=ctx['heavy'].tolist(),elements=x['prot_atom_element'],protein_residue_keys=reskeys,
          R5_residue_keys=[reskeys[i] for i in sorted(r5)],boundary_residue_keys=[reskeys[i] for i in sorted(boundary)],
          peptide_atom_pairs=x['prot_peptide_atom_pair_index'].T.tolist(),protein_bonds=x['prot_atom_bond_index'].T.tolist(),
          ligand_bonds=[[b.GetBeginAtomIdx(),b.GetEndAtomIdx(),str(b.GetBondType()),str(b.GetStereo())] for b in mol.GetBonds()],
          ligand_components=len(Chem.GetMolFrags(mol)),descriptors=ctx['descriptors'],source_meta=meta,
          scope='UID-specific immutable PT/receptor/ligand identity, atom order and environment. No across-UID cache merging or assumed missing chemistry. Connection metadata retained in source_meta.')
        dump(folder/'mapping.json',mapping)
        export_case(folder/'apo',mapping,x['prot_atom_pos_apo'].numpy(),valid=torch.isfinite(x['prot_atom_pos_apo']).all(-1).numpy())
        export_case(folder/'holo',mapping,ctx['p'].numpy(),ctx['l'].numpy(),ctx['valid'].numpy())
        result=finish_reference(root,uid,folder,deadline)
    except Exception as ex:
        folder.mkdir(parents=True,exist_ok=True);(folder/'traceback.log').write_text(traceback.format_exc())
        result=dict(UID=uid,status='REFERENCE_INPUT_ERROR',error=type(ex).__name__+':'+str(ex))
    result.update(CPU_seconds=usage()-before,wall_seconds=time.time()-start);dump(receipt,result);return result


def finish_reference(root,uid,folder,deadline):
    tool(root,'CCTBX',folder/'apo',folder/'holo',deadline)
    tool(root,'CCTBX',folder/'holo',folder/'holo',deadline)
    plif=tool(root,'PLIF',folder/'holo',folder/'holo',deadline)
    return dict(UID=uid,status='REFERENCE_CHECKED',PLIF_reference_status=plif.get('status'),
        PLIF_reference_eligible=plif.get('status')=='MEASURED' and (plif.get('native_count') or 0)>0,
        PLIF_reference_reason='EMPTY_REFERENCE' if plif.get('status')=='MEASURED' and not plif.get('native_count') else plif.get('error'),
        holo_scope=read(folder/'holo/scope.json'),apo_scope=read(folder/'apo/scope.json'))


def equivalent(a,b,ligand=True):
    """Exact serialized heavy coordinates/identities and ordered ligand chemistry."""
    import numpy as np
    from rdkit import Chem
    def atoms(path):
        return [line[12:27]+line[30:54]+line[76:78] for line in path.read_text().splitlines() if line.startswith(('ATOM  ','HETATM'))]
    if atoms(a/'protein.pdb')!=atoms(b/'protein.pdb'):return False
    if not ligand:return True
    x=Chem.SDMolSupplier(str(a/'ligand.sdf'),removeHs=False)[0];y=Chem.SDMolSupplier(str(b/'ligand.sdf'),removeHs=False)[0]
    if x is None or y is None:return False
    def signature(m):return ([ (z.GetAtomicNum(),z.GetIsotope(),z.GetFormalCharge(),str(z.GetChiralTag()),z.GetIsAromatic()) for z in m.GetAtoms()],[(z.GetBeginAtomIdx(),z.GetEndAtomIdx(),str(z.GetBondType()),str(z.GetStereo())) for z in m.GetBonds()])
    return signature(x)==signature(y) and np.array_equal(x.GetConformer().GetPositions(),y.GetConformer().GetPositions())


def select_cache(root,task,case,reference):
    selections={}
    for old in task['reuse_candidates']:
        source=Path(old['case'])
        if not (source/'protein.pdb').exists() or not (source/'ligand.sdf').exists():continue
        if not equivalent(case,source):continue
        for mode in MODES:
            if (case/(mode+'.json')).exists() or not (source/(mode+'.json')).exists():continue
            result=read(source/(mode+'.json'))
            if mode=='PB' and result.get('status')=='MEASURED' and result.get('version')=='0.6.5':
                names=['PB.json','posebusters_full.csv','posebusters_config.json']
            elif mode=='CCTBX' and (source/'cctbx_full.json').exists():
                full=read(source/('cctbx_full_chiral_parse_fixed.json' if (source/'cctbx_full_chiral_parse_fixed.json').exists() else 'cctbx_full.json'))
                # Reuse only complete native subresults. Partial attempts remain
                # historical evidence; new derivation must also measure missing items.
                if any(k not in full or full[k].get('status')=='NA' for k in GEOMETRY):continue
                names=['CCTBX.json','cctbx_full.json','cctbx_full_chiral_parse_fixed.json','chiral_validation.log','clashscore2.log','reduce.log']
            elif mode=='PLIF' and result.get('status')=='MEASURED' and result.get('preparation_branch')=='Reduce_NOFLIP_no_MMFF_H_only':
                oldref=source.parent/'holo'
                if not (oldref/'PLIF_reduce_counts.json').exists() or not (reference/'PLIF_reduce_counts.json').exists():continue
                if not equivalent(reference,oldref) or read(reference/'PLIF_reduce_counts.json')['rows']!=read(oldref/'PLIF_reduce_counts.json')['rows']:continue
                names=['PLIF.json','PLIF_reduce_counts.json','Peval_PLIF_reduce_H.pdb','Peval_PLIF_reduce_H.pdb.receipt.json']
            else:continue
            # Read-only links preserve native source receipts without duplicating logs.
            for name in names:
                if (source/name).exists() and not (case/name).exists():(case/name).symlink_to(source/name)
            selections[mode]=dict(source=str(source),exact_input_verified=True,protocol='existing pinned official same parameters; isolated Reduce status fix does not alter successful H preparation')
    dump(case/'reuse_selection.json',selections)
    return selections


def layers(folder,mapping):
    from shortcheck_joint_summary import outliers
    r5={tuple(str(v).strip() for v in k) for k in mapping['R5_residue_keys']};boundary={tuple(str(v).strip() for v in k) for k in mapping['boundary_residue_keys']}
    results={}
    for kind,ids in outliers(folder).items():
        grouped=dict(whole=sorted(ids),R5=[],boundary=[],outside=[],unassigned=[])
        for identity in sorted(ids):
            value=json.loads(identity);keys=[]
            if isinstance(value,list) and value and isinstance(value[0],list):
                keys=[tuple(str(v).strip() for v in a[:3]) for a in value if len(a)>=3]
            elif isinstance(value,list) and len(value)>=3 and str(value[1]).strip().lstrip('-').isdigit():keys=[tuple(str(v).strip() for v in value[:3])]
            if not keys:grouped['unassigned'].append(identity)
            else:
                if any(k in r5 for k in keys):grouped['R5'].append(identity)
                if any(k in boundary for k in keys):grouped['boundary'].append(identity)
                if not any(k in r5 or k in boundary for k in keys):grouped['outside'].append(identity)
        results[kind]=grouped
    return results


def candidate_job(args):
    root,index,deadline=args;root=Path(root);before=usage();started=time.time();cfg=config(root);t=cfg['tasks'][index]
    case=root/'candidates'/f'{index:05d}';receipt=case/'receipt.json'
    if receipt.exists():return read(receipt)
    case.mkdir(parents=True,exist_ok=True)
    base={k:t[k] for k in ['task_index','bank','checkpoint','protocol','uid','id','path','candidate','seed']}
    try:
        import torch
        torch.set_num_threads(1)
        ref=root/'references'/uid_name(t['uid']);r=read(ref/'receipt.json')
        if r['status']!='REFERENCE_CHECKED':raise ValueError('REFERENCE_INPUT_ERROR:'+r.get('error',''))
        mapping=read(ref/'mapping.json');pred=torch.load(t['path'],map_location='cpu',weights_only=True)
        assert pred['sample_uid']==t['uid'] and int(pred['candidate'])==t['candidate'],'CANDIDATE_ID_MISMATCH'
        base.update(seed=pred.get('seed',t['seed']),seed_source='prediction_header' if 'seed' in pred else 'source_inventory')
        p=pred['final_prot_atom_pos'].float();l=pred['final_lig_atom_pos'].float();valid=pred['final_prot_atom_valid'].bool()
        assert p.shape==(len(mapping['atom_keys']),3) and torch.isfinite(l).all(),'CANDIDATE_SHAPE_OR_LIGAND_INVALID'
        export_case(case,mapping,p.numpy(),l.numpy(),valid.numpy())
        reuse=select_cache(root,t,case,ref/'holo')
        results={m:tool(root,m,case,ref/'holo',deadline) for m in MODES}
        from shortcheck_joint_summary import native_summary,changes
        native=native_summary(case)
        geometry=layers(case,mapping)
        comparisons={}
        for stage in ['apo','holo']:
            comparisons[stage]=changes(ref/stage,case)
        base.update(status='TERMINAL_CHECKED',scope=read(case/'scope.json'),community=native,
            PB_physical_pass=results['PB'].get('all_measured_physical_checks_pass'),
            PLIF=results['PLIF'],PLIF_reference_eligible=r['PLIF_reference_eligible'],
            PLIF_reference_reason=r.get('PLIF_reference_reason'),geometry_layers=geometry,
            geometry_changes=comparisons,reused_modes=list(reuse),coordinate_metrics=t['coordinate_metrics'])
    except Exception as ex:
        (case/'traceback.log').write_text(traceback.format_exc())
        base.update(status='TERMINAL_INPUT_ERROR',error=type(ex).__name__+':'+str(ex))
    base.update(CPU_seconds=usage()-before,wall_seconds=time.time()-started);dump(receipt,base);return base


def run(root):
    from joint_postprocess_guard import directory_bytes,tree_stats
    cfg=config(root);assert not cfg['resume_training_authorized'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert (Path(cfg['interim'])/'completion.json').exists(),'INTERIM480_PRIORITY_WAIT_FOR_COMPLETION'
    lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shared=Path(cfg['shared_lock']).open('a');fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:16]);started=time.time()
    previous=read(root/'resource_state.json') if (root/'resource_state.json').exists() else dict(CPU_seconds=0,active_wall_seconds=0)
    cpu_before=usage();deadline=started+cfg['limits']['active_wall_seconds']-previous['active_wall_seconds'];limits=cfg['limits']
    def resources():
        live=tree_stats(os.getpid());cpu=previous['CPU_seconds']+sum(p['cpu'] for p in live)
        return dict(CPU_seconds=cpu,active_wall_seconds=previous['active_wall_seconds']+time.time()-started,new_bytes=directory_bytes(root))
    def stop_signal(*unused):dump(root/'stop.json',dict(reason='USER_OR_SIGNAL',unix=time.time()))
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    def phase(kind,tasks):
        worker=reference_job if kind=='references' else candidate_job
        with ProcessPoolExecutor(max_workers=16) as pool:
            todo=iter(tasks);pending=set();finished=[]
            for _ in range(16):
                try:pending.add(pool.submit(worker,(str(root),next(todo),deadline)))
                except StopIteration:break
            while pending:
                done,pending=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for f in done:finished.append(f.result())
                r=resources();dump(root/'resource_state.json',r)
                if r['CPU_seconds']>=limits['CPU_seconds']-4800 or r['active_wall_seconds']>=limits['active_wall_seconds']-30 or r['new_bytes']>=limits['new_bytes']-128*2**20:
                    dump(root/'stop.json',dict(reason='RESOURCE_LIMIT',**r))
                dump(root/'state.json',dict(status=kind.upper(),batch_finished=len(finished),active=len(pending),**r,updated_unix=time.time()))
                if not (root/'stop.json').exists():
                    for _ in done:
                        try:pending.add(pool.submit(worker,(str(root),next(todo),deadline)))
                        except StopIteration:break
            if (root/'stop.json').exists():raise RuntimeError('FULL_PANEL_STOPPED:'+str(root/'stop.json'))
        return finished
    status='FAILED';error=None
    try:
        pilot=cfg['pilot_indices']
        if (root/'first32_forecast.json').exists():
            forecast=read(root/'first32_forecast.json')
            assert all((root/'candidates'/f'{i:05d}/receipt.json').exists() for i in pilot)
            if (root/'compact_storage_forecast.json').exists():
                plan=read(root/'compact_storage_forecast.json');assert plan['native_duplicate_equality_verified']
                forecast=dict(forecast,predicted_new_GiB=plan['predicted_new_GiB'],within_limits=plan['within_limits'])
        else:
            pilot_ref_started=time.time()
            phase('references',list(dict.fromkeys(cfg['tasks'][i]['uid'] for i in pilot)))
            pilot_ref_wall=time.time()-pilot_ref_started;pilot_candidate_started=time.time()
            pilot_rows=phase('pilot32',pilot);pilot_candidate_wall=time.time()-pilot_candidate_started
            r=resources();refs=[read(p) for p in (root/'references').glob('*/receipt.json')]
            cand_cpu=sum(x['CPU_seconds'] for x in pilot_rows);ref_cpu=sum(x['CPU_seconds'] for x in refs)
            forecast_cpu=cand_cpu/32*7348+ref_cpu/len(refs)*len(cfg['input_rows'])
            forecast_wall=1.25*(pilot_ref_wall/len(refs)*len(cfg['input_rows'])+pilot_candidate_wall/32*7348)
            ref_bytes=directory_bytes(root/'references');cand_bytes=directory_bytes(root/'candidates')
            forecast_disk=1.25*(ref_bytes/len(refs)*len(cfg['input_rows'])+cand_bytes/32*7348)+r['new_bytes']-ref_bytes-cand_bytes
            forecast=dict(first_original_tasks=32,reference_UIDs=len(refs),measured_candidate_CPU_seconds=cand_cpu,
              measured_reference_CPU_seconds=ref_cpu,actual=r,predicted_full_CPU_hours=forecast_cpu/3600,
              predicted_wall_hours=forecast_wall/3600,predicted_new_GiB=forecast_disk/2**30,
              statuses=dict(Counter(x['status'] for x in pilot_rows)),
              pilot_reference_wall_seconds=pilot_ref_wall,pilot_candidate_wall_seconds=pilot_candidate_wall,
              method='Natural input-diverse32 original tasks. Candidate/reference CPU, parallel phase wall and disk extrapolated separately; wall/disk include25% margin. Shared469 references not multiplied by7348.',
              within_limits=forecast_cpu<limits['CPU_seconds'] and forecast_wall<limits['active_wall_seconds'] and forecast_disk<limits['new_bytes'])
            dump(root/'first32_forecast.json',forecast)
        print(json.dumps(forecast),flush=True)
        if not forecast['within_limits']:
            status='FIRST32_COMPLETE_BUDGET_REVIEW_REQUIRED'
        else:
            phase('references',list(cfg['input_rows']))
            phase('terminals',[i for i in range(7348) if i not in set(pilot)])
            status='FULL7348_COMPLETE_WITH_APPLICABILITY_AND_FAILURES'
    except BaseException as ex:
        error=type(ex).__name__+':'+str(ex);(root/'controller_traceback.log').write_text(traceback.format_exc())
    finally:
        r=resources();r['CPU_seconds']=previous['CPU_seconds']+usage()-cpu_before
        dump(root/'resource_state.json',r)
        rows=[read(p) for p in sorted((root/'candidates').glob('*/receipt.json'))];refs=[read(p) for p in sorted((root/'references').glob('*/receipt.json'))]
        dump(root/'rows.json',rows);dump(root/'reference_rows.json',refs)
        dump(root/'completion.json',dict(status=status,error=error,terminals=len(rows),expected=7348,reference_UIDs=len(refs),
            resources=r,all_owned_children_reaped=len(tree_stats(os.getpid()))==1,finished_unix=time.time(),training_remains_paused=True))
        dump(root/'state.json',read(root/'completion.json'));fcntl.flock(shared,fcntl.LOCK_UN);shared.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    if error:raise RuntimeError(error)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);a=p.parse_args()
    (prepare if a.mode=='prepare' else run)(a.root)
