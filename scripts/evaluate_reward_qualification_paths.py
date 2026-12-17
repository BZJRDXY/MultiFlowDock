"""CPU physical-path measurements and one pinned terminal panel per path."""
from pathlib import Path
import argparse
import json
import os
import sys
import time


def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists(),p;p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def physical_error_classification(errors):
    """An invalid INPUT/X0 is a contract failure, not a generated penalty."""
    if errors[0]:raise ValueError('INPUT_Q0_INVARIANT_CONTRACT_FAILURE:'+str(errors[0]))
    return [dict(step=t,reasons=e) for t,e in enumerate(errors) if e]


def one(root,file):
    c=read(root/'contract.json');sys.path[:0]=[str(root/'source'),str(root/'source/scripts'),str(root)];os.sched_setaffinity(0,c['CPU_affinity'])
    import torch
    import numpy as np
    from reward_qualification_measurements import Measurements
    from reward_qualification_path import PathMeasurements
    from joint_trajectory_reward import rewards
    from multiflowdock.dynamic_v2.rl_policy import gaussian_log_prob
    from multiflowdock.dynamic_v2 import state as sm
    torch.set_num_threads(1);saved=torch.load(file,weights_only=False,map_location='cpu');i=saved['panel_index'];j=saved['q0_index'];g=saved['group'];folder=root/f'evaluation/q0_{j}/s{i:02d}_g{g}';folder.mkdir(parents=True,exist_ok=True);receipt=folder/'measurement.json'
    if receipt.exists():return read(receipt)
    tick=time.monotonic();ctx=torch.load(root/f'contexts/s{i:02d}.pt',weights_only=False,map_location='cpu');assert ctx['UID']==saved['UID'];m=Measurements(ctx);scales=read(root/'R1_candidate_scales.json')['rows'][i]
    # Geometry-only cache omitted this deterministic collation index. Restore
    # from its retained original sample offsets; no atom/edge/mask alteration.
    batch=ctx['geometry_batch'];ptr=batch['res_ptr'];batch['res_batch']=torch.repeat_interleave(torch.arange(len(ptr)-1),ptr[1:]-ptr[:-1])
    if saved['status']!='COMPLETE':
        result=dict(index=i,UID=ctx['UID'],q0_index=j,group=g,status='DEFINED_GENERATED_INVALID',RA=-2.,RB=-2.,path=str(file),failure=saved['failure'],actual_trace_states=len(saved['trace']),not_a_complete20_transition_path=True,tool_NA_not_synthesized=True)
        write(receipt,result);return result
    states=[r['state'] for r in saved['trace']]+[saved['final_state']];assert len(states)==21 and len(saved['trace'])==20
    tvals=[float(s.t) for s in states];assert max(abs(t-v/20) for v,t in enumerate(tvals))<1e-5
    assert all(s.prot_atom_pos.shape==ctx['p'].shape and s.lig_atom_pos.shape==ctx['l'].shape for s in states),'COORDINATE_MAPPING_SHAPE_CONTRACT_FAILURE'
    assert saved['initial_apo_max_numeric_error_A']<.002,'INPUT_APO_NUMERICAL_CONTRACT_FAILURE'
    physical_errors=[m.invalid(s.prot_atom_pos.numpy(),s.lig_atom_pos.numpy()) for s in states];generated_errors=physical_error_classification(physical_errors)
    if generated_errors:
        result=dict(index=i,UID=ctx['UID'],q0_index=j,group=g,status='DEFINED_GENERATED_INVALID',RA=-2.,RB=-2.,path=str(file),generated_invalid_states=generated_errors,
            actual_states=21,actual_transitions=20,last_step_included=True,preserved_complete_physical_path=True,fixed_group_denominator_retained=True,tool_NA_not_synthesized=True)
        write(receipt,result);return result
    logp_errors=[]
    for record in saved['trace']:
        lp,_=gaussian_log_prob(record['behavior_mean'],record['actions'],record['masks'],record['sigma']);logp_errors.append(abs(float(lp.double())-record['behavior_logp']))
    assert max(logp_errors)<.02
    physical_cache=folder/'physical_measurement.json'
    if physical_cache.exists():
        physical=read(physical_cache);assert physical['path']==str(file);pathmetrics=physical['pathmetrics'];recovery_curve=physical['recovery_curve'];projection=physical['projection']
    else:
        raw_path=folder/'raw_path_measurements.npz'
        pathmetrics=PathMeasurements(root,ctx,scales).measure(states,None if raw_path.exists() else raw_path)
        pathmetrics['raw_geometry_and_all_contact_identity_arrays']=str(raw_path)
        recovery_curve=[m.recovery(s.prot_atom_pos,s.lig_atom_pos) for s in states]
        projection=[]
        with torch.no_grad():
            for t,s in enumerate(states[1:],1):
                tr,rot=sm._complete_dependent_frame_context(ctx['geometry_batch'],s.prot_frame_translation_raw,s.prot_frame_rotation_raw)
                _,pre=sm.decode_state_coordinates(ctx['geometry_batch'],lig_translation=s.lig_translation,lig_rotation=s.lig_rotation,lig_torsion=s.lig_torsion,prot_frame_translation=tr,prot_frame_rotation=rot,prot_chi=s.prot_chi)
                d=(s.prot_atom_pos-pre).norm(dim=-1);projection.append(dict(after=t,max_A=float(d.max()),RMS_A=float(d.square().mean().sqrt()),max_atom_index=int(d.argmax()),preO_not_legal_node=True))
        write(physical_cache,dict(path=str(file),pathmetrics=pathmetrics,recovery_curve=recovery_curve,projection=projection))
    final=states[-1];community=Path(read(root/'selected40_existing_feedback.json')['source_root']);sys.path.insert(0,str(community/'source/scripts'))
    from run_terminal_community_full import export_case
    from joint_postprocess_guard import run_bounded
    export_case(folder,ctx['mapping'],final.prot_atom_pos.numpy(),final.lig_atom_pos.numpy(),torch.isfinite(final.prot_atom_pos).all(-1).numpy())
    software=Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016/software');pythons=dict(PB=software/'mm/bin/python',CCTBX=software/'community_eval/molprobity/bin/python',PLIF=software/'community_eval/plif203/bin/python')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(community/'source')+':'+str(community/'source/scripts'),COFLOWDOCK_REDUCE_BINARY=str(Path(c['old_RL'])/'reduce_status_repair/reduce_status_fixed'));tool_receipts=[]
    selected_tools={}
    def ready(mode,target):
        if not (target/(mode+'.json')).exists():return False
        if mode=='PLIF':
            if read(target/'PLIF.json').get('status')!='MEASURED':return False
            m.plif(target) # Count/schema mismatch is a contract error, not retryable noise.
        elif mode=='CCTBX':
            from reward_qualification_measurements import native_events
            try:native_events(target)
            except ValueError as e:
                if str(e).startswith('NATIVE_GEOMETRY_UNDEFINED:'):return False
                raise
        elif read(target/'PB.json').get('status')=='NA':return False
        return True
    for mode,python in pythons.items():
        if not (folder/(mode+'.json')).exists() and not (folder/(mode+'_official.log')).exists():
            r=run_bounded([python,community/'source/scripts/terminal_community_tools.py',mode,folder,Path(ctx['reference_path'])/'holo'],root,folder/(mode+'_official.log'),timeout=240,env=env,limit=256*1024**2);tool_receipts.append(r)
        target=folder
        if not ready(mode,target):
            target=folder/(mode+'_technical_retry1');target.mkdir(exist_ok=True)
            # Same complete input, one bounded technical retry in a separate
            # folder. Never overwrite the original failed attempt or resample.
            export_case(target,ctx['mapping'],final.prot_atom_pos.numpy(),final.lig_atom_pos.numpy(),torch.isfinite(final.prot_atom_pos).all(-1).numpy())
            if not (target/(mode+'_official.log')).exists():
                r=run_bounded([python,community/'source/scripts/terminal_community_tools.py',mode,target,Path(ctx['reference_path'])/'holo'],root,target/(mode+'_official.log'),timeout=240,env=env,limit=256*1024**2);tool_receipts.append(r)
            if not ready(mode,target):raise RuntimeError('NATIVE_TOOL_UNDEFINED_AFTER_SAME_INPUT_RETRY:'+mode+':'+str(target))
        selected_tools[mode]=str(target)
    plif=m.plif(selected_tools['PLIF']);terminal=dict(**{k:recovery_curve[-1][k] for k in ['L','B5','BO','X','SC']},**{k:plif[k] for k in ['IA','IB']})
    rawG=m.geometry_events(selected_tools['CCTBX']);rawC=m.collision_events(final.prot_atom_pos,final.lig_atom_pos);agg=m.aggregate(rawG,rawC,scales);terminal.update({k:agg[k] for k in ['G','CPP','CPL','CLL']});constant=['CLL'] if not bool(ctx['geometry_batch']['lig_torsion_action_valid'].any()) else []
    score=rewards(terminal,recovery_curve[-1]['S2'],constant_risk_axes=constant)
    result=dict(index=i,UID=ctx['UID'],q0_index=j,group=g,status='MEASURED_PATH_BUDGET_CALIBRATION_PENDING',path=str(file),axes=terminal,terminal_candidate=score,full_returns_not_filled=True,
        PLIF=plif,PB=read(Path(selected_tools['PB'])/'PB.json'),geometry_raw=rawG,collision_raw=rawC,aggregates=agg,path_measurements=pathmetrics,recovery_curve=recovery_curve,projection_diagnostics=projection,
        actual_states=21,actual_transitions=20,last_step_included=True,physical_invariants_checked=True,saved_mean_density_max_abs_error=max(logp_errors),
        density_scope='Saved means/actions Gaussian arithmetic only, not a new network probability recompute; original sampling/probability code reused.',
        supplementary_preO_decodes=20,physical_quality_nodes_reused_no_O_rebuild=True,tools=tool_receipts,selected_native_outputs=selected_tools,wall_seconds=time.monotonic()-tick,proved_constant_risk_axes=constant,
        no_model_calls_or_training=True,geometry_reward_scope='Connecting inter-residue native angle/bond events plus omega/Rama/rotamer/Cbeta/chiral; internal angles/bonds remain in original full native output, not proved inactive or scientifically qualified.')
    write(receipt,result);print(json.dumps(dict(event='SHARED_PATH_AND_TERMINAL_MEASURED',index=i,q0=j,group=g,seconds=result['wall_seconds'],S2=recovery_curve[-1]['S2'],F1=result['PLIF']['F1'])),flush=True);return result


def main(root,q0,indices,label,workers=1):
    sys.path[:0]=[str(root/'source'),str(root/'source/scripts'),str(root)]
    from reward_qualification_path import ContactHistory
    pair=(1,2);h=ContactHistory({});assert h.describe({pair:.4},{})[pair]['redamage']==0.;h.update({pair:.4});assert h.describe({pair:.4},{})[pair]['redamage']==0.
    h.update({});assert h.describe({pair:.4},{})[pair]['redamage']>0.
    assert physical_error_classification([[],['LIGAND_CHIRAL_INVERSION']])[0]['step']==1
    try:physical_error_classification([['ENCODED_COVALENT_INVARIANT_BREAK'],[]])
    except ValueError:pass
    else:raise AssertionError('INPUT_FAILURE_WAS_SILENTLY_PENALIZED')
    check=root/'path_measurement_classification_checks.json'
    if not check.exists():write(check,dict(new_contact_not_redamage=True,persistent_contact_not_redamage=True,repaired_then_return_redamage=True,generated_invalid_keeps_group=True,INPUT_invalid_contract_failure=True,network_calls=0))
    files=[root/f'trajectories/q0_{q0}/s{i:02d}_g{g}.pt' for i in indices for g in range(4)]
    assert 1<=workers<=4 and workers<=len(read(root/'contract.json')['CPU_affinity'])
    if workers==1:rows=[one(root,p) for p in files]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        import multiprocessing
        # Separate native guard processes retain their own wait4 accounting;
        # the existing outer stage guard charges the whole process tree once.
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:rows=list(pool.map(partial(one,root),files,chunksize=1))
    file=root/(label+'_measurement_complete.json');write(file,dict(rows=[dict(index=r['index'],group=r['group'],q0_index=r['q0_index'],status=r['status']) for r in rows],n=len(rows),CPU_workers=workers,model_calls=0,scope='One shared measurements route, terminal-only candidate scores until path calibration; both A/B use same physical paths.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--q0',type=int,required=True);p.add_argument('--indices',required=True);p.add_argument('--label',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();main(a.root,a.q0,list(map(int,a.indices.split(','))),a.label,a.workers)
