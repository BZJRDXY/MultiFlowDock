"""Frozen diagnostic generator only: original Gaussian/O, zero updates."""
from pathlib import Path
from dataclasses import replace
import argparse
import gc
import json
import os
import sys
import time
import traceback


def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists(),p;p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def main(root,gpu,q0_index,indices,label):
    c=read(root/'contract.json');cfg=read(root/'sampling_config.json');assert q0_index in cfg['q0_indices'];assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu);assert read(Path(c['old_RL'])/'state.json')['status']=='USER_PAUSED'
    assert (root/'R0_semantic_closure.json').exists() and (root/'R1_direction_analysis.json').exists();os.sched_setaffinity(0,c['CPU_affinity']);sys.path[:0]=[str(root/'source'),str(root/'source/scripts')]
    import torch
    from train_dynamic_v2 import _activate_upstream,_move
    _activate_upstream(Path('/data/fast2/users/wuzheyu/software/equiformer_v3_upstream'))
    from infer_raw_complex import load_dynamic
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.contracts import BuildProfile,TARGET_ARTIFACT_TYPES
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.dynamic_v2.state import build_inference_state
    from multiflowdock.dynamic_v2.rl_policy import stochastic_rollout,detach_state
    from multiflowdock.dynamic_v2.recovery import atomic_torch_save
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);device=torch.device('cuda:0');model=load_dynamic(Path(cfg['checkpoint']),device).requires_grad_(False).eval();model.cfg=replace(model.cfg,activation_checkpointing=False);model.backbone.activation_checkpointing=False;model.backbone.checkpoint_eval_with_grad=False
    assert not any(p.requires_grad for p in model.parameters())
    panel=read(root/'selected40_existing_feedback.json')['entries'];loaders={};records=[];started=time.monotonic();counter=dict(network_forwards=0)
    def before_forward(*unused):counter['network_forwards']+=1
    hook=model.register_forward_pre_hook(before_forward)
    for index in indices:
        if (root/'stop.json').exists():raise RuntimeError('USER_STOP')
        entry=panel[index];row=entry['input_row'];folder=root/f'trajectories/q0_{q0_index}';folder.mkdir(parents=True,exist_ok=True)
        if row['root'] not in loaders:loaders[row['root']]=StrictPTV2Loader(row['root'],profile=BuildProfile.INPUT_ONLY)
        sample=loaders[row['root']].load_index(row['index']);assert sample.meta['sample_uid']==entry['UID'] and sample.targets is None and not set(sample.opened_artifacts)&set(TARGET_ARTIFACT_TYPES)
        batch=_move(collate_strict_pt_v2([sample]).inputs,device);site=torch.load(root/f'sites/s{index:02d}.pt',map_location='cpu',weights_only=True);assert site['sample_uid']==entry['UID'];pocket=site['pocket'].bool().to(device);center=site['center'].to(device)
        seed=20261016+index*1009+q0_index*1000003;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad():initial=build_inference_state(batch,pocket,generator=torch.Generator(device=device).manual_seed(seed),initial_center=center)
        assert float(initial.t)==0 and not torch.count_nonzero(initial.prot_frame_translation_raw) and not torch.count_nonzero(initial.prot_frame_rotation_raw) and not torch.count_nonzero(initial.prot_chi) and not torch.count_nonzero(initial.lig_torsion)
        q0err=float((initial.prot_atom_pos-batch['prot_atom_pos_apo']).norm(dim=-1).max());assert q0err<.002
        for group in range(4):
            file=folder/f's{index:02d}_g{group}.pt';noise=2026101800+q0_index*1000003+index*1009+group*9176
            if file.exists():
                old=torch.load(file,map_location='cpu',weights_only=False,mmap=True);assert old['model_sha256']==cfg['checkpoint_sha256'] and old['q0_seed']==seed and old['noise_seed']==noise;records.append(dict(index=index,group=group,path=str(file),status=old['status'],reused=True));del old;continue
            tick=time.monotonic();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats();start_forwards=counter['network_forwards'];failure=None
            try:
                with torch.no_grad():final,trace=stochastic_rollout(model,batch,pocket,initial,cfg['policy'],noise_seed=noise,record=True)
                assert len(trace)==20 and abs(float(final.t)-1)<1e-5
            except Exception as exc:
                if 'DYNAMIC_V2_COVALENT_PROJECTION_NOT_CONVERGED' not in str(exc):raise
                trace=getattr(exc,'rl_trace',[]);final=getattr(exc,'rl_state',initial);failure=dict(type=type(exc).__name__,error=str(exc),classification='GENERATED_TRANSITION_FAILURE',not_tool_NA=True)
            torch.cuda.synchronize();final=detach_state(final,'cpu');status='COMPLETE' if failure is None else 'GENERATED_INVALID_PARTIAL_PATH';shapes=[tuple(step['state'].prot_atom_pos.shape) for step in trace]
            assert all(shape==tuple(final.prot_atom_pos.shape) for shape in shapes)
            payload=dict(UID=entry['UID'],panel_index=index,group=group,q0_index=q0_index,q0_seed=seed,noise_seed=noise,model_sha256=cfg['checkpoint_sha256'],component=str(cfg['checkpoint']),global_step=96700,
                status=status,trace=trace,final_state=final,failure=failure,behavior_version='fixed_step96700',policy=cfg['policy'],protocol='known_site8_originalO_exact_apo_originalseed_euler20_bf16',
                initial_apo_max_numeric_error_A=q0err,INPUT_ONLY_opened_artifacts=list(sample.opened_artifacts),no_target_in_observation=True,train_backward=0,optimizer_step=0,
                wall_seconds=time.monotonic()-tick,network_forwards=counter['network_forwards']-start_forwards,peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                physical_states_saved=len(trace)+1 if failure is None else max(1,len(trace)),full20_transitions_saved=len(trace)==20 and failure is None,
                final_state_role='X20' if failure is None else 'last_valid_state_also_in_trace_not_a_new_terminal',
                valid_physical_transitions=20 if failure is None else max(0,len(trace)-1))
            atomic_torch_save(payload,file);small={k:payload[k] for k in ['UID','panel_index','group','q0_index','q0_seed','noise_seed','status','wall_seconds','network_forwards','peak_allocated_GiB','physical_states_saved','full20_transitions_saved']};small.update(path=str(file),bytes=file.stat().st_size);write(file.with_suffix('.json'),small);records.append(small);print(json.dumps(dict(event='DIAGNOSTIC_PATH_SAVED',**small)),flush=True)
        batch=None;sample=None;initial=None;trace=None;gc.collect();torch.cuda.empty_cache()
    hook.remove();write(root/f'{label}_generation_complete.json',dict(status='REQUESTED_DIAGNOSTIC_GENERATION_FINISHED',records=records,network_forwards_this_process=counter['network_forwards'],wall_seconds=time.monotonic()-started,backwards=0,optimizer_steps=0,A_B_share_paths=True,new_population_not_old_RL=True))
    print('FROZEN_DIAGNOSTIC_GENERATION_COMPLETE',label,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--gpu',type=int,required=True);p.add_argument('--q0',type=int,required=True);p.add_argument('--indices',required=True);p.add_argument('--label',required=True);a=p.parse_args();main(a.root,a.gpu,a.q0,list(map(int,a.indices.split(','))),a.label)
