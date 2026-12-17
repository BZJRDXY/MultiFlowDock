"""Bounded frozen-checkpoint Global diagnostics. No optimizer or training writes."""
import argparse
from contextlib import ExitStack,contextmanager
import copy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import types


def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def prepare(root,run,population):
    root.mkdir(exist_ok=False)
    evaluations=[]
    for epoch in (1,5):
        records=[json.loads(s) for s in (run/'training'/f'evaluation_epoch{epoch:04d}.jsonl').open()]
        table={r['UID']:r for r in records}
        if len(records)!=4246 or len(table)!=4246:raise ValueError('FULL_EVALUATION_REQUIRED')
        evaluations.append(table)
    a,b=evaluations
    rows=json.loads((population/'population.json').read_text())['training']
    sizes={r['UID']:r for r in json.loads((population/'size_descriptors.json').read_text())}
    def recall(row):
        m=row['metrics'];return m['true_positive']/max(1,m['target_residues'])
    rng=random.Random(20261117);chosen=[];strata={}
    pools={
        'lost_high_recall':sorted((u for u in a if recall(a[u])>=.8 and recall(b[u])<.8),key=lambda u:recall(b[u])-recall(a[u])),
        'rescued_low_recall':sorted((u for u in a if recall(a[u])<.2 and recall(b[u])>=.2),key=lambda u:recall(a[u])-recall(b[u])),
        'stable_good':[u for u in a if recall(a[u])>=.8 and recall(b[u])>=.8],
        'stable_bad':[u for u in a if recall(a[u])<.5 and recall(b[u])<.5]}
    for label,pool in pools.items():
        ordered=list(pool)
        if label.startswith('stable'):rng.shuffle(ordered)
        # Half extreme, half reproducible random cases from that stratum.
        picks=ordered[:6];rest=ordered[6:];rng.shuffle(rest);picks+=rest[:6]
        for u in picks:
            if u not in chosen:chosen.append(u);strata[u]=label
    for row in rows:
        if row['id'] in ('6h9v','7bka','3vdc','2xys','4kmu','4kn7','3cf1') and row['UID'] not in chosen:
            chosen.append(row['UID']);strata[row['UID']]='named_mechanism_or_size_control'
    rest=[r['UID'] for r in rows if r['UID'] not in chosen];rng.shuffle(rest)
    for u in rest[:64-len(chosen)]:chosen.append(u);strata[u]='random_coverage_control'
    selected=[]
    by_uid={r['UID']:r for r in rows}
    for u in chosen:
        selected.append(dict(by_uid[u],diagnostic_stratum=strata[u],original_index=next(i for i,r in enumerate(rows) if r['UID']==u),sizes=sizes[u]))
    gradients=[]
    for label in pools:
        eligible=[r['UID'] for r in selected if strata[r['UID']]==label and sizes[r['UID']]['residues']<=1800 and sizes[r['UID']]['pair_size']<=80000]
        gradients.extend(eligible[:2])
    put(root/'panel.json',dict(training=selected,gradient_UIDs=gradients,
        scope='diagnostic_selection_not_unbiased_population_estimate',run=str(run),population=str(population)))
    print(json.dumps(dict(selected=len(selected),gradient_cases=len(gradients),formal_updates=0)))


@contextmanager
def lease(output,gpu,uuid):
    import fcntl
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),
            (Path('/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks')/f'gpu{gpu}.lock',fcntl.LOCK_EX),
            (output/'writer.lock',fcntl.LOCK_EX)]:
            fd=stack.enter_context(path.open('a'));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        actual,memory,util=[x.strip() for x in row.split(',')]
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if actual!=uuid or float(memory)>128 or float(util)!=0 or uuid in apps:raise ValueError('DIAGNOSTIC_GPU_NOT_IDLE')
        yield


def probe(args):
    sys.path[:0]=[str(args.source),str(args.source/'scripts'),str(args.source/'tools')]
    from train_retained_fit100_ddp import GPU_UUIDS
    if args.gpu not in (0,1,2):raise ValueError('ONLY_AUTHORIZED_DIAGNOSTIC_GPU012')
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUIDS[args.gpu]
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    import numpy as np
    from sklearn.metrics import average_precision_score
    from train_static_dp53 import configure_precision
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_dp53 import DP53LossWeights,build_pocket_targets
    from multiflowdock.train.static_retained_multi_reference import loss_for
    from multiflowdock.train.static_instance_policy import ORIGINAL_ONLY
    from multiflowdock.train.static_pt_v2_loss_adapter import bind_static_heavy_targets
    from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
    torch.set_num_threads(4);torch.manual_seed(20261117);torch.use_deterministic_algorithms(True)
    configure_precision('fp32')
    panel=json.loads((args.root/'panel.json').read_text());rows=panel['training']
    run=Path(panel['run']);population=Path(panel['population'])
    recipe=json.loads((run/'recipe_eval5.json').read_text())
    output=args.root/('parent' if args.epoch==0 else f'epoch{args.epoch}')
    output.mkdir(exist_ok=False);start=time.monotonic();calls=0;data=None
    with lease(output,args.gpu,GPU_UUIDS[args.gpu]):
        try:
            ck,sd=checkpoint_static_state(recipe['parent'])
            parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(sd,strict=True)
            model,migration=migrate_parent(parent);del parent,sd
            component_root=Path(recipe['component_checkpoint_root'])
            def load_epoch(ep):
                state=torch.load(component_root/f'epoch{ep:04d}.pt',map_location='cpu',mmap=True,weights_only=False)
                model.load_state_dict(state['model'],strict=True)
                del state
            if args.epoch:load_epoch(args.epoch)
            model.cuda();model.set_phase('global');model.eval()
            other_head=None
            if args.epoch in (1,5):
                state=torch.load(component_root/f'epoch{6-args.epoch:04d}.pt',map_location='cpu',mmap=True,weights_only=False)
                other_head=copy.deepcopy(model.global_pocket)
                other_head.load_state_dict({k.removeprefix('global_pocket.'):v for k,v in state['model'].items() if k.startswith('global_pocket.')})
                del state
            architecture=dict(parameters=sum(p.numel() for p in model.parameters()),
                global_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                protein_blocks=len(model.protein_blocks),ligand_blocks=len(model.ligand_blocks),
                global_blocks=len(model.global_pair_mixer.blocks),pairformer_blocks=len(model.local_pairformer.blocks),
                sparse_blocks=len(model.cross_blocks),intra_recycles=model.intra_recycle_steps,
                global_recycles=model.global_recycle_steps,sparse_recycles=model.sparse_recycle_steps,
                hidden=model.hidden,pair_hidden=model.pair_hidden)
            put(output/'architecture.json',architecture)
            policies=json.loads((population/'policies.json').read_text())
            data=InstanceReferenceData(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=4,cache_entries=8,
                equivalent_samples={},instance_reference_policies={r['UID']:policies[r['UID']] for r in rows if r['UID'] in policies})
            weights=DP53LossWeights(1,1,1,1)
            def score(logits,truth,known,threshold=0):
                logits=logits.detach().float().cpu();truth=truth.cpu();known=known.cpu()
                pred=logits>=threshold;t=truth&known;n=int(t.sum())
                tp=int((pred&t).sum());fp=int((pred&~truth&known).sum());fn=int((~pred&t).sum())
                return dict(recall=tp/max(1,n),precision=tp/max(1,tp+fp),iou=tp/max(1,tp+fp+fn),
                    predicted=int(pred.sum()),target=n,known=int(known.sum()),tp=tp,fp=fp,fn=fn,
                    average_precision=float(average_precision_score(truth[known].numpy(),logits[known].numpy())) if n else None)
            track={};hooks=[]
            def pocket_input(module,inputs):track['features']=inputs[0].detach()
            def pocket_output(module,inputs,result):track['correction']=result.detach()
            def mixer_start(*_):track['pass']+=1
            hooks+=[model.global_pocket.register_forward_pre_hook(pocket_input),model.global_pocket.register_forward_hook(pocket_output),model.global_pair_mixer.register_forward_pre_hook(mixer_start)]
            original_route=model._residue_route
            def route_method(self,proximity):
                result=original_route(proximity);track['routes'][track['pass']]=result.detach().cpu();return result
            model._residue_route=types.MethodType(route_method,model)
            def norm_hook(name):
                def collect(module,inputs,result):
                    tensor=result[0] if isinstance(result,tuple) else result
                    track['norms'].append(dict(module=name,global_pass=track['pass'],finite=bool(torch.isfinite(tensor).all()),rms=float(tensor.float().square().mean().sqrt())))
                return collect
            for name,blocks in [('protein',model.protein_blocks),('ligand',model.ligand_blocks),('global',model.global_pair_mixer.blocks)]:
                for j,block in enumerate(blocks):hooks.append(block.register_forward_hook(norm_hook(f'{name}.{j}')))
            original_results=None
            if args.epoch:original_results={x['UID']:x for x in (json.loads(s) for s in (run/'training'/f'evaluation_epoch{args.epoch:04d}.jsonl').open())}
            diagnostics=[]
            for index,row in enumerate(rows):
                data.prefetch_inputs(range(index,min(len(rows),index+4)))
                x,_=data.forward_inputs(index);track.clear();track.update({'pass':0,'routes':{},'norms':[]})
                seed=torch.Generator(device='cuda:0').manual_seed(recipe['seed']+args.epoch*4246+row['original_index'])
                with torch.no_grad():result=model(**x,seed_generator=seed)
                calls+=1
                legacy,inputs,targets=data.loss_inputs(index)
                with torch.no_grad():loss,terms,stats,aux=loss_for(result,inputs,targets,weights,legacy=legacy,cfg=data.cfg)
                # Global policy targets are the reviewed union; reproduce it
                # without using any reference to choose a forward route.
                original=build_pocket_targets(inputs,targets)
                policy=inputs.get('_loss_instance_references')
                if policy and policy['status'] not in ORIGINAL_ONLY:
                    from multiflowdock.train.static_instance_references import reference_plan
                    plan,_,_=reference_plan(original,inputs['prot_res_pos'],result.seed_index,result.static,policy['entries'])
                    truth=torch.stack([v.target.pocket for v in plan]).any(0)
                    known=truth|torch.stack([v.target.known for v in plan]).all(0)
                else:truth,known=original.pocket,original.known
                final=result.initial_pocket_logits.detach();prior=final-track['correction'].flatten()
                record=dict(UID=row['UID'],id=row['id'],stratum=row['diagnostic_stratum'],
                    main=score(final,truth,known),prior=score(prior,truth,known),
                    broad_recall=float((result.workspace_res_mask&truth).sum()/truth.sum().clamp_min(1)),
                    original_broad_recall=float((result.original_broad_res_mask&truth).sum()/truth.sum().clamp_min(1)),
                    broad_count=int(result.workspace_res_mask.sum()),stage_routes={str(k):score(v,truth,known) for k,v in track['routes'].items()},
                    thresholds={str(t):score(final,truth,known,t) for t in (-2.,-1.,-.5,0.,.5,1.)},
                    feature_norms=track['norms'],loss=float(loss),losses={k:float(v) for k,v in terms.items()},
                    correction_positive_mean=float(track['correction'].flatten()[truth].mean()),
                    correction_negative_mean=float(track['correction'].flatten()[known&~truth].mean()))
                if other_head is not None:
                    with torch.no_grad():swapped=prior+other_head(track['features']).flatten()
                    record['other_epoch_head_same_backbone']=score(swapped,truth,known)
                if original_results:
                    old=original_results[row['UID']]['metrics']
                    record['replay_matches_saved']=all(stats[k]==old[k] for k in ('true_positive','false_positive','false_negative','predicted_residues','target_residues'))
                if not diagnostics:
                    endpoint=build_static_endpoint_labels(bind_static_heavy_targets(legacy,inputs,targets,complete_heavy_residues_only=True),device=torch.device('cuda:0'))
                    record['endpoint_semantics']=dict(residue_source_key='coflow_static_holo_res_pos',ligand_atoms=len(endpoint.ligand_pos),residues=len(endpoint.residue_pos))
                np.savez_compressed(output/(row['UID'].split(':')[-1]+'.npz'),
                    logits=final.cpu().numpy(),prior=prior.cpu().numpy(),truth=truth.cpu().numpy(),known=known.cpu().numpy(),
                    broad=result.workspace_res_mask.cpu().numpy())
                diagnostics.append(record);put(output/'results.json',diagnostics)
                put(output/'state.json',dict(status='RUNNING',done=len(diagnostics),population=len(rows),main_forwards=calls,formal_updates=0))
                del result,legacy,inputs,targets,loss,terms,final,prior,x
            for hook in hooks:hook.remove()
            model._residue_route=original_route
            if args.gradients:
                gradient_records=[]
                for epoch in (1,5):
                    load_epoch(epoch);model.set_phase('global');model.eval()
                    for uid in panel['gradient_UIDs']:
                        index=next(i for i,r in enumerate(rows) if r['UID']==uid)
                        x,_=data.forward_inputs(index)
                        with torch.autograd.graph.save_on_cpu(pin_memory=False):
                            result=model(**x,instance_seed_index=0);calls+=1
                            legacy,inputs,targets=data.loss_inputs(index)
                            total,terms,stats,aux=loss_for(result,inputs,targets,weights,legacy=legacy,cfg=data.cfg)
                            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
                            g1=torch.autograd.grad(terms['global_pocket'],[p for _,p in named],retain_graph=True,allow_unused=True)
                            g2=torch.autograd.grad(terms['global_distance'],[p for _,p in named],allow_unused=True)
                        families={}
                        for (name,param),left,right in zip(named,g1,g2):
                            family=name.split('.')[0];v=families.setdefault(family,dict(pocket_norm2=0.,distance_norm2=0.,dot=0.))
                            if left is not None:v['pocket_norm2']+=float(left.float().square().sum())
                            if right is not None:v['distance_norm2']+=float(right.float().square().sum())
                            if left is not None and right is not None:v['dot']+=float((left.float()*right.float()).sum())
                        for v in families.values():
                            den=math.sqrt(v['pocket_norm2']*v['distance_norm2']);v['cosine']=v['dot']/den if den else None
                        gradient_records.append(dict(epoch=epoch,UID=uid,id=rows[index]['id'],families=families,losses={k:float(v.detach()) for k,v in terms.items()},optimizer_updates=0))
                        put(output/'gradients.json',gradient_records)
                        del result,legacy,inputs,targets,total,terms,g1,g2,named,x
            put(output/'completion.json',dict(status='COMPLETE',population=len(rows),main_forwards=calls,
                formal_updates=0,optimizer_updates=0,elapsed_seconds=time.monotonic()-start,architecture=architecture))
        except Exception as error:
            put(output/'failure.json',dict(error=repr(error),main_forwards=calls,formal_updates=0));raise
        finally:
            if data is not None:data._executor.shutdown(wait=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path)
    p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path)
    p.add_argument('--population',type=Path);p.add_argument('--gpu',type=int)
    p.add_argument('--epoch',type=int,choices=(0,1,5));p.add_argument('--gradients',action='store_true')
    a=p.parse_args()
    if a.prepare:prepare(a.root,a.run,a.population)
    else:probe(a)


if __name__=='__main__':main()
