"""Frozen retained-Trunk audit: existing curves, INPUT symmetry, layer flow.

No training, label mutation, target-selected production inference, or repair.
Oracle seed interventions are explicitly separated diagnostic calls only.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)


def counts(mask,target,known):
    tp=int((mask&target&known).sum());fp=int((mask&~target&known).sum());fn=int((~mask&target&known).sum())
    return dict(predicted=int(mask.sum()),TP=tp,FP=fp,FN=fn,unknown=int((mask&~known).sum()),
                IoU=tp/max(1,tp+fp+fn),recall=tp/max(1,tp+fn))


def input_permutations(x):
    """Audit only: exhaust whole-chain permutations up to four chains.

Require numbering, residue features, atom inventory/chemistry, a single proper
rigid transform of the full receptor, and supplied residue/covalent graphs.
No TARGET is available to this function. Does not certify biological occupancy.
"""
    import torch
    chains=list(map(str,x['prot_res_chain']));names=list(dict.fromkeys(chains))
    if not 2<=len(names)<=4:return dict(status='CHAIN_COUNT_NOT_AUDITED',chains=len(names),automorphisms=[])
    maps=[]
    for name in names:
        pairs=[((int(x['prot_res_resseq'][i]),str(x['prot_res_icode'][i])),i) for i,c in enumerate(chains) if c==name]
        if len(dict(pairs))!=len(pairs):return dict(status='DUPLICATE_IDENTITIES',automorphisms=[])
        maps.append(dict(pairs))
    if any(set(m)!=set(maps[0]) for m in maps):return dict(status='CHAIN_NUMBERING_NOT_EQUAL',automorphisms=[])
    pos=x['prot_res_pos'].double();ri=x['prot_atom_res_index'].long()
    atom_lookup={(int(r),str(n)):i for i,(r,n) in enumerate(zip(ri,x['prot_atom_name']))}
    attrs=['prot_res_feat','esm_res_emb','prot_res_is_modified','prot_res_has_ca','prot_res_bb_complete',
           'prot_res_frame_input_valid','prot_res_frame_action_valid']
    def same_graph(edge,perm,features=None):
        n=len(perm);keys=edge[0].long()*n+edge[1].long();mapped=perm[edge[0].long()]*n+perm[edge[1].long()]
        sa, sb=keys.argsort(stable=True),mapped.argsort(stable=True)
        return torch.equal(keys[sa],mapped[sb]) and (features is None or torch.equal(features[sa],features[sb]))
    good=[];failed=Counter()
    for destination in itertools.permutations(range(len(names))):
        if destination==tuple(range(len(names))):continue
        perm=torch.arange(len(pos))
        for source,target in enumerate(destination):
            for key,i in maps[source].items():perm[i]=maps[target][key]
        if any(x['prot_res_resname'][i]!=x['prot_res_resname'][j] for i,j in enumerate(perm.tolist())):
            failed['chemistry']+=1;continue
        feature_error=[k for k in attrs if not torch.equal(x[k],x[k][perm])]
        if feature_error:failed['features:'+feature_error[0]]+=1;continue
        a,b=pos-pos.mean(0),pos[perm]-pos.mean(0)
        u,_,vh=torch.linalg.svd(a.T@b);fix=torch.eye(3,dtype=torch.double);fix[-1,-1]=torch.det(u@vh)
        rot=u@fix@vh;translation=pos.mean(0)-pos.mean(0)@rot
        err=(pos@rot+translation-pos[perm]).norm(dim=-1)
        if err.max()>.001:failed['not_single_rigid_symmetry']+=1;continue
        try:ap=torch.tensor([atom_lookup[(int(perm[r]),str(n))] for r,n in zip(ri,x['prot_atom_name'])])
        except KeyError:failed['atom_inventory']+=1;continue
        atomerr=(x['prot_atom_pos_apo'].double()@rot+translation-x['prot_atom_pos_apo'][ap].double()).norm(dim=-1)
        if atomerr.max()>.001:failed['atom_geometry']+=1;continue
        if not torch.equal(x['prot_atom_feat'],x['prot_atom_feat'][ap]):failed['atom_features']+=1;continue
        edgeok=same_graph(x['prot_res_edge_index'],perm,x['prot_res_edge_attr'])
        bondfeatures=torch.stack((x['prot_atom_bond_order'].float(),x['prot_atom_bond_is_aromatic'].float()),-1)
        bondok=same_graph(x['prot_atom_bond_index'],ap,bondfeatures)
        pepok=same_graph(x['prot_peptide_res_pair_index'],perm)
        good.append(dict(chain_map={names[i]:names[j] for i,j in enumerate(destination)},
            residue_max_A=float(err.max()),atom_max_A=float(atomerr.max()),
            residue_graph_exact=edgeok,covalent_graph_exact=bondok,peptide_graph_exact=pepok,
            permutation=perm.tolist()))
    return dict(status='AUDITED',chains=len(names),automorphisms=good,rejected=dict(failed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=('cpu','gpu0'),required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    recipe=json.loads((args.run/'recipe.json').read_text())
    rows=json.loads(Path(recipe['panel']).read_text())['training']
    put(out/'scope.json',dict(mode=args.mode,parent_run=str(args.run),NN_budget=(0 if args.mode=='cpu' else 15),
        updates=0,forward_inputs='INPUT_ONLY',oracle_seed='diagnostic_not_blind_not_production'))
    if args.mode=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    else:os.environ['CUDA_VISIBLE_DEVICES']='GPU-8d872a9f-d9cc-b6be-b5f7-042b7c509612'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_dp53 import build_pocket_targets,DP53LossWeights
    from multiflowdock.train.static_retained_no_center import loss_for
    from multiflowdock.models.pocket_instance_readout import detect_strict_c2
    if args.mode=='cpu':
        results=[]
        # All two-chain panel samples plus the failed four-chain case: no
        # full-dataset scan, no new model inference.
        for row in rows:
            if row['actual_chain_n']!=2 and row['id']!='3vdc':continue
            x=StrictPTV2Loader(row['root'],profile='input_only').load_index(row['input_index']).inputs
            result=dict(id=row['id'],UID=row['UID'],n_res=row['n_res'],chain_n=row['actual_chain_n'],
                reviewed_policy=row['UID'] in recipe['equivalent_samples'])
            check=detect_strict_c2(x)
            result['existing_C2_check']=dict(status=check.status,diagnostics=check.diagnostics)
            # Full graph-aware audit for the two failures and any strict C2
            # unhandled by current training policy.
            if row['id'] in ('7bka','3vdc') or (check.status=='STRICT_INPUT_C2' and not result['reviewed_policy']):
                auto=input_permutations(x)
                profile=json.loads((Path(row['root'])/'root_manifest.json').read_text())['profile']
                sample=StrictPTV2Loader(row['root'],profile=profile).load_index(row['input_index'])
                packed=collate_strict_pt_v2([sample]);target=build_pocket_targets(packed.inputs,packed.targets)
                auto['target_n']=int(target.pocket.sum());auto['target_center']=target.center.tolist()
                for item in auto['automorphisms']:
                    p=torch.tensor(item['permutation']);other=target.pocket[p]
                    item['target_overlap']=int((other&target.pocket).sum())
                    item['mapped_target_n']=int(other.sum())
                    item['site_separation_A']=float((x['prot_res_pos'][other].mean(0)-target.center).norm())
                result['input_automorphisms']=auto
            results.append(result)
            put(out/'cpu_population.json',results)
        print(json.dumps([{k:v for k,v in r.items() if k!='input_automorphisms'} for r in results]))
        return
    import fcntl
    from train_retained_fit100_ddp import load_model,make_data
    from static_trunk_v5_audit_utils import autocast_context
    import subprocess
    with ExitStack() as stack:
        for path,mode in ((Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),
            (Path('/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks/gpu0.lock'),fcntl.LOCK_EX),
            (out/'writer.lock',fcntl.LOCK_EX)):
            stream=stack.enter_context(path.open('a'));fcntl.flock(stream,mode|fcntl.LOCK_NB)
        status=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        uuid,mem,util=[s.strip() for s in status.split(',')]
        if uuid!=os.environ['CUDA_VISIBLE_DEVICES'] or float(mem)>128 or float(util)!=0:raise RuntimeError('GPU0_NOT_IDLE')
        device=torch.device('cuda:0');model,cfg,migration=load_model(recipe,device)
        component=Path(recipe['components'])/'epoch0100.pt'
        saved=torch.load(component,map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(saved['model'],strict=True);del saved
        model.set_phase('joint');model.eval()
        _,data=make_data(recipe,device,cfg)
        results=[];calls=0;started=time.monotonic()
        try:
            for index,row in enumerate(rows):
                if row['id'] not in ('7bka','3vdc','3m3r','3n2c','6h9v'):continue
                kwargs,_=data.forward_inputs(index)
                captured={}
                def record_global(module,values,result):
                    captured['global_features']=values[0][:,:256].detach().float().cpu()
                    captured['protein_features']=values[0][:,256:512].detach().float().cpu()
                def record_p(module,values,result):captured['fused_features']=values[0].detach().float().cpu()
                hook=model.global_pocket.register_forward_hook(record_global)
                hook2=model.pocket_membership.register_forward_hook(record_p)
                with torch.no_grad(),autocast_context(device):
                    prediction=model(**kwargs,seed_generator=torch.Generator(device=device).manual_seed(recipe['seed']+100*len(rows)+index))
                calls+=1;hook.remove();hook2.remove()
                raw=data._future(index).result()[0].inputs
                legacy,x,y=data.loss_inputs(index);target=build_pocket_targets(x,y)
                _,terms,stats,aux=loss_for(prediction,x,y,DP53LossWeights(1,1,1,1),legacy=legacy,cfg=cfg)
                pos=x['prot_res_pos'].float();chains=list(map(str,raw['prot_res_chain']));names=list(dict.fromkeys(chains))
                truth=target.pocket;known=target.known
                value=dict(id=row['id'],UID=row['UID'],metrics=stats,aux=aux,
                    global_P=counts(prediction.initial_pocket_logits>=0,truth,known),
                    original_Broad=counts(prediction.original_broad_res_mask,truth,known),
                    Broad=counts(prediction.workspace_res_mask,truth,known),
                    global_pair_n=len(prediction.static.global_edge_res_index),
                    pf_pair_n=len(prediction.static.pairformer_edge_res_index),sparse_pair_n=len(prediction.static.edge_res_index),
                    selected_reference='same_frozen_training_target',target_indices=truth.nonzero().flatten().tolist(),
                    predicted_indices=prediction.pocket_res_mask.nonzero().flatten().tolist(),
                    global_logits=prediction.initial_pocket_logits.tolist(),final_logits=prediction.pocket_logits.tolist(),
                    chains={},features={})
                for name in names:
                    keep=torch.tensor([c==name for c in chains],device=device)
                    value['chains'][name]=dict(n=int(keep.sum()),target=int((truth&keep).sum()),
                        predicted=int((prediction.pocket_res_mask&keep).sum()),
                        global_positive=int(((prediction.initial_pocket_logits>=0)&keep).sum()),
                        Broad=int((prediction.workspace_res_mask&keep).sum()))
                ids_by_chain=[[i for i,c in enumerate(chains) if c==name] for name in names]
                if len({len(v) for v in ids_by_chain})==1:
                    first=ids_by_chain[0]
                    for k,tensor in captured.items():
                        value['features'][k]=dict(norm=float(tensor.norm()),chain_correspondence=[
                            dict(chain=names[j],max_abs=float((tensor[first]-tensor[v]).abs().max()),
                            relative_L2=float((tensor[first]-tensor[v]).norm()/tensor[first].norm().clamp_min(1e-9)))
                            for j,v in enumerate(ids_by_chain[1:],1)])
                # TARGET selected seed is an explicit oracle intervention for
                # diagnosis only, never an output offered to downstream use.
                nearest=torch.where(truth, (pos-target.center).norm(dim=-1),torch.inf).argmin().item()
                interventions=[]
                seeds=[('oracle_target_seed',nearest)]
                if row['id']=='7bka':seeds.append(('same_first_chain_index_other_chain',prediction.seed_index+170 if prediction.seed_index<170 else prediction.seed_index-170))
                if row['id']=='3vdc':
                    # Highest route-scored seed within target support, not a
                    # broad search or a training target rewrite.
                    seeds.append(('oracle_best_global_target_seed',int(prediction.initial_pocket_logits.masked_fill(~truth,-torch.inf).argmax())))
                for label,seed in seeds:
                    with torch.no_grad(),autocast_context(device):modified=model(**kwargs,instance_seed_index=seed)
                    calls+=1
                    _,_,s,_=loss_for(modified,x,y,DP53LossWeights(1,1,1,1),legacy=legacy,cfg=cfg)
                    interventions.append(dict(label=label,seed=seed,metrics=s,
                        raw_masks_changed=not torch.equal(modified.pocket_res_mask,prediction.pocket_res_mask),
                        predicted_indices=modified.pocket_res_mask.nonzero().flatten().tolist()))
                value['interventions']=interventions
                results.append(value);put(out/'gpu_flow.json',results)
                if calls>15:raise RuntimeError('DIAGNOSTIC_CALL_BUDGET_EXCEEDED')
                print('DONE',row['id'],json.dumps(dict(metrics=stats,Broad=value['Broad'],global_P=value['global_P'],interventions=interventions)),flush=True)
            put(out/'completion.json',dict(status='COMPLETE',forward_calls=calls,updates=0,AD_calls=0,
                elapsed_seconds=time.monotonic()-started,checkpoint=str(component),migration=migration))
        finally:data._executor.shutdown(wait=True)


if __name__=='__main__':main()
