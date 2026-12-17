"""Frozen matched-update endpoint evaluation, never modifies checkpoint."""
import os,sys,json,argparse,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ['CUDA_VISIBLE_DEVICES']='GPU-b1fa758f-cee6-8496-ef22-9e437f105e5b'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    from train_static_dp53 import resources
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    from multiflowdock.train.static_retained_instance import loss_for
    from multiflowdock.train.static_dp53 import DP53LossWeights
    from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    with resources(a.output,True):
        saved=torch.load(a.run/'training/training_state_latest.pt',map_location='cpu',mmap=True,weights_only=False)
        recipe=saved['contract']['recipe'];n=saved['updates'];rows=saved['contract']['rows']
        ck,state=checkpoint_static_state(Path(recipe['parent']));parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(state,strict=True)
        model,_=migrate_parent(parent);del parent,state
        model.load_state_dict(saved['model'],strict=True);model.cuda();model.set_phase('joint');model.eval()
        data=ConditionalDP53Data(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=2,equivalent_samples=recipe['equivalent_samples'])
        seeds=json.loads((a.run/'training/diagnostic_fixed_seeds.json').read_text())
        def record(path,value):
            with path.open('a') as f:f.write(json.dumps(value)+'\n')
        try:
            for i,row in enumerate(rows):
                kwargs,_=data.forward_inputs(i);g=torch.Generator(device='cuda:0').manual_seed(recipe['seed']+n*len(rows)+i)
                with torch.no_grad(),autocast_context(torch.device('cuda:0')):
                    result=model(**kwargs,seed_generator=g)
                    fixed=model(**kwargs,instance_seed_index=seeds[row['UID']])
                    partner=(model(**kwargs,instance_seed_index=int(kwargs['instance_permutation'][result.seed_index]))
                             if kwargs.get('instance_permutation') is not None else None)
                legacy,x,y=data.loss_inputs(i)
                with torch.no_grad():
                    _,_,stats,_=loss_for(result,x,y,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                    _,_,fs,_=loss_for(fixed,x,y,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                    stats['fixed_seed_diagnostic']=fs
                    if partner is not None:
                        _,_,ps,_=loss_for(partner,x,y,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                        ps['raw_masks_differ']=not torch.equal(partner.pocket_res_mask,result.pocket_res_mask)
                        stats['paired_seed_diagnostic']=ps
                    stats['model_forward_calls']=3 if partner is not None else 2
                    record(a.output/f'evaluation_update{n:06d}.jsonl',dict(epoch=f'update{n:06d}',UID=row['UID'],metrics=stats))
            (a.output/'completion.json').write_text(json.dumps(dict(updates=n,population=len(rows),optimizer_updates=0,
                model_forward_calls=sum(3 if row['UID'] in recipe['equivalent_samples'] else 2 for row in rows),
                elapsed_seconds=time.monotonic()-started),indent=2))
        finally:data._executor.shutdown(wait=True)


if __name__=='__main__':main()
