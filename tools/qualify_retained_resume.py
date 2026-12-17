"""Isolated max-Broad stress from saved state; no optimizer updates."""
import os,sys,json,time,argparse,types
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
    try:
        with resources(a.output,True):
            saved=torch.load(a.run/'training/training_state_latest.pt',map_location='cpu',mmap=True,weights_only=False)
            recipe=saved['contract']['recipe']
            ck,st=checkpoint_static_state(Path(recipe['parent']));parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(st,strict=True)
            model,_=migrate_parent(parent);del parent,st
            model.load_state_dict(saved['model'],strict=True);model.cuda();model.set_phase('joint');model.train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
            # The original optimizer is not a one-group Adam. Use the real builder.
            from multiflowdock.train.static_dp53 import make_optimizer
            del optimizer;optimizer=make_optimizer(model,**recipe['optimizer']);optimizer.load_state_dict(saved['optimizer'])
            for m in model.modules():
                if isinstance(m,torch.nn.Dropout):m.p=0.
                if hasattr(m,'ligand_geometry_dropout'):m.ligand_geometry_dropout=0.
            rows=saved['contract']['rows'];data=ConditionalDP53Data(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),
                workers=2,equivalent_samples=recipe['equivalent_samples'])
            i=next(i for i,r in enumerate(rows) if r['id']=='4u2y')
            original=model._select_broad_residues;calls=[]
            def select(self,route):
                if not calls:
                    ids=original(route);calls.append(ids);return ids
                # INPUT-only diagnostic support, not a production route change.
                mask=torch.ones_like(route,dtype=torch.bool);mask[calls[0]]=False
                remaining=mask.nonzero().flatten();k=len(calls[0])
                if len(remaining)<k:raise ValueError('STRESS_SAMPLE_TOO_SMALL')
                return remaining[:k]
            model._select_broad_residues=types.MethodType(select,model)
            try:
                x,_=data.forward_inputs(i);torch.cuda.reset_peak_memory_stats()
                with autocast_context(torch.device('cuda:0')):result=model(**x)
                legacy,inputs,targets=data.loss_inputs(i)
                loss,_,stats,_=loss_for(result,inputs,targets,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if stats['workspace_residues']!=384:raise ValueError('MAX_BROAD_NOT_EXERCISED')
                receipt=dict(status='MAX_BROAD_384_F_B_PASS',saved_updates=saved['updates'],optimizer_updates=0,
                    diagnostic_route_only=True,UID=rows[i]['UID'],metrics=stats,grad_norm=float(norm),
                    peak_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started)
                (a.output/'completion.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
            finally:data._executor.shutdown(wait=True)
    except Exception as exc:
        (a.output/'failure.json').write_text(json.dumps(dict(error=repr(exc),elapsed_seconds=time.monotonic()-started)));raise


if __name__=='__main__':main()
