"""Engineering qualification; optional isolated Adam/recovery check, no retries."""
import os,sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ['CUDA_VISIBLE_DEVICES']='GPU-b1fa758f-cee6-8496-ef22-9e437f105e5b'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--recipe',type=Path);a=p.parse_args()
    recipe=json.loads(a.recipe.read_text()) if a.recipe else None
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(1);torch.manual_seed(20261113);torch.use_deterministic_algorithms(True)
    from train_static_dp53 import resources
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_full_residue import FullResidueTrunk,migration_report
    from multiflowdock.train.static_dp53_data import BoundedDP53Data
    from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    from multiflowdock.train.static_full_residue import loss_for
    from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state
    started=time.monotonic();reports=[]
    def put(name,data):(a.output/name).write_text(json.dumps(data,indent=2))
    try:
        with resources(a.output,True):
            ck,st=checkpoint_static_state(Path('/data/exp/users/wuzheyu/outputs/ckpt/trunk/real_dynamic_quality_20261013_150552/trunk_final_stop.pt'))
            parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(st,strict=True)
            model=FullResidueTrunk.from_parent(parent);migration=migration_report(parent,model)
            put('migration.json',migration)
            if not 47_000_000<=migration['parameters']<=54_000_000:raise ValueError('FR50_PARAMETER_BUDGET')
            del parent,st;model.cuda();device=torch.device('cuda:0')
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01) if recipe else None
            temporary_updates=0
            rows=json.loads(Path('/data/exp/users/wuzheyu/datasets/cache/trunk_sc53_fit10_convergence_20261112/panel10.json').read_text())['training']
            rows=[r for r in rows if r['id'] in ('1d7i','6h9v','4u2y')]
            data=(ConditionalDP53Data(rows,device,checkpoint_cfg_ns(ck),workers=2,
                equivalent_samples=recipe['equivalent_samples']) if recipe else
                BoundedDP53Data(rows,device,checkpoint_cfg_ns(ck),workers=2))
            try:
                for i,row in enumerate(rows):
                    for phase in ('global','joint'):
                        model.set_phase(phase);model.train();model.zero_grad(set_to_none=True)
                        model.encoder.ligand_geometry_dropout=0.
                        for m in model.modules():
                            if isinstance(m,torch.nn.Dropout):m.p=0.
                        tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        x,_=data.forward_inputs(i)
                        with autocast_context(device):out=model(**x)
                        legacy,inputs,targets=data.loss_inputs(i)
                        total,terms,stats=loss_for(model,out,inputs,targets,legacy)
                        total.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        if optimizer is not None and row['id']=='1d7i':
                            optimizer.step();temporary_updates+=1
                        reports.append(dict(id=row['id'],phase=phase,loss=float(total.detach()),grad_norm=float(norm),
                            peak_bytes=torch.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-tick,stats=stats))
                        put('progress.json',dict(reports=reports));del out,total,terms
                if optimizer is not None:
                    path=a.output/'temporary_state.pt'
                    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        rng=capture_rng_state(device)),path)
                    saved=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
                    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
                    restore_rng_state(saved['rng'],device)
                    if any(not torch.equal(v.cpu(),saved['model'][k]) for k,v in model.state_dict().items()):
                        raise ValueError('FR50_QUALIFICATION_STATE_READBACK_MISMATCH')
                put('completion.json',dict(status='FR50_ENGINEERING_ONLY_PASS',migration=migration,reports=reports,
                    elapsed_seconds=time.monotonic()-started,optimizer_updates=temporary_updates,
                    formal_updates=0,full_state_roundtrip=optimizer is not None,not_a_convergence_test=True))
            finally:data._executor.shutdown(wait=True)
    except Exception as exc:
        put('failure.json',dict(error=repr(exc),reports=reports,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main()
