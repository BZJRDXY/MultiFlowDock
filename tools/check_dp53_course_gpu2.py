"""Bounded GPU2 BF16 qualification, temporary state only, no formal updates."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ['CUDA_VISIBLE_DEVICES']='GPU-b1fa758f-cee6-8496-ef22-9e437f105e5b'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',type=Path,required=True)
    p.add_argument('--device',choices=('gpu2','gpu3','gpu4'),default='gpu2');a=p.parse_args()
    from train_retained_fit100_ddp import GPU_UUIDS
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUIDS[int(a.device[-1])]
    recipe=json.loads(a.recipe.read_text())
    out=Path(recipe['output']).parent/'qualification';out.mkdir(exist_ok=False)
    import torch
    torch.set_num_threads(1);torch.manual_seed(recipe['seed'])
    torch.use_deterministic_algorithms(True)
    from train_static_dp53 import resources
    from train_static_sc53 import write_json
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_dp53 import migrate_parent
    from multiflowdock.train.static_dp53 import loss_for,DP53LossWeights,make_optimizer
    from multiflowdock.train.static_dp53_data import BoundedDP53Data
    conditional=recipe.get('instance_conditioned',False)
    if conditional:
        from multiflowdock.models.static_dp53_conditional import migrate_parent
        from multiflowdock.train.static_dp53_conditional import loss_for
        from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    if recipe.get('pocket_first_v2',False):
        from multiflowdock.models.static_dp53_pocket_v2 import migrate_parent
        from multiflowdock.train.static_dp53_pocket_v2 import loss_for
    retained=recipe.get('retained_instance',False)
    if retained:
        from multiflowdock.models.static_retained_instance import migrate_parent
        from multiflowdock.train.static_retained_instance import loss_for
    if recipe.get('without_center',False):
        from multiflowdock.train.static_retained_no_center import loss_for
    if 'instance_reference_policies' in recipe:
        if not retained or not recipe.get('without_center') or recipe.get('equivalent_samples'):
            raise ValueError('GENERAL_REFERENCE_QUALIFICATION_CONTRACT')
        from multiflowdock.train.static_retained_multi_reference import loss_for
        from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    started=time.monotonic();reports=[]
    try:
        with resources(out,True):
            ck,st=checkpoint_static_state(Path(recipe['parent']))
            parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(st,strict=True)
            model,migration=migrate_parent(parent);del parent,st
            model.cuda()
            optimizer=make_optimizer(model,**recipe['optimizer'])
            rows=json.loads(Path(recipe['panel']).read_text())['training']
            qualification_ids=recipe.get('qualification_ids',('1d7i','6h9v','4u2y') if conditional else ('1d7i','4u2y'))
            rows=[r for r in rows if r['id'] in qualification_ids]
            if len(rows)!=len(qualification_ids):raise ValueError('QUALIFICATION_POPULATION')
            temporary_updates=0
            data=(InstanceReferenceData(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=2,
                  equivalent_samples={},instance_reference_policies={r['UID']:recipe['instance_reference_policies'][r['UID']]
                    for r in rows if r['UID'] in recipe['instance_reference_policies']})
                  if 'instance_reference_policies' in recipe else
                  ConditionalDP53Data(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=2,
                  equivalent_samples={r['UID']:recipe['equivalent_samples'][r['UID']] for r in rows
                                      if r['UID'] in recipe['equivalent_samples']}) if conditional else
                  BoundedDP53Data(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=2))
            try:
                for index,row in enumerate(rows):
                    for phase in ('global','joint'):
                        tick=time.monotonic();model.set_phase(phase);model.train()
                        for module in model.modules():
                            if isinstance(module,torch.nn.Dropout):module.p=0.
                            if hasattr(module,'ligand_geometry_dropout'):module.ligand_geometry_dropout=0.
                        optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
                        x,_=data.forward_inputs(index)
                        counts={'local_calls':0}
                        def count(*_):counts['local_calls']+=1
                        hook=model.local_pairformer.register_forward_hook(count)
                        with autocast_context(torch.device('cuda:0')):result=model(**x)
                        hook.remove()
                        legacy,inputs,targets=data.loss_inputs(index)
                        loss,terms,stats,_=loss_for(result,inputs,targets,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                        loss.backward()
                        condition_gradient=None
                        single_gradient=pair_gradient=None
                        if conditional and phase=='joint':
                            if retained:
                                gradient=model.instance_adapter[-1].weight.grad
                                single_gradient=float(gradient[:256].norm());pair_gradient=float(gradient[256:].norm())
                                if not(single_gradient>0 and pair_gradient>0):raise ValueError('RETAINED_SINGLE_OR_PAIR_NO_GRADIENT')
                                condition_gradient=float(gradient.norm())
                            else:condition_gradient=float(model.instance_projection.weight.grad.norm())
                            if not condition_gradient>0:raise ValueError('NO_LOCAL_INSTANCE_GRADIENT')
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        if counts['local_calls'] != (0 if phase=='global' else 1):raise ValueError('LOCAL_CALL_COUNT')
                        if row['id']==qualification_ids[0]:
                            optimizer.step();temporary_updates+=1  # Temporary state never inherited.
                        torch.cuda.synchronize()
                        reports.append(dict(id=row['id'],phase=phase,wall_seconds=time.monotonic()-tick,
                            peak_bytes=torch.cuda.max_memory_allocated(),loss=float(loss.detach()),
                            grad_norm=float(norm),metrics=stats,condition_gradient=condition_gradient,
                            single_gradient=single_gradient,pair_gradient=pair_gradient,**counts))
                        write_json(out/'progress.json',dict(reports=reports))
                        del result,loss,terms
                    if conditional and 'instance_reference_policies' in recipe:
                        model.eval()
                        with torch.no_grad(),autocast_context(torch.device('cuda:0')):
                            first=model(**x)
                            for map_id,seed in data.diagnostic_seeds(index,first.seed_index):
                                second=model(**x,instance_seed_index=seed)
                                _,_,two,_=loss_for(second,inputs,targets,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                                if not torch.equal(first.static.global_distance_logits,second.static.global_distance_logits):
                                    raise ValueError('GLOBAL_CONTAMINATED_BY_POST_GLOBAL_SEED')
                                reports.append(dict(id=row['id'],query_map_id=map_id,metrics=two))
                    elif conditional and row['id']=='6h9v':
                        model.eval()
                        with torch.no_grad(),autocast_context(torch.device('cuda:0')):
                            first=model(**x)
                            second=model(**x,instance_seed_index=int(x['instance_permutation'][first.seed_index]))
                        with torch.no_grad():
                            _,_,one,_=loss_for(first,inputs,targets,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                            _,_,two,_=loss_for(second,inputs,targets,DP53LossWeights(**recipe['loss']),legacy=legacy,cfg=data.cfg)
                        if one['reference_index'] is None or one['reference_index']==two['reference_index']:
                            raise ValueError('PAIRED_SEED_REFERENCE_NOT_SWITCHED')
                        if not torch.equal(first.static.global_distance_logits,second.static.global_distance_logits):
                            raise ValueError('GLOBAL_CONTAMINATED_BY_POST_GLOBAL_SEED')
                        reports.append(dict(id=row['id'],paired_seed_reference_gate=True,first=one,second=two))
                        del first,second
                if retained:
                    from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state
                    path=out/'temporary_state.pt'
                    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=capture_rng_state(torch.device('cuda:0'))),path)
                    saved=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
                    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
                    restore_rng_state(saved['rng'],torch.device('cuda:0'))
                    if any(not torch.equal(v.cpu(),saved['model'][k]) for k,v in model.state_dict().items()):
                        raise ValueError('RETAINED_QUALIFICATION_READBACK_MISMATCH')
                write_json(out/'completion.json',dict(status='DP53_GPU2_COURSE_QUALIFIED',
                    migration=migration,reports=reports,elapsed_seconds=time.monotonic()-started,
                    formal_updates=0,temporary_updates=temporary_updates,full_state_roundtrip=retained))
            finally:data._executor.shutdown(wait=True)
    except Exception as exc:
        write_json(out/'failure.json',dict(error=repr(exc),reports=reports,elapsed_seconds=time.monotonic()-started))
        raise


if __name__=='__main__':main()
