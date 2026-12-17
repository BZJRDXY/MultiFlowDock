"""GPU3 only: true packed batch throughput/memory, no formal training.

Every candidate is a new process/model/Adam. CPU-prefetched actual PTs and
all graphs of a group are present before the one mean-loss backward.
"""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ['CUDA_VISIBLE_DEVICES']='GPU-d4cec2ba-5995-0bef-cbb2-228c9ebb3521'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--population',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--ids',nargs='+',required=True)
    ap.add_argument('--batch',type=int,required=True);ap.add_argument('--phase',choices=('global','joint'),default='joint')
    ap.add_argument('--offload',action='store_true');ap.add_argument('--recompute',action='store_true')
    ap.add_argument('--precision',choices=('bf16','fp32'),default='bf16')
    ap.add_argument('--parity',action='store_true');ap.add_argument('--iterations',type=int,default=2)
    ap.add_argument('--memory-parity',action='store_true')
    ap.add_argument('--regularized',action='store_true')
    ap.add_argument('--oom-retry',action='store_true')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import torch
    from contextlib import nullcontext
    from train_static_dp53 import resources,configure_precision,sample_with_oom_retry
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    from multiflowdock.models.static_retained_batch import forward_batch
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_retained_multi_reference import loss_for
    from multiflowdock.train.static_dp53 import DP53LossWeights,make_optimizer
    from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state
    torch.set_num_threads(4);torch.manual_seed(20261117)
    torch.use_deterministic_algorithms(True)
    precision_policy=configure_precision(a.precision)
    def write(name,obj):(a.output/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
    started=time.monotonic();report={'ids':a.ids,'batch':a.batch,'phase':a.phase,'offload':a.offload,
        'recompute':a.recompute,'precision':a.precision,'formal_updates':0,'temporary_updates':0,
        'precision_policy':precision_policy,'oom_retry':a.oom_retry,'oom_events':[],'skipped_groups':0}
    data=None
    try:
        with resources(a.output,True):
            ck,st=checkpoint_static_state(Path('/data/exp/users/wuzheyu/outputs/ckpt/trunk/real_dynamic_quality_20261013_150552/trunk_final_stop.pt'))
            parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(st,strict=True)
            model,migration=migrate_parent(parent);del parent,st
            model.cuda();model.set_phase(a.phase);model.train()
            # Compare capacity without stochastic masks. Formal long-run policy
            # is separate; this benchmark does not claim learning superiority.
            for m in model.modules():
                if not a.regularized and isinstance(m,torch.nn.Dropout):m.p=0.
                if not a.regularized and hasattr(m,'ligand_geometry_dropout'):m.ligand_geometry_dropout=0.
                if hasattr(m,'recompute_messages'):m.recompute_messages=a.recompute
            rows=json.loads((a.population/'population.json').read_text())['training']
            wanted=[]
            for name in a.ids:
                matches=[r for r in rows if r['id']==name]
                if len(matches)!=1:raise ValueError('BENCHMARK_ID_NOT_UNIQUE:'+name)
                wanted.append(matches[0])
            if a.batch>len(wanted) or len(wanted)%a.batch:raise ValueError('BENCHMARK_GROUP_SIZE')
            policies=json.loads((a.population/'policies.json').read_text())
            data=InstanceReferenceData(wanted,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=8,
                cache_entries=max(4,len(wanted)),equivalent_samples={},
                instance_reference_policies={r['UID']:policies[r['UID']] for r in wanted if r['UID'] in policies})
            data.prefetch_inputs(range(len(wanted)))
            # Targets are still supplied only after the forward, even though
            # caching removes repeat disk latency from the compute-only timing.
            xs=[data.forward_inputs(i)[0] for i in range(len(wanted))]
            optimizer=make_optimizer(model,membership_lr=1e-4,center_lr=1e-4,shared_lr=1e-4,weight_decay=.01)
            weights=DP53LossWeights(1,1,1,1)
            context=lambda:torch.autograd.graph.save_on_cpu(pin_memory=True) if a.offload else nullcontext()
            amp=lambda:autocast_context(torch.device('cuda:0')) if a.precision=='bf16' else nullcontext()
            report['migration']=migration;report['regularized']=a.regularized
            report['sample_sizes']=[dict(id=r['id'],residues=len(x['res_batch']),ligand_atoms=len(x['atom_batch'])) for r,x in zip(wanted,xs)]
            if a.parity or a.memory_parity:
                # Same parameters, deterministic diagnostic seeds, per-UID mean.
                # Memory-path parity must use the actual checkpointed train
                # graph. eval()+grad disables its activation checkpoints.
                model.train() if a.memory_parity else model.eval()
                optimizer.zero_grad(set_to_none=True)
                if a.memory_parity:
                    for m in model.modules():
                        if hasattr(m,'recompute_messages'):m.recompute_messages=False
                outputs=[];reference_loss=0.
                for i,x in enumerate(xs):
                    with (nullcontext() if a.memory_parity else context()):
                        with amp():o=model(**x,instance_seed_index=0)
                        legacy,inputs,targets=data.loss_inputs(i)
                        loss,_,_,_=loss_for(o,inputs,targets,weights,legacy=legacy,cfg=data.cfg)
                        outputs.append((o.initial_pocket_logits.detach().clone(),o.pocket_logits.detach().clone(),o.workspace_res_mask.detach().clone(),o.static.global_distance_logits.detach().clone()))
                        reference_loss+=float(loss.detach())/len(xs)
                        (loss/len(xs)).backward()
                    del o,loss,legacy,inputs,targets
                gradients={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
                optimizer.zero_grad(set_to_none=True)
                if a.memory_parity:
                    for m in model.modules():
                        if hasattr(m,'recompute_messages'):m.recompute_messages=a.recompute
                with context():
                    with amp():batch=forward_batch(model,xs,seed_indices=[0]*len(xs))
                    losses=[];max_logit=0.;routes_equal=True;individual=[]
                    for i,o in enumerate(batch):
                        legacy,inputs,targets=data.loss_inputs(i)
                        loss,_,_,_=loss_for(o,inputs,targets,weights,legacy=legacy,cfg=data.cfg);losses.append(loss)
                        max_logit=max(max_logit,float((o.initial_pocket_logits-outputs[i][0]).abs().max()),float((o.pocket_logits-outputs[i][1]).abs().max()))
                        routes_equal &= torch.equal(o.workspace_res_mask,outputs[i][2])
                        individual.append(dict(id=wanted[i]['id'],initial_logit_delta=float((o.initial_pocket_logits-outputs[i][0]).abs().max()),
                            final_logit_delta=float((o.pocket_logits-outputs[i][1]).abs().max()),
                            broad_difference=int((o.workspace_res_mask!=outputs[i][2]).sum()),
                            global_distance_delta=float((o.static.global_distance_logits-outputs[i][3]).abs().max())))
                    total=torch.stack(losses).mean();actual_loss=float(total.detach());total.backward()
                dot=error=ref=actual=0.
                for n,p in model.named_parameters():
                    if n in gradients:
                        if p.grad is None:raise ValueError('PARITY_GRADIENT_MISSING:'+n)
                        g=p.grad.detach().cpu().double();h=gradients[n].double()
                        dot+=float((g*h).sum());error+=float((g-h).square().sum());ref+=float(h.square().sum());actual+=float(g.square().sum())
                    elif p.grad is not None:raise ValueError('PARITY_NEW_GRADIENT:'+n)
                parity=dict(max_logit_abs=max_logit,broad_equal=routes_equal,
                    by_UID=individual,
                    loss_relative=abs(actual_loss-reference_loss)/max(abs(reference_loss),1e-9),
                    gradient_relative_L2=(error/max(ref,1e-30))**.5,cosine=dot/max((ref*actual)**.5,1e-30))
                report['parity']=parity
                write('parity.json',parity)
                # Predeclared BF16 gate, not changed after seeing results.
                if not(routes_equal and max_logit<=.02 and parity['loss_relative']<=.005
                    and parity['gradient_relative_L2']<=.02 and parity['cosine']>=.999):raise ValueError('TRUE_BATCH_PARITY_FAILED')
                del batch,losses,total,loss,outputs,gradients
                optimizer.zero_grad(set_to_none=True);model.train()
            timings=[];peaks=[]
            for iteration in range(a.iterations+1):
                for start in range(0,len(xs),a.batch):
                    optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                    rng=capture_rng_state(torch.device('cuda:0'))
                    def attempt(use_offload):
                        for m in model.modules():
                            if hasattr(m,'recompute_messages'):m.recompute_messages=use_offload if a.oom_retry else a.recompute
                        memory=(torch.autograd.graph.save_on_cpu(pin_memory=not a.oom_retry) if use_offload else nullcontext())
                        with memory:
                            with amp():outputs=forward_batch(model,xs[start:start+a.batch])
                            losses=[]
                            for j,o in enumerate(outputs):
                                legacy,inputs,targets=data.loss_inputs(start+j)
                                loss,_,_,_=loss_for(o,inputs,targets,weights,legacy=legacy,cfg=data.cfg);losses.append(loss)
                            total=torch.stack(losses).mean();total.backward()
                        return float(total.detach())
                    if a.oom_retry:
                        def cleanup():
                            import gc
                            optimizer.zero_grad(set_to_none=True)
                            gc.collect();torch.cuda.empty_cache()
                            restore_rng_state(rng,torch.device('cuda:0'))
                            torch.cuda.reset_peak_memory_stats()
                        value,used_offload,errors=sample_with_oom_retry(attempt,cleanup)
                        if errors:
                            report['oom_events'].append(dict(iteration=iteration,start=start,
                                status='SKIPPED' if value is None else 'RETRY_SUCCEEDED',errors=errors))
                        if value is None:
                            report['skipped_groups']+=1;write('progress.json',report);continue
                    else:value=attempt(a.offload)
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();report['temporary_updates']+=1;torch.cuda.synchronize()
                    sec=time.perf_counter()-tick;peak=torch.cuda.max_memory_allocated()
                    if iteration:
                        timings.append(sec);peaks.append(peak)
                    write('progress.json',dict(report,iteration=iteration,start=start,last_seconds=sec,last_peak=peak))
            report.update(status='BENCHMARK_PASS' if timings else 'BENCHMARK_SKIPPED',timed_groups=len(timings),seconds=sum(timings),
                samples_per_second=a.batch*len(timings)/sum(timings) if timings else None,
                mean_group_seconds=sum(timings)/len(timings) if timings else None,
                peak_allocated_bytes=max(peaks) if peaks else None,peak_GiB=max(peaks)/2**30 if peaks else None,
                elapsed_seconds=time.monotonic()-started)
            write('completion.json',report);print(json.dumps(report),flush=True)
    except Exception as exc:
        report.update(status='BENCHMARK_FAILED',error=repr(exc),elapsed_seconds=time.monotonic()-started)
        if torch.cuda.is_initialized():report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        write('failure.json',report);print(json.dumps(report),flush=True);raise
    finally:
        if data is not None:data._executor.shutdown(wait=True)


if __name__=='__main__':main()
