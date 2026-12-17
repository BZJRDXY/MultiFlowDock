"""GPU5 protein-aware scorer adaptation, fresh AdamW and full natural epochs."""
import argparse, fcntl, json, os, random, signal, subprocess, sys, time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.complex_quality import (
    complex_scorer_kwargs, complex_quality_labels, online_complex_candidates,
    ranking_preferences, LABEL_PROTOCOL, CANDIDATE_PROTOCOL,
)
from multiflowdock.models.terminal_complex_quality import (
    TerminalComplexQualityScorer, ComplexQualityConfig, complex_quality_loss, ranking_loss, backbone_pair_loss, SCHEMA,
)
from multiflowdock.models.terminal_pose_quality import PoseQualityConfig
from train_terminal_pose_quality import sha, save_pt, write_json
from multiflowdock.models.terminal_pose_quality import SCHEMA as POSE_SCHEMA
from evaluate_static_trunk_dynamic_init import load_model, frozen_item
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs


def initialize_model(initial, conditioning, *, rank_protocol=None):
    """Weights-only initialization; optimizer/cursor belong to the new run."""
    if initial['schema'] == SCHEMA:
        cfg = ComplexQualityConfig(**initial['config']['cfg'])
        if cfg.conditioning != conditioning:
            raise ValueError('COMPLEX_INITIAL_CONDITIONING_CHANGED')
        pose_cfg = PoseQualityConfig(**initial['config']['pose_cfg'])
        model = TerminalComplexQualityScorer(cfg, pose_cfg)
        model.load_state_dict(initial['model'], strict=True)
        migration = dict(initialization='strict_complex_weights_fresh_AdamW_new_cursor',
                         loaded_complex_parameters=sum(p.numel() for p in model.parameters()))
    elif initial['schema'] == POSE_SCHEMA:
        cfg = ComplexQualityConfig(conditioning=conditioning)
        pose_cfg = PoseQualityConfig(**initial['config']['cfg'])
        model = TerminalComplexQualityScorer(cfg, pose_cfg)
        migration = dict(model.migrate_pose(initial),
                         initialization='strict_v1_weights_new_branches_fresh_AdamW_new_cursor')
    else:
        raise ValueError('UNKNOWN_COMPLEX_INITIAL_CHECKPOINT_SCHEMA')
    if rank_protocol is not None and model.cfg.rank_protocol != rank_protocol:
        if rank_protocol != 'normalized_softsign_margin_v2':
            raise ValueError('UNSUPPORTED_COMPLEX_RANK_MIGRATION')
        previous=model.cfg.rank_protocol
        model.cfg.rank_protocol=rank_protocol
        torch.nn.init.zeros_(model.rank_head.net[-1].weight)
        torch.nn.init.zeros_(model.rank_head.net[-1].bias)
        last=len(model.rank_head.net)-1
        migration['rank_migration']=dict(source=previous,target=rank_protocol,
            reset_keys=[f'rank_head.net.{last}.weight',f'rank_head.net.{last}.bias'],
            semantics='all_other_weights_retained_fresh_optimizer_new_run')
    return model, migration


def validate_trunk_migration(previous, current, *, allow_change=False, resume=False):
    if allow_change and resume:
        raise ValueError('TRUNK_MIGRATION_REQUIRES_WEIGHTS_ONLY_NEW_RUN')
    changed = previous != current
    if changed and not allow_change:
        raise ValueError('MIGRATION_FROZEN_STATIC_CHANGED')
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'trunk-checkpoint', 'init-checkpoint', 'output-dir', 'checkpoint-dir', 'prior-cache'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--warmup-epochs', type=int, default=1)
    ap.add_argument('--smoke-steps', type=int, default=0)
    ap.add_argument('--smoke-row-indices',default='',help='Explicit manifest rows for bounded diagnostics only')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--allow-trunk-change', action='store_true',
        help='Explicit weights-only prior migration; new run/cache and fresh optimizer required')
    ap.add_argument('--save-every', type=int, default=100)
    ap.add_argument('--conditioning',choices=('none','static','static_interaction'),default='none')
    ap.add_argument('--bb-pair-weight',type=float,default=0.)
    ap.add_argument('--freeze-pose',action='store_true',help='Protect mature ligand scorer throughout protein adaptation')
    ap.add_argument('--precision',choices=('bf16','fp32'),default='bf16')
    ap.add_argument('--rank-protocol',choices=('legacy_tanh_v1','normalized_softsign_margin_v2'),default=None)
    ap.add_argument('--real-bank',type=Path,
        default=Path('/data/exp/users/wuzheyu/outputs/pt20_f_online_20260925_195829'))
    a = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '5': raise ValueError('ONLY_PHYSICAL_GPU5_AUTHORIZED')
    if a.epochs <= 0 or not 0 <= a.warmup_epochs < a.epochs or a.save_every <= 0 or not 0<=a.bb_pair_weight<=.25:
        raise ValueError('INVALID_TRAINING_BUDGET')
    torch.set_num_threads(4)
    random.seed(20261008); torch.manual_seed(20261008); torch.cuda.manual_seed_all(20261008)
    device = torch.device('cuda:0')
    data = json.loads(a.manifest.read_text()); rows = data['rows']
    smoke_rows=[int(value) for value in a.smoke_row_indices.split(',') if value]
    if smoke_rows and (not a.smoke_steps or len(set(smoke_rows))!=len(smoke_rows)
                       or a.smoke_steps>len(smoke_rows) or any(not 0<=i<len(rows) for i in smoke_rows)):
        raise ValueError('SMOKE_ROW_SELECTION_REQUIRES_VALID_EXPLICIT_SMOKE')
    if data['schema'] != 'pose_quality_all_pt_manifest_v1' or data.get('fit_mode') != 'apo_dense_common_core':
        raise ValueError('REQUIRES_ALL_PT_COMMON_CORE_MANIFEST')
    initial = torch.load(a.init_checkpoint, map_location='cpu', weights_only=False)
    model, migration = initialize_model(initial, a.conditioning,rank_protocol=a.rank_protocol)
    model = model.to(device)
    cfg, pose_cfg = model.cfg, model.pose_cfg
    count = sum(p.numel() for p in model.parameters())
    if not 31_000_000 < count <= 35_000_000: raise ValueError(f'COMPLEX_PARAMETER_BUDGET:{count}')
    old = list(model.pose.parameters())
    added = [p for name,p in model.named_parameters() if not name.startswith('pose.')]
    optimizer = torch.optim.AdamW([dict(params=old, lr=1e-5), dict(params=added, lr=1e-4)], weight_decay=1e-4)
    source_paths = ['multiflowdock/models/terminal_complex_quality.py', 'multiflowdock/data_v2/complex_quality.py',
                    'multiflowdock/models/terminal_pose_quality.py', 'multiflowdock/data_v2/pose_quality.py',
                    'multiflowdock/dynamic_v2/state.py', 'scripts/train_terminal_complex_quality.py']
    config = dict(schema=SCHEMA, cfg=asdict(cfg), pose_cfg=asdict(pose_cfg), parameters=count,
        manifest=str(a.manifest), manifest_sha256=sha(a.manifest), samples=len(rows),
        trunk_checkpoint=str(a.trunk_checkpoint), trunk_sha256=sha(a.trunk_checkpoint),
        init_checkpoint=str(a.init_checkpoint), init_sha256=sha(a.init_checkpoint),
        init_step=initial['step'], init_epoch=initial['epoch'], init_position=initial['position'],
        initialization=migration['initialization'],
        epochs=a.epochs, warmup_epochs=a.warmup_epochs, seed=20261008, k=4, batch=1, accumulation=1,
        old_lr=1e-5, new_lr=1e-4, weight_decay=1e-4, clip=5., scaler='none_'+a.precision,
        labels=LABEL_PROTOCOL, candidates=CANDIDATE_PROTOCOL, fit_mode='apo_dense_common_core',
        bin_ce=1., interface_huber=.25, backbone_ce=.25, chi_huber=.25, rank_weight=.1,
        bb_pair_weight=a.bb_pair_weight,freeze_pose=a.freeze_pose,
        protein_region_weights=dict(frozen_Broad=4.,frame_action=2.,other=1.),
        rank_gradient='readout_only_detached_summaries', frozen=['Static', 'Dynamic']+(['old_pose'] if a.freeze_pose else []),
        roi='frozen_Static_Broad_INPUT_ONLY_fixed_per_task', prior_cache=str(a.prior_cache),
        real_bank=str(a.real_bank),evaluation='epoch0_and_every_complete_epoch_matched_core_gauge_PT20',
        save_every=a.save_every, smoke=bool(a.smoke_steps),
        smoke_row_indices=smoke_rows,
        source_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in source_paths})
    if cfg.rank_protocol != 'legacy_tanh_v1':
        config['rank_loss']=dict(protocol=cfg.rank_protocol,margin=.2,raw_penalty=.01,
            unreachable_pair_policy='count_exclude_pair_only_keep_all_PT_and_point_supervision')
    trunk_changed = validate_trunk_migration(initial['config']['trunk_sha256'], config['trunk_sha256'],
        allow_change=a.allow_trunk_change, resume=a.resume)
    if trunk_changed:
        config['trunk_migration'] = dict(source_sha256=initial['config']['trunk_sha256'],
            target_sha256=config['trunk_sha256'], semantics='fixed_new_prior_weights_only_fresh_optimizer')
    a.output_dir.mkdir(parents=True, exist_ok=a.resume)
    lock = (a.output_dir/'trainer.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.checkpoint_dir.mkdir(parents=True, exist_ok=a.resume); a.prior_cache.mkdir(parents=True, exist_ok=True)
    epoch = position = step = 0
    if a.resume:
        state = torch.load(a.output_dir/'training_state_latest.pt', map_location='cpu', weights_only=False)
        if state['config'] != config: raise ValueError('EXACT_RESUME_CONFIG_CHANGED')
        model.load_state_dict(state['model'], strict=True); optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for key,value in values.items():
                if torch.is_tensor(value): values[key] = value.to(device)
        epoch,position,step = state['epoch'],state['position'],state['step']
        torch.set_rng_state(state['rng_cpu']); torch.cuda.set_rng_state(state['rng_cuda'], device)
        print('[EXACT_RESUME]',step,epoch,position,flush=True)
    else:
        write_json(a.output_dir/'initialization.json',dict(**migration,source=str(a.init_checkpoint),
            source_step=initial['step'],source_epoch=initial['epoch'],source_position=initial['position'],
            optimizer='fresh_AdamW_not_old_state_resume'))
        write_json(a.output_dir/'run_config.json',config)
    del initial
    loaders={}; input_loaders={}; static_model=static_cfg=None
    def load(row, input_only=False):
        bank = input_loaders if input_only else loaders
        root=row['root']
        if root not in bank:
            bank[root]=StrictPTV2Loader(root,profile=BuildProfile.INPUT_ONLY if input_only else BuildProfile.GENERATOR_TRAINING)
        sample=bank[root].load_index(row['index'])
        if sample.meta['sample_uid'] != row['sample_uid']: raise ValueError('SAMPLE_UID_CHANGED')
        return sample
    def prior(row):
        nonlocal static_model,static_cfg
        path=a.prior_cache/(row['sample_uid'].split(':')[-1]+'.pt')
        if path.is_file():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['trunk_sha256']!=config['trunk_sha256'] or saved['sample_uid']!=row['sample_uid']:
                raise ValueError('COMPLEX_PRIOR_PROVENANCE_CHANGED')
        else:
            sample=load(row,True)
            if sample.targets is not None: raise ValueError('STATIC_TARGET_VISIBILITY')
            item=frozen_item(sample)
            with torch.random.fork_rng(devices=[0]):
                if static_model is None:
                    static_model,static_cfg=load_model(a.trunk_checkpoint,device,item)
                    static_model.requires_grad_(False);static_model.eval()
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    out=static_model(**static_kwargs(prepare_batch(item,device),device,static_cfg))
            saved=dict(sample_uid=row['sample_uid'],trunk_sha256=config['trunk_sha256'],
                s_lig=out.s_lig.detach().cpu(),s_res=out.s_res.detach().cpu(),broad_res_mask=out.broad_res_mask.detach().cpu())
            save_pt(path,saved)
        return SimpleNamespace(s_lig=saved['s_lig'].to(device),s_res=saved['s_res'].to(device)),saved['broad_res_mask']
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True;print('[STOP_REQUEST] finish K4 boundary',flush=True)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def save(reason):
        component=dict(schema=SCHEMA,config=config,model=model.state_dict(),step=step,epoch=epoch,
                       position=position,save_reason=reason)
        save_pt(a.checkpoint_dir/'complex_quality_latest.pt',component)
        save_pt(a.output_dir/'training_state_latest.pt',dict(component,optimizer=optimizer.state_dict(),
                rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device)))
        print('[SAVE]',reason,step,epoch,position,flush=True)
    def grad_norm(module):
        return float(sum((p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None),
                         torch.zeros((),device=device)).sqrt())
    print('[START]',json.dumps(dict(parameters=count,samples=len(rows),epochs=a.epochs,k=4,
          warmup_epochs=a.warmup_epochs,step=step,epoch=epoch,position=position)),flush=True)
    if not a.resume: save('initial')
    def evaluate():
        # Separate process prevents evaluation constructors/dropout from changing
        # the trainer's RNG. Parent retains the GPU5 lock for the entire operation.
        with (a.output_dir/'evaluation.log').open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate_terminal_complex_quality.py')),
                '--checkpoint',str(a.checkpoint_dir/'complex_quality_latest.pt'),
                '--manifest',str(a.manifest),'--real-bank',str(a.real_bank),
                '--output',str(a.output_dir/f'real_bank_epoch{epoch:03d}.json')],stdout=log,stderr=log,check=True)
        print('[REAL_BANK_COMPLETE]',epoch,flush=True)
    if not a.smoke_steps and not a.resume: evaluate()
    start=time.monotonic();updates=0; model.train()
    while epoch<a.epochs:
        warm=epoch<a.warmup_epochs
        train_pose=not warm and not a.freeze_pose
        model.pose.requires_grad_(train_pose)
        model.pose.train() if train_pose else model.pose.eval()
        order=smoke_rows.copy() if smoke_rows else list(range(len(rows)))
        if not smoke_rows:random.Random(20261008+epoch).shuffle(order)
        for slot in range(position,len(order)):
            row=rows[order[slot]]; sample=load(row);static,region=prior(row)
            candidates,diag=online_complex_candidates(sample,20261008+epoch*1_000_003+order[slot]*1009)
            labels=[complex_quality_labels(sample.inputs,sample.targets,l,p,v,row['permutations'],region)
                    for l,p,v,_ in candidates]
            optimizer.zero_grad(set_to_none=True); outputs=[];parts_sum={};hist=[0]*5;point_losses=[]
            for (lig,prot,valid,_),label in zip(candidates,labels):
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.precision=='bf16'):
                    out=model(static,**complex_scorer_kwargs(sample.inputs,lig,prot,valid,region,device))
                    loss,parts=complex_quality_loss(out,label)
                if not torch.isfinite(loss): raise ValueError('COMPLEX_NONFINITE_LOSS:'+row['sample_uid'])
                if a.bb_pair_weight:
                    point_losses.append(loss);outputs.append(out)
                else:
                    (loss/4).backward();outputs.append({key:out[key] for key in
                        ('joint_score','rank_raw','rank_base_logit','rank_correction','rank_feature_rms')})
                for key in ('bin_ce','interface_huber','backbone_ce','chi_huber'):
                    parts_sum[key]=parts_sum.get(key,0.)+float(parts[key])/4
                hist[label['bin']]+=1
            prefs=ranking_preferences(labels)
            rank,rank_parts=ranking_loss(outputs,prefs,protocol=cfg.rank_protocol,
                cap=cfg.rank_correction_cap,return_parts=True)
            if a.bb_pair_weight:
                paired,paired_parts=backbone_pair_loss(outputs,labels)
                total=torch.stack(point_losses).mean()+a.bb_pair_weight*paired
                if not warm:total=total+.1*rank
                total.backward()
                parts_sum.update({k:float(v) if torch.is_tensor(v) else v for k,v in paired_parts.items()})
            elif not warm: (.1*rank).backward()
            if not train_pose and any(p.grad is not None for p in model.pose.parameters()):
                raise ValueError('FROZEN_POSE_RECEIVED_GRADIENT')
            groups={key:grad_norm(module) for key,module in dict(old_pose=model.pose,
                protein_global=model.protein_global,apo_adapter=model.apo_adapter,
                backbone_head=model.backbone_head,chi_head=model.chi_head,rank_head=model.rank_head).items()}
            groups.update({key:grad_norm(getattr(model,key)) for key in ('static_condition','interaction_condition') if hasattr(model,key)})
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
            optimizer.step();step+=1;position=slot+1;updates+=1
            if static_model is not None and any(p.grad is not None for p in static_model.parameters()):
                raise ValueError('UNEXPECTED_STATIC_GRADIENT')
            record=dict(step=step,epoch=epoch+1,position=position,n=len(rows),phase='new_branch_warmup' if warm else ('frozen_pose_protein_quality' if a.freeze_pose else 'joint'),
                **parts_sum,rank_loss=float(rank.detach()),rank_pairs=len(prefs),group_grad=groups,grad=grad,bins=hist,
                backbone_n=sum(int(z['backbone_mask'].sum()) for z in labels),chi_n=sum(int(z['chi_mask'].sum()) for z in labels),
                candidate_diagnostics=diag,sample_uid=row['sample_uid'],seconds_elapsed=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated(device)/2**20)
            if cfg.rank_protocol != 'legacy_tanh_v1':
                record.update({key:float(value) if torch.is_tensor(value) else value
                               for key,value in rank_parts.items()})
                record['rank_correction_abs_max']=max(float(out['rank_correction'].detach().abs().max()) for out in outputs)
                record['rank_feature_rms']=sum(float(out['rank_feature_rms']) for out in outputs)/len(outputs)
            with (a.output_dir/'metrics.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            if step<=3 or step%10==0:print('[UPDATE]',json.dumps(record),flush=True)
            if step%a.save_every==0:save('periodic')
            if stopping or (a.smoke_steps and updates>=a.smoke_steps):
                save('graceful_stop' if stopping else 'smoke_complete');return
        if smoke_rows:
            save('smoke_selection_exhausted');return
        epoch+=1;position=0;save('epoch_complete')
        save_pt(a.checkpoint_dir/f'complex_quality_epoch{epoch:03d}.pt',dict(schema=SCHEMA,config=config,
            model=model.state_dict(),step=step,epoch=epoch,position=position,save_reason='epoch_complete'))
        if not a.smoke_steps: evaluate()
    save('complete');print('[ALL_COMPLETE]',flush=True)


if __name__=='__main__':main()
