"""Approved frozen-Trunk audit. No Dynamic, q0, optimizer or PT writes."""
import os
PHYSICAL_GPU = int(os.environ.get('TRUNK_AUDIT_GPU', '5'))
os.environ.update(CUDA_VISIBLE_DEVICES=str(PHYSICAL_GPU),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse,collections,copy,fcntl,gc,hashlib,json,math,resource,subprocess,sys,time,traceback
from contextlib import ExitStack
from pathlib import Path

BASE=Path('/data/exp/users/wuzheyu/outputs')
SOURCE=Path(os.environ.get('TRUNK_AUDIT_SOURCE',str(BASE/'ckpt/denoiser/reward_qualification_step96700_20261021_190421/source_snapshot')))
sys.path[:0]=[str(SOURCE),str(SOURCE/'scripts')]
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from evaluate_static_trunk_dynamic_init import load_model,frozen_item,mask_metrics,distance_metrics,aligned_logits
from evaluate_static_gate12_u8_decision import prepare_batch,static_kwargs
from static_trunk_v5_audit_utils import autocast_context
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
from static_center_comparison import score_centers


def put(path,data):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(cpu_tree(v) for v in value)
    return value
def device_tree(value,device):
    if torch.is_tensor(value):return value.to(device)
    if isinstance(value,dict):return {k:device_tree(v,device) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(device_tree(v,device) for v in value)
    return value
def scalar_tree(value):
    if torch.is_tensor(value):return float(value.detach().float()) if value.numel()==1 else None
    if isinstance(value,dict):return {k:scalar_tree(v) for k,v in value.items() if not (torch.is_tensor(v) and v.numel()!=1) and not k.startswith('debug_')}
    if isinstance(value,(str,bool,int)) or value is None:return value
    if isinstance(value,float):return value if math.isfinite(value) else None
    return None


def get_gpu():
    x=subprocess.check_output(['nvidia-smi','-i',str(PHYSICAL_GPU),'--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(physical=int(x[0]),uuid=x[1].strip(),memory_MiB=int(x[2]),utilization=int(x[3]))
def cpus_idle(n):
    import psutil
    reserved=set()
    for p in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
        aff=p.info.get('cpu_affinity') or []
        if p.pid!=os.getpid() and p.info.get('cmdline') and 0<len(aff)<=32:reserved.update(aff)
    load=psutil.cpu_percent(interval=.5,percpu=True);cpus=[];seen=set()
    for c in sorted((i for i in os.sched_getaffinity(0) if i not in reserved and load[i]<15),key=lambda i:(load[i],i)):
        p=Path(f'/sys/devices/system/cpu/cpu{c}/topology');key=((p/'physical_package_id').read_text(),(p/'core_id').read_text())
        if key not in seen:cpus.append(c);seen.add(key)
        if len(cpus)==n:break
    if len(cpus)!=n:raise RuntimeError('NO_IDLE_CPU_SET')
    os.sched_setaffinity(0,set(cpus));return cpus


class Audit:
    def __init__(self,out,phase):
        self.out=out;self.phase=phase;self.recipe=json.loads((out/'recipe.json').read_text());self.panel=json.loads((out/'panel.json').read_text())['rows']
        self.il={};self.tl={};self.device=torch.device('cuda:0');self.model=None;self.cfg=None;self.hook_handle=None;self.center_kwargs=None;self.capture=False
        self.stack=ExitStack();self.started=time.time()
        self.ledger=json.loads((out/'calls.json').read_text()) if (out/'calls.json').exists() else dict(base=0,invariance=0,gradient=0,loading=0,readout=0,GPU_seconds=0)
    def enter(self):
        rt=json.loads((BASE/'evaluations/fm_capacity40_159800_until0830_20261028_211306/runtime.json').read_text())
        for p,mode in [(Path(rt['shared_CPU_lock']),fcntl.LOCK_SH),(Path(rt['GPU_lock_root'])/f'gpu{PHYSICAL_GPU}.lock',fcntl.LOCK_EX),(self.out/'writer.lock',fcntl.LOCK_EX)]:
            f=self.stack.enter_context(p.open('a'));fcntl.flock(f,mode|fcntl.LOCK_NB)
        cpus=cpus_idle(4);before=get_gpu();apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if before['memory_MiB']>512 or before['utilization']>5 or before['uuid'] in apps:raise RuntimeError(f'GPU{PHYSICAL_GPU}_NOT_IDLE_NO_PREEMPTION')
        if self.ledger['GPU_seconds']>=28800:raise RuntimeError('GPU_BUDGET_EXHAUSTED')
        self.gpu_start=time.time();self.ckpt=Path(self.recipe['checkpoint']);self.ckpt_sha=digest(self.ckpt)
        put(self.out/f'{self.phase}_resource.json',dict(pid=os.getpid(),CPU_affinity=cpus,GPU_before=before,start_unix=self.gpu_start,checkpoint_SHA256=self.ckpt_sha))
        return self
    def tick(self,kind):
        if (self.out/'stop.request').exists():raise RuntimeError('USER_STOP_REQUESTED')
        if time.time()-self.gpu_start+self.ledger['GPU_seconds']>28800:raise RuntimeError('GPU_BUDGET')
        if time.process_time()>14400:raise RuntimeError('PARENT_CPU_BUDGET')
        import psutil
        if psutil.virtual_memory().available<128*2**30:raise RuntimeError('AVAILABLE_MEMORY_HEADROOM')
        limits=dict(base=1152,invariance=64,gradient=64,readout=384)
        if kind in limits and self.ledger[kind]>=limits[kind]:raise RuntimeError('CALL_BUDGET_'+kind)
        self.ledger[kind]+=1;put(self.out/'calls.json',self.ledger)
    def sample(self,row,target=False):
        bank=self.tl if target else self.il;root=row['root']
        if root not in bank:bank[root]=StrictPTV2Loader(root,profile=BuildProfile.GENERATOR_TRAINING if target else BuildProfile.INPUT_ONLY)
        s=bank[root].load_index(row['input_index']);assert s.meta['sample_uid']==row['UID'];return s
    def kwargs(self,sample):return static_kwargs(prepare_batch(frozen_item(sample),self.device),self.device,self.cfg)
    def load(self,sample):
        self.tick('loading');self.model,self.cfg=load_model(self.ckpt,self.device,frozen_item(sample))
        self.model.eval()
        if self.model.center_head is None:raise RuntimeError('CENTER_HEAD_MISSING')
        def hook(module,args,kwargs):
            if self.capture:self.center_kwargs=cpu_tree(kwargs)
        self.hook_handle=self.model.center_head.register_forward_pre_hook(hook,with_kwargs=True)
        architecture=dict(component_checkpoint=str(self.ckpt),checkpoint_SHA256=self.ckpt_sha,
            actual_attributes={k:getattr(self.model,k,None) for k in ['hidden','pair_hidden','intra_recycle_steps','global_recycle_steps','sparse_recycle_steps','global_recycle_detach','global_recycle_full_grad','recycle_detach']},
            module_parameters={name:sum(p.numel() for p in module.parameters()) for name,module in self.model.named_children()},
            effective_cfg={k:v for k,v in vars(self.cfg).items() if k.startswith('w_static') or k in ['static_architecture_id','static_workspace8_stage']},
            center_weight=1.,support_weight=1.,center_LR=1e-4,shared_LR=1e-5,source_snapshot=str(SOURCE))
        put(self.out/'architecture_actual.json',architecture)
    def close(self):
        if self.hook_handle:self.hook_handle.remove()
        if self.model is not None:del self.model;self.model=None
        self.center_kwargs=None;gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache();torch.cuda.synchronize()
        self.ledger['GPU_seconds']+=time.time()-self.gpu_start;put(self.out/'calls.json',self.ledger)
        assert digest(self.ckpt)==self.ckpt_sha
        put(self.out/f'{self.phase}_completion.json',dict(status='PHASE_EXITING',calls=self.ledger,GPU_after_context_clear=get_gpu(),checkpoint_unchanged=True,
            CPU_seconds=time.process_time(),wall_seconds=time.time()-self.started,own_pid=os.getpid(),Dynamic_forwards=0,q0=0,optimizer_updates=0))
        self.stack.close()


def reference(sample,device):
    x,y=sample.inputs,sample.targets
    pp=y['target_prot_atom_pos_holo_aligned'].to(device).float();rv=y['target_prot_atom_valid'].to(device).bool();heavy=x['prot_atom_is_heavy'].to(device).bool();ri=x['prot_atom_res_index'].to(device).long()
    lp=y['target_lig_atom_pos_holo_apo'].to(device).float();lv=y['target_lig_atom_valid'].to(device).bool();nr=len(x['prot_res_pos'])
    if not bool(lv.all()) or not lv.any():raise ValueError('LIGAND_REFERENCE_PARTIAL')
    near=torch.full((len(pp),),float('inf'),device=device)
    for k in range(0,len(pp),512):near[k:k+512]=torch.cdist(pp[k:k+512],lp).amin(-1)
    truths={};known={}
    count=torch.bincount(ri,minlength=nr);mapped=torch.bincount(ri[rv],minlength=nr)
    for cutoff in [5,8]:
        g=torch.zeros(nr,dtype=torch.bool,device=device);g[ri[rv&heavy&(near<=cutoff)]]=True;truths[cutoff]=g;known[cutoff]=g|((count>0)&(count==mapped))
    return lp,truths,known


def scores(output,sample,device,center):
    lp,truth,known=reference(sample,device);res=sample.inputs['prot_res_pos'].to(device).float();b=output.broad_res_mask.bool()
    if not truth[8].any():raise ValueError('EMPTY_GT8')
    centers=dict(learned=center[0],broad_mean=res[b].mean(0),all_mean=res.mean(0),oracle_GT8_apo=res[truth[8]].mean(0))
    # Same learned scores, one pre-registered spatial-mode readout, input only.
    w=output.center_logits_res.float().softmax(0);dist=torch.cdist(res,res)
    kernel=torch.exp(-dist.square()/(2*8.**2));mass=kernel@w;mode=int(mass.argmax());local=w*kernel[mode];centers['spatial_mode_h8']=(local[:,None]*res).sum(0)/local.sum()
    center_scores=score_centers(centers,lp,res[truth[8]].mean(0))
    for k,v in centers.items():center_scores[k]['position']=v.detach().cpu().tolist()
    metrics=dict(centers=center_scores,pocket8_n=int(truth[8].sum()),pocket5_n=int(truth[5].sum()),n_res=len(res),
        broad8=mask_metrics(b,truth[8],known[8]),broad5=mask_metrics(b,truth[5],known[5]),broad_fraction=float(b.float().mean()),
        reference=dict(ligand_complete=True,protein_target_fraction=float(sample.targets['target_prot_atom_valid'].float().mean()),
            alignment_valid=bool(sample.targets['target_alignment_valid'].all()),GT8_unknown_residues=int((~known[8]).sum())),
        center=dict(weight_on_GT8=float(w[truth[8]].sum()),weight_on_Broad=float(w[b].sum()),effective_residues=float(1/w.square().sum()),
            entropy=float(-(w*w.clamp_min(1e-30).log()).sum()),top1=float(w.max()),mode_anchor_index=mode),
        distance={},recycle_stats=scalar_tree(output.recycle_stats),pairformer_stats=scalar_tree(output.pairformer_stats),global_stats=scalar_tree(output.global_distogram_stats),
        interface_aliases=dict(pocket_final_same_storage=output.pocket_logits_res.data_ptr()==output.final_pocket_logits_res.data_ptr(),
            NCI_available=output.nci_available,NCI_exact_zero=bool((output.nci_logits==0).all()),chi_relevance_zero=bool((output.chi_relevance_logits==0).all())),
        selector_provenance={k:int(getattr(output,k).sum()) for k in ['selected_pair_atomwise_mask','selected_pair_route_quota_mask','selected_pair_workspace8_mask','selected_pair_workspace8_residue_anchor_mask','selected_pair_workspace8_ligand_anchor_mask','selected_pair_workspace8_core_mask','selected_pair_workspace8_boundary_mask'] if torch.is_tensor(getattr(output,k,None))})
    endpoint=build_static_endpoint_labels(prepare_batch(frozen_item(sample),device),device=device)
    if endpoint is None or not endpoint.valid:metrics['distance']=dict(status='REFERENCE_NOT_ELIGIBLE');return metrics
    bins=output.global_distance_bin_centers.float()
    branches=[('global','global_distance_logits','global_edge_lig_index','global_edge_res_index'),('pairformer','pairformer_distance_logits','pairformer_edge_lig_index','pairformer_edge_res_index'),('sparse','selected_global_distance_logits','edge_lig_index','edge_res_index'),('final_broad','final_broad_distance_logits','final_broad_edge_lig_index','final_broad_edge_res_index')]
    for n,l,li,ri in branches:metrics['distance'][n]=distance_metrics(getattr(output,l),getattr(output,li),getattr(output,ri),endpoint,bins)
    for n,l,li,ri in branches[:2]:
        z=aligned_logits(getattr(output,l),getattr(output,li),getattr(output,ri),output.edge_lig_index,output.edge_res_index,len(res))
        metrics['distance'][n+'_same_sparse_support']=distance_metrics(z,output.edge_lig_index,output.edge_res_index,endpoint,bins)
    debug=output.recycle_stats.get('debug_global_distance_logits_by_pass',())
    metrics['distance']['global_by_pass']=[distance_metrics(v,output.global_edge_lig_index,output.global_edge_res_index,endpoint,bins) for v in debug]
    return metrics


def predict(a,row):
    s=a.sample(row);a.load(s) if a.model is None else None
    kw=a.kwargs(s);kw['return_recycle_diagnostics']=True
    a.capture=row['deep64'];a.center_kwargs=None
    a.tick('base');start=time.time()
    with torch.no_grad(),autocast_context(a.device):o=a.model(**kw)
    torch.cuda.synchronize();res=s.inputs['prot_res_pos'].to(a.device);rb=torch.zeros(len(res),dtype=torch.long,device=a.device)
    c=center_from_logits(o.center_logits_res.float(),res,rb,1)
    capture=dict(UID=row['UID'],index=row['index'],center_logits=o.center_logits_res.detach().cpu(),learned_center=c.detach().cpu(),
        broad=o.broad_res_mask.detach().cpu(),global_route=o.global_route_logits_res.detach().cpu(),res_positions=res.detach().cpu(),res_ids=s.inputs['prot_res_ids'],
        target_loaded=False,source_protein_coordinates='INPUT apo',seed_contract='checkpoint verified clean rdkit_min_energy_sidecar')
    torch.save(capture,a.out/'predictions'/f'{row["index"]:04d}.pt')
    if a.center_kwargs is not None:torch.save(a.center_kwargs,a.out/'deep_cache'/f'{row["index"]:04d}.pt')
    a.center_kwargs=None
    target=a.sample(row,target=True)
    metric=scores(o,target,a.device,c)
    result=dict(index=row['index'],UID=row['UID'],id=row['id'],cohort=row['cohort'],status='MEASURED',metrics=metric,seconds=time.time()-start,
        scientific_Trunk_forwards=1,Dynamic_forwards=0,q0=0,optimizer_updates=0)
    del o,kw,target,s
    return result


def baseline(a):
    for name in ['predictions','results','deep_cache']: (a.out/name).mkdir(exist_ok=True)
    completed=0;technical=0
    for row in a.panel:
        if (a.out/'stop.request').exists():raise RuntimeError('USER_STOP_REQUESTED')
        p=a.out/'results'/f'{row["index"]:04d}.json'
        if p.exists():completed+=1;continue
        try:r=predict(a,row)
        except Exception as exc:
            if str(exc) in ('USER_STOP_REQUESTED','GPU_BUDGET','PARENT_CPU_BUDGET','AVAILABLE_MEMORY_HEADROOM') or str(exc).startswith('CALL_BUDGET_'):
                raise
            traceback.print_exc();r=dict(index=row['index'],UID=row['UID'],id=row['id'],cohort=row['cohort'],status='TECHNICAL_OR_REFERENCE_GAP',error=type(exc).__name__+':'+str(exc))
            if isinstance(exc,torch.OutOfMemoryError):r['stage']='OOM';gc.collect();torch.cuda.empty_cache()
            technical+=1
        put(p,r);completed+=1
        put(a.out/'state.json',dict(status='BASELINE_RUNNING',completed=completed,total=1152,last_index=row['index'],calls=a.ledger,pid=os.getpid()))
        print('BASE',completed,r['status'],row['id'],flush=True)
        if completed==16:
            first=[json.loads((a.out/'results'/f'{i:04d}.json').read_text()) for i in range(16)]
            ok=sum(x['status']=='MEASURED' and 'global' in x['metrics']['distance'] for x in first)
            put(a.out/'first16_gate.json',dict(completed=16,scored_full_distance=ok,technical_or_reference_gaps=technical,already_counted_in_1152=True))
            if ok<12:raise RuntimeError('FIRST16_SCORE_CHAIN_NOT_CLOSED_PAUSE')
    put(a.out/'state.json',dict(status='BASELINE_COMPLETE_DEEP_PENDING',completed=completed,calls=a.ledger))


def invariance(a):
    (a.out/'invariance').mkdir(exist_ok=True)
    selected=[r for r in a.panel if r['invariance32']]
    for row in selected:
        path=a.out/'invariance'/f'{row["index"]:04d}.json'
        if path.exists():continue
        s=a.sample(row);a.load(s) if a.model is None else None;kw=a.kwargs(s)
        original=torch.load(a.out/'predictions'/f'{row["index"]:04d}.pt',map_location='cpu',weights_only=False)
        results=[]
        for mode in ['independent_rigid','reverse_residue_order']:
            k={name:v.clone() if torch.is_tensor(v) else v for name,v in kw.items()};nr=len(k['prot_res_pos']);perm=None
            if mode=='independent_rigid':
                rp=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]],device=a.device);rl=torch.tensor([[1.,0,0],[0,0,-1],[0,1,0]],device=a.device)
                t=torch.tensor([17.,-23,11],device=a.device)
                k['prot_res_pos']=k['prot_res_pos']@rp.T+t;k['lig_atom_pos_seed']=k['lig_atom_pos_seed']@rl.T+torch.tensor([-7.,9,13],device=a.device)
            else:
                perm=torch.arange(nr-1,-1,-1,device=a.device)
                for name in ['prot_res_feat','prot_res_pos','res_batch','sidecar_esm_res_emb']:
                    if torch.is_tensor(k.get(name)):k[name]=k[name][perm]
                if torch.is_tensor(k.get('prot_res_edge_index')):k['prot_res_edge_index']=nr-1-k['prot_res_edge_index']
            a.tick('invariance')
            try:
                with torch.no_grad(),autocast_context(a.device):o=a.model(**k)
                c=center_from_logits(o.center_logits_res.float(),k['prot_res_pos'],k['res_batch'],1)[0]
                if mode=='independent_rigid':c=(c-t)@rp
                logits=o.center_logits_res.detach().float().cpu();b=o.broad_res_mask.detach().cpu()
                if perm is not None:logits=logits.flip(0);b=b.flip(0)
                old=original['broad'].bool();new=b.bool();union=int((old|new).sum());delta=logits-original['center_logits'].float()
                # Contribution logits have arbitrary additive gauge; compare weights too.
                results.append(dict(mode=mode,status='MEASURED',center_equivariance_error_A=float((c.cpu()-original['learned_center'][0]).norm()),
                    center_logits_max_abs_delta=float(delta.abs().max()),center_weight_L1=float((logits.softmax(0)-original['center_logits'].float().softmax(0)).abs().sum()),
                    Broad_Jaccard=int((old&new).sum())/union if union else 1.,Broad_changed_residues=int((old!=new).sum())))
                del o
            except Exception as exc:traceback.print_exc();results.append(dict(mode=mode,status='TECHNICAL_GAP',error=str(exc)))
        put(path,dict(index=row['index'],UID=row['UID'],results=results))
        print('INVARIANCE',row['index'],flush=True)


def readouts(a):
    (a.out/'readouts').mkdir(exist_ok=True)
    for row in [r for r in a.panel if r['deep64']]:
        path=a.out/'readouts'/f'{row["index"]:04d}.json'
        if path.exists():continue
        s=a.sample(row);a.load(s) if a.model is None else None
        cache=a.out/'deep_cache'/f'{row["index"]:04d}.pt'
        if not cache.exists():put(path,dict(index=row['index'],UID=row['UID'],status='NO_BASE_CAPTURE'));continue
        kwargs=device_tree(torch.load(cache,map_location='cpu',weights_only=False),a.device)
        old=torch.load(a.out/'predictions'/f'{row["index"]:04d}.pt',map_location='cpu',weights_only=False)
        target=a.sample(row,target=True);lp,truth,known=reference(target,a.device);positions=target.inputs['prot_res_pos'].to(a.device)
        scores_out=[];head=a.model.center_head
        for mode in a.recipe['center_interventions']:
            k=dict(kwargs);handles=[]
            def zero(module,args,value):return torch.zeros_like(value)
            def zero_pool(module,args,value):return (torch.zeros_like(value[0]),value[1])
            if mode=='global_single_and_global_summary':k['global_summary']=torch.zeros_like(k['global_summary']);handles.append(head.global_single.register_forward_hook(zero))
            elif mode=='final_single':handles.append(head.final_single.register_forward_hook(zero))
            elif mode=='ligand_summary':handles.append(head.ligand.register_forward_hook(zero))
            elif mode=='PF_pool':handles.append(head.pf_pool.register_forward_hook(zero_pool))
            elif mode=='Sparse_pool':handles.append(head.sparse_pool.register_forward_hook(zero_pool))
            elif mode=='metadata':handles.append(head.metadata.register_forward_hook(zero))
            a.tick('readout')
            try:
                with torch.no_grad(),autocast_context(a.device):z=head(**k)
                c=center_from_logits(z.float(),positions,torch.zeros(len(positions),device=a.device,dtype=torch.long),1)[0]
                scored=score_centers(dict(intervened=c),lp,positions[truth[8]].mean(0))['intervened']
                scores_out.append(dict(source_removed=mode,status='MEASURED',center_displacement_from_original_A=float((c.cpu()-old['learned_center'][0]).norm()),scores=scored))
            except Exception as exc:scores_out.append(dict(source_removed=mode,status='TECHNICAL_GAP',error=str(exc)))
            finally:
                for h in handles:h.remove()
        put(path,dict(index=row['index'],UID=row['UID'],status='MEASURED',interventions=scores_out,scope='local frozen readout dependency; zero removal is an intervention, not retrained pruning proof'))
        del kwargs,k;gc.collect();print('READOUTS',row['index'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--phase',choices=['baseline','invariance','readouts'],required=True);args=ap.parse_args()
    a=Audit(args.run,args.phase)
    try:
        a.enter()
        {'baseline':baseline,'invariance':invariance,'readouts':readouts}[args.phase](a)
    except Exception:
        put(args.run/f'{args.phase}_failure.json',dict(error=traceback.format_exc(),calls=a.ledger,unix=time.time()));raise
    finally:
        if hasattr(a,'gpu_start'):a.close()


if __name__=='__main__':main()
