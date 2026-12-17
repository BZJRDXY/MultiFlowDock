"""Post-hoc CPU analysis of a complete frozen 4246-case Trunk inference.

All labels/permutations are evaluation-only. Patterns are overlapping geometric
descriptions, not causal proof, ligand docking success or approved fixes.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack
import fcntl,json,math,time
from pathlib import Path
import numpy as np


def nested(value,*keys):
    for key in keys:
        if not isinstance(value,dict) or key not in value:return None
        value=value[key]
    return value


def describe(values):
    a=np.array([float(v) for v in values if v is not None and np.isfinite(v)],dtype=float)
    if not len(a):return dict(n=0,mean=None,median=None,p90=None,p95=None,max=None)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)),max=float(a.max()))


def binned(values,limits):
    counts=Counter();missing=0
    for x in values:
        if x is None or not np.isfinite(x):missing+=1;continue
        i=next((i for i,t in enumerate(limits) if x<=t),len(limits));counts[str(i)]+=1
    return dict(upper_bounds=limits,counts=dict(counts),missing=missing)


def simple_patterns(f):
    out=[];c=f.get('heavy_center_error_A');rec=f.get('Broad_budget_normalized_recall');raw=f.get('Broad_recall')
    if c is not None and c>6:
        if rec is not None and rec>=.95:out.append('FAR_CENTER_DESPITE_BROAD_BUDGET_COVERAGE')
        if rec is not None and rec<.8:out.append('FAR_CENTER_WITH_BROAD_MISS')
    if c is not None and c<=1 and rec is not None and rec<.8:out.append('GOOD_CENTER_BROAD_MISS')
    if raw is not None and raw<.8 and rec is not None and rec>=.95:out.append('LOW_RAW_RECALL_NEAR_BUDGET_UPPER_BOUND')
    mae=f.get('Global_inrange_MAE_A')
    if c is not None and c<=1 and mae is not None and mae>5:out.append('GOOD_CENTER_LARGE_GLOBAL_DISTANCE_ERROR')
    offset=f.get('GT8_center_to_ligand_centroid_A')
    if c is not None and c<=1 and offset is not None and offset>8:out.append('GT8_CENTER_FIT_NOT_LIGAND_CENTROID_FIT')
    return out


def summary(rows):
    keys=['training_center_error_A','heavy_center_error_A','ligand_centroid_error_A','nearest_ligand_atom_error_A',
        'Broad_recall','Broad_budget_normalized_recall','GT8_weight_mass','Global_KL','Global_inrange_MAE_A',
        'PF_inrange_MAE_A','Sparse_inrange_MAE_A','Global_same_sparse_MAE_A','PF_same_sparse_MAE_A',
        'Sparse_legacy_MAE_A','Global_overflow_fraction','h8_offline_center_error_A']
    return dict(n_population=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
        metrics={k:describe([r.get(k) for r in rows]) for k in keys},
        center_bins=binned([r.get('heavy_center_error_A') for r in rows],[1,2,4,6,12]),
        center_gt6=sum(r.get('heavy_center_error_A') is not None and r['heavy_center_error_A']>6 for r in rows),
        center_gt12=sum(r.get('heavy_center_error_A') is not None and r['heavy_center_error_A']>12 for r in rows),
        patterns=dict(Counter(p for r in rows for p in r['patterns'])))


def save(path,data):
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--census',type=Path,required=True)
    p.add_argument('--case-audit',type=Path,required=True);p.add_argument('--fit-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--schema-gate-first4',action='store_true')
    a=p.parse_args();start=time.process_time();wall=time.time()
    import torch,psutil
    torch.set_num_threads(1)
    if not a.schema_gate_first4 and not (a.run/'control/completion.json').exists():raise ValueError('ALL_INFERENCE_RECORDS_MUST_CLOSE_FIRST')
    panel=json.loads((a.run/'panel.json').read_text())['rows']
    if a.schema_gate_first4:
        if json.loads((a.run/'control/qualification.json').read_text())['status']!='PASS':raise ValueError('KNOWN4_FORWARD_QUALIFICATION_NOT_PASSED')
        panel=panel[:4]
    files=[a.run/'results'/f'{r["index"]:04d}.json' for r in panel]
    records={r['UID']:r for f in files if (r:=json.loads(f.read_text()))}
    expected_n=4 if a.schema_gate_first4 else 4246
    if len(records)!=expected_n or set(records)!={r['UID'] for r in panel}:raise ValueError('RESULT_POPULATION_NOT_CLOSED')
    a.output.mkdir(exist_ok=False,parents=True)
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(a.output/'writer.lock',fcntl.LOCK_EX)]:
            fd=stack.enter_context(path.open('a'));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        reserved=set()
        for q in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
            aff=q.info.get('cpu_affinity') or []
            if q.pid!=os.getpid() and q.info.get('cmdline') and 0<len(aff)<=32:reserved.update(aff)
        loads=psutil.cpu_percent(interval=.5,percpu=True);cpus=[c for c in sorted(os.sched_getaffinity(0),key=lambda c:loads[c]) if c not in reserved and loads[c]<15][:2]
        if len(cpus)!=2 or psutil.virtual_memory().available<96*2**30:raise RuntimeError('CPU_ANALYSIS_HEADROOM')
        os.sched_setaffinity(0,set(cpus));save(a.output/'resources.json',dict(pid=os.getpid(),CPUs=cpus,GPUs=[],unix=time.time()))
        geo={r['sample_uid']:r for l in (a.census/'full_census/cases.jsonl').open() if (r:=json.loads(l))}
        risks={r['sample_uid']:r for r in json.loads((a.case_audit/'delivery/symmetry_candidates.json').read_text())}
        alias=json.loads((a.census/'delivery/derived_summary.json').read_text())['family_alias_corrections'];origins={r['sample_uid']:r['verified_origin'] for r in alias}
        features=[];mode_rows=[];capture_gaps=[];cpu_mask_differences=[]
        for item in panel:
            uid=item['UID'];r=records[uid];g=geo[uid];m=r.get('metrics',{});fit=m.get('fit',{})
            f={k:item[k] for k in ['UID','id','index','family','actual_chain_n','n_res','ligand_heavy_atoms','sequence_composition','pocket_geography','mapping_alert','symmetry_risk','conservative_reference_subset','additional_fit100_exposure']}
            f.update(status=r['status'],family_origin=origins.get(uid,item['family']),patterns=[],
                training_center_error_A=fit.get('center_target_error_A'),heavy_center_error_A=nested(m,'centers','learned','oracle_center_a'),
                ligand_centroid_error_A=nested(m,'centers','learned','centroid_a'),nearest_ligand_atom_error_A=nested(m,'centers','learned','nearest_atom_a'),
                GT8_center_to_ligand_centroid_A=nested(m,'centers','oracle_GT8_apo','centroid_a'),
                Broad_recall=nested(m,'broad8','recall'),Broad_count=nested(m,'broad8','count'),Broad_unknown_selected=nested(m,'broad8','unknown_selected'),
                Broad_budget_normalized_recall=fit.get('broad_budget_normalized_recall'),
                Global_KL=nested(fit,'geometry','global','KL'),Global_inrange_MAE_A=nested(fit,'geometry','global','in_range_MAE_A'),
                PF_inrange_MAE_A=nested(fit,'geometry','pairformer','in_range_MAE_A'),Sparse_inrange_MAE_A=nested(fit,'geometry','sparse','in_range_MAE_A'),
                Global_legacy_inrange_MAE_A=nested(m,'distance','global','in_bin_range','mae_a'),
                Global_same_sparse_MAE_A=nested(m,'distance','global_same_sparse_support','mae_a'),
                PF_same_sparse_MAE_A=nested(m,'distance','pairformer_same_sparse_support','mae_a'),
                Sparse_legacy_MAE_A=nested(m,'distance','sparse','mae_a'),Global_overflow_fraction=None,
                h8_offline_center_error_A=nested(m,'centers','spatial_mode_h8','oracle_center_a'),
                center_vs_heavy_definition_same=fit.get('center_target_vs_heavy_definition_same'),
                reference_target_atom_fraction=nested(m,'reference','protein_target_fraction'))
            total_pairs=nested(fit,'geometry','global','n');overflow=nested(fit,'geometry','global','overflow_n')
            if total_pairs and overflow is not None:f['Global_overflow_fraction']=overflow/total_pairs
            if f['Broad_budget_normalized_recall'] is None and f['Broad_recall'] is not None:
                gt=m.get('pocket8_n');b=f['Broad_count']
                if gt and b is not None:f['Broad_budget_normalized_recall']=f['Broad_recall']/min(1,b/gt)
            f['patterns']=simple_patterns(f)
            path=a.run/'predictions'/f'{item["index"]:04d}.pt'
            if path.exists():
                try:
                    cap=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
                    if cap['UID']!=uid or cap['target_loaded'] is not False:raise ValueError('CAPTURE_IDENTITY_OR_INPUT_ONLY_FLAG')
                    pos=cap['res_positions'].double().numpy();center=cap['learned_center'].double().numpy().reshape(3)
                    weight=cap['center_logits'].float().softmax(0).double().numpy();broad=cap['broad'].bool().numpy()
                    if len(pos)!=item['n_res'] or len(weight)!=len(pos):raise ValueError('CAPTURE_SHAPE')
                    f.update(GT8_weight_mass=None,weight_effective_residues=float(1/np.square(weight).sum()),
                        weight_top1=float(weight.max()),weight_entropy=float(-(weight*np.log(np.clip(weight,1e-30,None))).sum()),
                        center_to_all_residue_mean_A=float(np.linalg.norm(center-pos.mean(0))),
                        CPU_center_reconstruction_delta_A=float(np.linalg.norm((weight[:,None]*pos).sum(0)-center)))
                    lookup={s:i for i,s in enumerate(cap['res_ids'])};truth=np.zeros(len(pos),dtype=bool)
                    chain_truth={}
                    for chain,q in g['chains'].items():
                        mask=np.zeros(len(pos),dtype=bool)
                        for ident in q['neighborhood_residue_ids']['8.0']:mask[lookup[ident]]=True
                        truth|=mask;chain_truth[chain]=mask
                    f['GT8_weight_mass']=float(weight[truth].sum());f['per_chain_GT8_recall']={c:float(broad[mask].mean()) if mask.any() else None for c,mask in chain_truth.items()}
                    same=(m.get('pocket8_n')==int(truth.sum()))
                    f['CPU_8A_mask_count_matches_GPU_score']=same
                    if m.get('pocket8_n') is not None and not same:cpu_mask_differences.append(dict(UID=uid,id=item['id'],CPU_n=int(truth.sum()),GPU_n=m['pocket8_n']))
                    if same and f['Broad_recall'] is not None and f['Broad_recall']>=.8 and any(mask.sum()>=3 and f['per_chain_GT8_recall'][c]<.5 for c,mask in chain_truth.items() if mask.any()):
                        f['patterns'].append('OVERALL_RECALL_HIDES_REFERENCE_CHAIN_MISS')
                    if f['GT8_weight_mass']<.3 and f['weight_effective_residues']>.5*len(pos) and f['center_to_all_residue_mean_A']<1:
                        f['patterns'].append('FLAT_BACKGROUND_GLOBAL_MEAN_PATTERN')
                    if uid in risks:
                        risk=risks[uid];evidence=risk.get('exact_observed_sequence_evidence') or risk['near95_common_column_evidence']
                        mode_centers=[np.array(evidence['target_center'])];alternatives=[]
                        exact='exact_observed_sequence_evidence' in risk
                        chain_idx={c:np.array([i for i,s in enumerate(cap['res_ids']) if s.split(':',1)[0]==c]) for c in g['chains']}
                        for alt in evidence['symmetry_alternatives']:
                            if not alt.get('risk_under_main_criteria'):continue
                            ac=np.array(alt['alternative_center']);mode_centers.append(ac)
                            z=dict(alternative_center=ac.tolist(),separation_A=alt['target_alternative_separation_A'],
                                alternative_distance_A=float(np.linalg.norm(center-ac)),mass_status='NEAR_SEQUENCE_MASK_NOT_CERTIFIED',split_mass_pattern=None)
                            if exact and same:
                                perm=np.arange(len(pos))
                                for c,d in alt['apo_chain_permutation'].items():
                                    if len(chain_idx[c])!=len(chain_idx[d]):raise ValueError('EXACT_CHAIN_PERMUTATION_LENGTH')
                                    perm[chain_idx[c]]=chain_idx[d]
                                other=np.zeros_like(truth);other[perm[np.where(truth)[0]]]=True
                                mt=float(weight[truth&~other].sum());ma=float(weight[other&~truth].sum());mu=float(weight[truth|other].sum())
                                z.update(mass_status='EXACT_OBSERVED_SEQUENCE_MASK_MEASURED',target_exclusive_mass=mt,alternative_exclusive_mass=ma,union_mass=mu,
                                    split_mass_pattern=bool(mt>=.15 and ma>=.15 and mu>=.5 and z['separation_A']>=12))
                            alternatives.append(z)
                        nearest=min(float(np.linalg.norm(center-c)) for c in mode_centers)
                        between=bool(nearest>6 and any(z['split_mass_pattern'] for z in alternatives))
                        alt_selected=bool(f['heavy_center_error_A'] is not None and f['heavy_center_error_A']>6 and any(z['alternative_distance_A']<=3 for z in alternatives))
                        if between:f['patterns'].append('SPLIT_SITE_WEIGHT_AND_BETWEEN_KNOWN_MODES')
                        if alt_selected:f['patterns'].append('NEAR_SYMMETRIC_ALTERNATIVE_NOT_SPECIFIED_INSTANCE')
                        mode_rows.append(dict(UID=uid,id=item['id'],mapping_alert=item['mapping_alert'],additional_fit100_exposure=item['additional_fit100_exposure'],
                            exact_observed_sequence=exact,nearest_known_mode_A=nearest,between_pattern=between,alternative_selected_pattern=alt_selected,alternatives=alternatives))
                except Exception as error:
                    capture_gaps.append(dict(UID=uid,id=item['id'],error=type(error).__name__+':'+str(error)))
                    f['capture_analysis_gap']=type(error).__name__+':'+str(error)
            features.append(f)
            if len(features)%250==0:print('ANALYZED',len(features),4246,flush=True)
        all_summary=summary(features)
        groups={}
        dimensions=['additional_fit100_exposure','mapping_alert','symmetry_risk','conservative_reference_subset','sequence_composition','pocket_geography','family_origin']
        for key in dimensions:groups[key]={str(value):summary([r for r in features if r[key]==value]) for value in sorted({r[key] for r in features},key=str)}
        groups['chain_number']={name:summary([r for r in features if (r['actual_chain_n']==2 if name=='two' else r['actual_chain_n']>2)]) for name in ('two','threeplus')}
        groups['protein_size']={name:summary([r for r in features if low<r['n_res']<=high]) for name,low,high in [('le250',0,250),('251to600',250,600),('601to1200',600,1200),('gt1200',1200,math.inf)]}
        groups['ligand_size']={name:summary([r for r in features if low<r['ligand_heavy_atoms']<=high]) for name,low,high in [('le20',0,20),('21to40',20,40),('41to80',40,80),('gt80',80,math.inf)]}
        with (a.output/'per_case.jsonl').open('x') as f:
            for r in features:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        save(a.output/'groups.json',groups);save(a.output/'summary.json',all_summary);save(a.output/'mode_patterns.json',mode_rows)
        save(a.output/'capture_analysis_gaps.json',capture_gaps);save(a.output/'CPU_GPU_reference_mask_count_differences.json',cpu_mask_differences)
        # Original318353 historical256 matching, never a new baseline run.
        prior={r['UID']:r for p in (a.fit_root/'baseline_parent_256/results').glob('*.json') if (r:=json.loads(p.read_text()))}
        comparison=[]
        for f in features:
            if f['UID'] not in prior or f['training_center_error_A'] is None:continue
            old=prior[f['UID']];of=nested(old,'metrics','fit')
            if not of or of.get('train_GT8_residues')!=nested(records[f['UID']],'metrics','fit','train_GT8_residues'):continue
            oldcap=torch.load(a.fit_root/'baseline_parent_256/predictions'/f'{old["index"]:04d}.pt',map_location='cpu',mmap=True,weights_only=False)
            newcap=torch.load(a.run/'predictions'/f'{f["index"]:04d}.pt',map_location='cpu',mmap=True,weights_only=False)
            if oldcap['res_ids']!=newcap['res_ids'] or not torch.equal(oldcap['res_positions'],newcap['res_positions']):continue
            comparison.append(dict(UID=f['UID'],id=f['id'],additional_fit100_exposure=f['additional_fit100_exposure'],
                parent_center_A=of['center_target_error_A'],latest_center_A=f['training_center_error_A'],
                parent_Global_inrange_MAE_A=of['geometry']['global']['in_range_MAE_A'],latest_Global_inrange_MAE_A=f['Global_inrange_MAE_A'],
                parent_Broad_recall=nested(old,'metrics','broad8','recall'),latest_Broad_recall=f['Broad_recall']))
        save(a.output/'historical_parent256_matched.json',dict(scope='existing original318353 predictions on same input/UID/reference count; not a newly rerun controlled baseline or full4246 comparison',rows=comparison))
        tail=sorted((r for r in features if r['heavy_center_error_A'] is not None),key=lambda r:r['heavy_center_error_A'],reverse=True)
        table=['# 4,246多链逐例推理诊断','',
            '中心是GT8-apo中心误差，不是配体RMSD；6Å是描述风险分箱，不是去噪可恢复边界。模式可以重叠，不代表已证实原因。',
            'latest模型为J100256容量续训组件，29例额外拟合曝光与4217其他必须分开。','',
            '|样本|来源|链数|额外拟合100曝光|重原子GT8中心误差Å|Broad召回|预算归一召回|Global量程内MAEÅ|映射警报|结构风险|描述模式|',
            '|---|---|---:|---|---:|---:|---:|---:|---|---|---|']
        for r in tail+[r for r in features if r['heavy_center_error_A'] is None]:
            fmt=lambda x:'NA' if x is None else f'{x:.4f}'
            table.append(f'|{r["id"]}|{r["family_origin"]}|{r["actual_chain_n"]}|{r["additional_fit100_exposure"]}|{fmt(r["heavy_center_error_A"])}|{fmt(r["Broad_recall"])}|{fmt(r["Broad_budget_normalized_recall"])}|{fmt(r["Global_inrange_MAE_A"])}|{r["mapping_alert"]}|{r["symmetry_risk"]}|{"; ".join(r["patterns"])}|')
        with (a.output/'all_cases_ranked.md').open('x') as f:f.write('\n'.join(table)+'\n')
        mode_summary=dict(n_risk_with_captures=len(mode_rows),exact_sequence_cases=sum(r['exact_observed_sequence'] for r in mode_rows),
            exact_mass_cases=sum(any(z['mass_status']=='EXACT_OBSERVED_SEQUENCE_MASK_MEASURED' for z in r['alternatives']) for r in mode_rows),
            near_geometry_only_cases=sum(not r['exact_observed_sequence'] for r in mode_rows),
            split_between=sum(r['between_pattern'] for r in mode_rows),split_between_without_mapping_alert=sum(r['between_pattern'] and not r['mapping_alert'] for r in mode_rows),
            alternative_selected=sum(r['alternative_selected_pattern'] for r in mode_rows),
            warning='Near95 geometry does not certify exact masks/equivalence. No mass flag is imputed for unverified masks. These are descriptions, not proof all alternatives bind.')
        save(a.output/'mode_summary.json',mode_summary)
        if a.schema_gate_first4 and capture_gaps:raise ValueError('KNOWN4_CAPTURE_SCHEMA_GAPS:'+str(capture_gaps))
        save(a.output/'completion.json',dict(status='FOUR_KNOWN_CAPTURES_ANALYSIS_SCHEMA_PASS' if a.schema_gate_first4 else 'POSTHOC4246_CPU_ANALYSIS_COMPLETE',n=expected_n,capture_gaps=len(capture_gaps),CPU_GPU_mask_count_differences=len(cpu_mask_differences),
            historical_parent_matches=len(comparison),CPU_seconds=time.process_time()-start,wall_seconds=time.time()-wall,new_model_calls=0,optimizer_updates=0,GPUs=[],CUDA_initialized=torch.cuda.is_initialized()))
        print('SUMMARY',json.dumps(all_summary),flush=True);print('MODE_SUMMARY',json.dumps(mode_summary),flush=True)


if __name__=='__main__':main()
