"""Twelve paired requests with official subresults, missing values and costs."""
from pathlib import Path
import csv
import json
import math
import time

R=Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016')
S=R/'shortcheck4_20261016_2124'
NAMES=['1ecv_00','1ela_02','1ebw_00','1ewj_02']
METHODS=['OpenMM','RosettaLigand','HADDOCK3']


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False,default=str)+'\n')


def native_summary(case):
    result={}
    pb=read(case/'PB.json');checks=pb.get('checks',{})
    result.update(PB_status=pb.get('status','NA'),PB_failed_checks=[k for k,v in checks.items() if v is False],
                  PB_NA_checks=[k for k,v in checks.items() if v is None],PB_pass_checks=sum(v is True for v in checks.values()))
    plif=read(case/'PLIF.json')
    result.update(PLIF_status=plif.get('status','NA'),PLIF_error=plif.get('error'),PLIF_count_recall=plif.get('count_recall'),
                  PLIF_native_count=plif.get('native_count'),PLIF_predicted_count=plif.get('predicted_count'))
    adapter=read(case/'OST_connectivity.json')
    ost=adapter if adapter.get('status')=='MEASURED' else read(case/'OST.json');score=ost.get('score_matrix');state=ost.get('state_matrix')
    result.update(OST_status=ost.get('status','NA'),OST_lddt_pli=score[0][0] if score and state==[[0]] else None,
                  OST_state=state,OST_coverage=ost.get('coverage_matrix'),OST_error=ost.get('error'),
                  OST_model_cleanup=ost.get('model_cleanup_log'),OST_target_cleanup=ost.get('target_cleanup_log'),OST_input_adapter=ost.get('input_adapter'))
    geometry=read(case/('cctbx_full_chiral_parse_fixed.json' if (case/'cctbx_full_chiral_parse_fixed.json').exists() else 'cctbx_full.json'))
    for name,value in geometry.items():
        if isinstance(value,dict):
            result[name+'_status']='NA' if value.get('status')=='NA' else 'MEASURED'
            result[name+'_summary']=value.get('summary_results')
            result[name+'_error']=value.get('error')
            if name=='bond_angle':
                for child in ['mp_bonds','mp_angles']:
                    result[child+'_summary']=value.get(child,{}).get('summary_results')
    return result


def outliers(case):
    result={}
    full=read(case/('cctbx_full_chiral_parse_fixed.json' if (case/'cctbx_full_chiral_parse_fixed.json').exists() else 'cctbx_full.json'))
    def visit(name,node):
        if not isinstance(node,dict):return
        if node.get('status')=='NA':return
        if 'flat_results' in node:
            ids=[]
            for row in node['flat_results']:
                if row.get('outlier') is False:continue
                if 'atoms_name' in row:
                    names=row['atoms_name'];n=len(names)
                    atoms=[tuple(str(row.get('atoms_'+field,['']*n)[i]).strip() for field in ['chain_id','resseq','icode','altloc','name']) for i in range(n)]
                    atom_id=min(tuple(atoms),tuple(reversed(atoms)))
                elif 'target_chain_id' in row:
                    first=tuple(str(row.get(field,'')).strip() for field in ['chain_id','resseq','icode','altloc','name'])
                    second=tuple(str(row.get('target_'+field,'')).strip() for field in ['chain_id','resseq','icode','altloc','name'])
                    atom_id=tuple(sorted([first,second]))
                elif any(k in row for k in ['src_atom_id','source_atom_id','target_atom_id']):
                    atom_id=tuple(sorted(str(v).strip() for k,v in row.items() if k.endswith('atom_id')))
                elif 'chain_id' in row:
                    atom_id=tuple(str(row.get(k,'')).strip() for k in ['chain_id','resseq','icode','altloc','resname','prev_resseq','prev_icode'])
                else:
                    # Unknown official schema: do not use scores/xyz as an ID.
                    continue
                ids.append(json.dumps(atom_id,separators=(',',':')))
            result[name]=set(ids)
        for key,value in node.items():
            if isinstance(value,dict) and key not in ['summary_results','hierarchical_results']:
                visit(name+'/'+key,value)
    for name,node in full.items():visit(name,node)
    return result


def changes(before,after):
    a=outliers(before);b=outliers(after);result={}
    for key in a.keys()&b.keys():
        result[key]=dict(before=len(a[key]),after=len(b[key]),new_ids=sorted(b[key]-a[key]),
                         resolved_ids=sorted(a[key]-b[key]),persistent_ids=sorted(a[key]&b[key]))
    return result


if __name__=='__main__':
    rows=[];systems={};costs=[]
    for name in NAMES:
        folder=S/'evaluation'/name;coordinate=read(folder/'coordinates.json')
        by={v['stage']:v for v in coordinate.get('records',[])}
        system={stage:dict(values,community=native_summary(folder/stage)) for stage,values in by.items()}
        systems[name]=dict(coordinates=coordinate,stages=system)
        for method in METHODS:
            attempts=[]
            for label in [method,method+'_retry1']:
                path=S/'results'/name/label
                if (path/'result.json').exists():attempts.append(dict(label=label,**read(path/'result.json')))
            selected=next((v for v in reversed(attempts) if v.get('status') in ['OPTIMIZED','OPTIMIZED_PARTIAL_PROTEIN']),attempts[-1] if attempts else {})
            row=dict(name=name,method=method,status=selected.get('status','NOT_RUN'),error=selected.get('error'),attempts=len(attempts),
                     identity_status='COMPLETE' if selected.get('status')=='OPTIMIZED' else ('PARTIAL_PROTEIN' if selected.get('status')=='OPTIMIZED_PARTIAL_PROTEIN' else 'NO_OPTIMIZED_OUTPUT'))
            for key in ['prepare_seconds','parameterization_seconds','optimization_seconds','total_seconds']:
                row[key]=selected.get('timings',{}).get(key)
            row['first_attempt_status']=attempts[0].get('status') if attempts else None
            row['first_attempt_total_seconds']=attempts[0].get('timings',{}).get('total_seconds') if attempts else None
            row['all_attempts']=attempts
            retry_log=S/'logs'/(name+'_'+method+'_retry1.log')
            intermediate=None
            if retry_log.exists():
                for line in retry_log.read_text().splitlines():
                    if line.startswith('{'):
                        try:intermediate=json.loads(line)
                        except ValueError:pass
            extra_guard=intermediate if intermediate and intermediate.get('error')=='AssertionError:CNS_RESIDUE_DECLARATION_NOT_UNIQUE' else None
            row['retained_retry_preparation_failure']=extra_guard
            parameter_values=[a.get('timings',{})['parameterization_seconds'] for a in attempts if 'parameterization_seconds' in a.get('timings',{})]
            if extra_guard and 'parameterization_seconds' in extra_guard.get('timings',{}):parameter_values.append(extra_guard['timings']['parameterization_seconds'])
            row['cold_parameterization_total_seconds']=sum(parameter_values) if parameter_values else None
            known_wall=0.;lower_bound=False
            for a in attempts:
                times=a.get('timings',{})
                if 'total_seconds' in times:known_wall+=times['total_seconds']
                else:
                    known_wall+=sum(v for k,v in times.items() if k.endswith('_timeout_seconds'))
                    lower_bound=True
            if extra_guard:known_wall+=extra_guard.get('timings',{}).get('total_seconds',0.)
            row['all_attempts_known_wall_seconds']=known_wall
            row['known_wall_is_lower_bound']=lower_bound
            for stage,prefix in [('apo','apo'),('raw','raw'),(method+'_prepared','prep'),(method+'_optimized','opt')]:
                values=by.get(stage,{})
                for k,v in values.items():
                    if k!='stage':row[prefix+'_'+k]=v
                if values:
                    for k,v in native_summary(folder/stage).items():row[prefix+'_'+k]=v
            raw=by.get('raw',{});opt=by.get(method+'_optimized',{});prep=by.get(method+'_prepared',{})
            if raw.get('pose_under2') is not None and opt.get('pose_under2') is not None:
                row['pose_conversion']={(True,True):'retained',(False,True):'rescued',(True,False):'regressed',(False,False):'remained_failed'}[(raw['pose_under2'],opt['pose_under2'])]
            else:row['pose_conversion']='NA_NO_EVALUABLE_OPTIMIZED_POSE'
            for metric in ['bb_R5_rmsd_a','chi_R5_residue_macro_mae_deg','sidechain_R5_symmetry_residue_macro_rmsd_a']:
                for label,a,b in [('raw_to_opt',raw,opt),('prep_to_opt',prep,opt),('apo_to_opt',by.get('apo',{}),opt)]:
                    row[label+'_improvement_'+metric]=a[metric]-b[metric] if a.get(metric) is not None and b.get(metric) is not None else None
            row['outliers_vs_raw']=changes(folder/'raw',folder/(method+'_optimized'))
            row['outliers_vs_apo']=changes(folder/'apo',folder/(method+'_optimized'))
            row['outliers_prep_to_opt']=changes(folder/(method+'_prepared'),folder/(method+'_optimized'))
            rows.append(row)
    summary=dict(requests=12,systems=4,rows=rows,system_details=systems,
                 evidence_scope='diagnostic-selected trained-exposed known-site8 step50800; native protocols differ; no superiority/generalization/teacher-transfer claim',
                 uniform_singlepoint_energy='NA: a shared complete chemical system/parameters/H-only protocol across all native outputs was not established; no new energy project in this bounded check',
                 CPU_limit_core_hours=16,CPU_accounting='success receipts include different self/children scopes; timeout CPU and early context/preparation splits incomplete; no false exact aggregate',
                 finished_unix=time.time())
    dump(S/'evaluation/paired_summary.json',summary)
    scalar_rows=[]
    for row in rows:
        scalar_rows.append({k:json.dumps(v,separators=(',',':'),ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    columns=['name','method','status','identity_status','pose_conversion']+sorted(set().union(*(r.keys() for r in scalar_rows))-{'name','method','status','identity_status','pose_conversion'})
    with (S/'evaluation/paired12.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(scalar_rows)
    print('PAIRED_REQUESTS',len(rows),flush=True)
