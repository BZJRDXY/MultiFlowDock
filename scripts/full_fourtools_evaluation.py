"""Evaluation-only pipeline for terminal refinements; references never condition tools."""
from pathlib import Path
import json
import os
import resource
import sys
import time
import traceback

RL=Path('/data/exp/users/wuzheyu/outputs/evaluations/rl_fixed40_AB_20261023_100000')
MODEL_DIRS={'M0':RL/'evaluation_windows/M0','A20':RL/'evaluation_windows/window_020/A','B20':RL/'evaluation_windows/window_020/B'}
COMMUNITY=Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016/software/community_eval')
TOOLS=Path('/data/exp/users/wuzheyu/outputs/evaluations/terminal_community_full_20261019_170225/source/scripts/terminal_community_tools.py')


def dump(p,v):
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False,default=str));q.replace(p)


def run(root,jid):
    import numpy as np
    import torch
    from rdkit import Chem
    from joint_postprocess_guard import run_bounded
    task=root/'tasks'/str(jid);done_path=Path(os.environ.get('FOURTOOLS_DONE_RECEIPT',str(task/'done.json')));done=json.loads(done_path.read_text());job=done['job'];name=job['candidate'];source=root/'inputs'/name;meta=json.loads((source/'input.json').read_text());info=json.loads((source/'source_reference.json').read_text());out=Path(os.environ.get('FOURTOOLS_EVALUATION_DIR',str(task/'evaluation')));out.mkdir(exist_ok=True)
    if not done_path.resolve().is_relative_to(task.resolve()) or not out.resolve().is_relative_to(task.resolve()):raise ValueError('ATTEMPT_EVALUATION_PATH_OUTSIDE_TASK')
    original_result=json.loads(Path(done['result']).read_text()) if done.get('result') else {};toolout=Path(done['output'])
    sys.path[:0]=[str(MODEL_DIRS[job['model']]),str(MODEL_DIRS[job['model']]/'source'),str(MODEL_DIRS[job['model']]/'source/scripts')]
    from reward_qualification_measurements import Measurements,native_events
    from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
    torch.set_num_threads(1)
    ctx=torch.load(info['context_evaluation_only'],map_location='cpu',weights_only=False);measure=Measurements(ctx);raw=np.load(source/'raw_arrays.npz');mol=Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0]
    rawfolder=Path(info['Raw_measurement']).parent;ref=Path(ctx['reference_path'])/'holo';rows=[];native_processes=[]
    # Existing Raw whole-candidate metrics remain source-owned and read-only.
    raw_recovery=measure.recovery(raw['protein'],raw['ligand']);apo=measure.recovery(ctx['x']['prot_atom_pos_apo'],raw['ligand'])
    for stage in ['prepared','optimized']:
        array=toolout/(stage+'_arrays.npz')
        if not array.exists():rows.append(dict(stage=stage,status='NA',reason='stage not independently exported; Raw copy not substituted'));continue
        z=np.load(array);p=z['protein'];l=z['ligand'];valid=np.isfinite(p).all(-1)
        if len(p)!=len(meta['atom_keys']) or len(l)!=mol.GetNumAtoms() or not valid.all():
            observed=None
            if len(p)==len(meta['atom_keys']) and len(l)==mol.GetNumAtoms() and valid[ctx['core']].all():
                try:observed=measure.recovery(p,l)
                except Exception:pass
            rows.append(dict(stage=stage,status='PARTIAL_ORIGINAL_ATOM_COVERAGE',protein_required=len(meta['atom_keys']),protein_observed=int(valid.sum()),missing_keys=[k for k,v in zip(meta['atom_keys'],valid) if not v],observed_recovery=observed,eligible_complete_complex_success=False));continue
        case=out/stage;case.mkdir(exist_ok=True);lookup={tuple(k):i for i,k in enumerate(meta['atom_keys'])};lines=[]
        for line in (source/'raw_protein.pdb').read_text().splitlines():
            if not line.startswith(('ATOM  ','HETATM')):continue
            key=(line[21].strip(),int(line[22:26]),line[26].strip(),line[12:16].strip());i=lookup[key];lines.append(line[:30]+''.join('%8.3f'%v for v in p[i])+line[54:])
        (case/'protein.pdb').write_text('\n'.join(lines)+'\nTER\nEND\n')
        new=Chem.Mol(mol);cf=Chem.Conformer(len(l))
        for i,xyz in enumerate(l):cf.SetAtomPosition(i,[float(v) for v in xyz])
        new.RemoveAllConformers();new.AddConformer(cf)
        with Chem.SDWriter(str(case/'ligand.sdf')) as f:f.write(new)
        scope=json.loads((rawfolder/'scope.json').read_text());scope['coordinates']='refined original-heavy evaluation copy, no fill; native added atoms remain separate in physical tool output';dump(case/'scope.json',scope)
        recovery=measure.recovery(p,l)
        pp=torch.as_tensor(p).float();rot,_=_proper_kabsch(pp[ctx['core']],ctx['p'][ctx['core']]);pf=(pp-pp[ctx['core']].mean(0))@rot.T+ctx['p'][ctx['core']].mean(0)
        sc=[]
        for rid,ids in measure.sidechain.items():
            choices=[ids]
            for group in measure.swaps:
                perm={i:i for i in ids}
                for a,b in group:
                    if a in perm and b in perm:perm[a]=b;perm[b]=a
                choices.append([perm[i] for i in ids])
            sc.append(min(float((pf[ids]-ctx['p'][other]).square().sum(-1).mean().sqrt()) for other in choices))
        prot=torch.as_tensor(raw['protein']).float();rot,_=_proper_kabsch(pp[ctx['core']],prot[ctx['core']]);registered=(pp-pp[ctx['core']].mean(0))@rot.T+prot[ctx['core']].mean(0);delta=(registered-prot).norm(dim=-1);bb=torch.tensor([k[3] in ['N','CA','C','O'] for k in meta['atom_keys']]);outside=torch.tensor([int(i) not in set(meta['buffer_residues']) for i in measure.ri])
        row=dict(stage=stage,status='MEASURED_COORDINATES',case=str(case),recovery=recovery,SC_R5_A=sum(sc)/len(sc) if sc else None,apo_recovery=apo,bb_improvement_vs_apo_a=apo['BB_R5_A']-recovery['BB_R5_A'],chi_improvement_vs_apo_deg=apo['chi_R5_resmacro_deg']-recovery['chi_R5_resmacro_deg'],registered_whole_BB_motion_A=float(delta[bb].square().mean().sqrt()),registered_outside_predicted_region_max_A=float(delta[outside].max()) if outside.any() else None,complete_original_heavy=True,eligible_complete_complex_success=original_result.get('status')=='OPTIMIZED' if stage=='optimized' else True)
        dump(case/'coordinates.json',row)
        for mode,exe in [('PB',COMMUNITY.parent/'mm/bin/python'),('CCTBX',COMMUNITY/'molprobity/bin/python'),('PLIF',COMMUNITY/'plif203/bin/python')]:
            if not (case/(mode+'.json')).exists():
                receipt=run_bounded([exe,TOOLS,mode,case,ref],case,case/(mode+'_launcher.log'),timeout=120,limit=8*2**20);native_processes.append(dict(stage=stage,mode=mode,process=receipt))
            data=json.loads((case/(mode+'.json')).read_text()) if (case/(mode+'.json')).exists() else dict(status='NA',reason='native process returned without required output')
            row[mode]=data if mode!='CCTBX' else {k:v for k,v in data.items() if k!='results'}
        changes={}
        for key,reference in [('Raw',rawfolder),('apo',Path(ctx['reference_path'])/'apo')]:
            try:
                current=native_events(case);previous=native_events(reference);dd={}
                for kind in set(current)|set(previous):
                    if kind not in current or kind not in previous:dd[kind]=dict(status='NA',reason='missing native category, not zero');continue
                    a,b=set(current[kind]),set(previous[kind]);dd[kind]=dict(current=len(a),before=len(b),new=len(a-b),persistent=len(a&b),repaired=len(b-a))
                changes[key]=dd
            except Exception as ex:changes[key]=dict(status='NA',reason=repr(ex))
        row['native_changes']=changes;rows.append(row)
    result=dict(status='EVALUATION_ATTEMPTS_COMPLETE',job=job,method_status=done['status'],Raw_recovery=raw_recovery,Raw_measurement=info['Raw_measurement'],stages=rows,source_reference_evaluation_only=info,native_processes=native_processes,original_path_unchanged=True,unix=time.time())
    receipt=Path(os.environ.get('FOURTOOLS_EVALUATION_RECEIPT',str(task/'evaluation_done.json')))
    if not receipt.resolve().is_relative_to(task.resolve()):raise ValueError('ATTEMPT_EVALUATION_RECEIPT_OUTSIDE_TASK')
    dump(receipt,result)


if __name__=='__main__':
    begin=time.time();u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN);root=Path(sys.argv[1]);jid=int(sys.argv[2]);out=Path(os.environ['FOURTOOLS_ATTEMPT_DIR']);sys.path.insert(0,str(Path(__file__).parent));os.sched_setaffinity(0,{int(v) for v in os.environ['FOURTOOLS_CPUS'].split(',')})
    try:
        run(root,jid)
    except Exception as ex:
        (out/'traceback.log').write_text(traceback.format_exc());dump(Path(os.environ.get('FOURTOOLS_EVALUATION_RECEIPT',str(root/'tasks'/str(jid)/'evaluation_done.json'))),dict(status='EVALUATION_TECHNICAL_FAILURE',error=repr(ex),no_NA_zero_fill=True,unix=time.time()))
    finally:
        # Only a final terminal-evaluation worker can publish the aggregate.
        # Also covers a final technical failure, without inventing its metrics.
        try:
            from summarize_full_fourtools import try_finalize
            if not os.environ.get('FOURTOOLS_DONE_RECEIPT'):try_finalize(root)
        except Exception as ex:
            dump(root/'final_aggregation_failure.json',dict(error=repr(ex),traceback=traceback.format_exc(),saved_method_and_evaluation_outputs_unchanged=True,unix=time.time()))
        uu=resource.getrusage(resource.RUSAGE_SELF);cc=resource.getrusage(resource.RUSAGE_CHILDREN);dump(out/'worker_resource.json',dict(CPU_seconds=uu.ru_utime+uu.ru_stime-u.ru_utime-u.ru_stime+cc.ru_utime+cc.ru_stime-c.ru_utime-c.ru_stime,wall_seconds=time.time()-begin,maxrss_kib=max(uu.ru_maxrss,cc.ru_maxrss),unix=time.time()))
