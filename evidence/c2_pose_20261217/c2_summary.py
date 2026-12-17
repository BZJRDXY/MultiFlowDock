"""Reduce locked C2 receipts. No model pre/post-processing or candidate selection."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import json, math, os, sys
from c2_common import OUT, DEST, HERE, db, CASES, read, sha, frozen
from c2_freeze import contract
from dsal_io import PARENT_MODEL


def metric(vals):
    v=sorted(z for z in vals if z is not None)
    assert all(math.isfinite(t) for t in v)
    if not v:return dict(n=0)
    return dict(n=len(v),mean=mean(v),median=median(v),p95=v[math.ceil(.95*len(v))-1],max=v[-1],min=v[0])


def stage(k):return 'early' if k<5 else 'middle' if k<14 else 'late' if k<19 else 'last'


def training_block(logs):
    rows=[x for r in logs for x in r['rows']]
    def losses(data):
        vals={k:mean(x[k] for x in data) for k in ('total','clean','turn','end','chain')}
        return dict(n=len(data),terms=vals,heads=dict(zip(db.TERMS,map(mean,zip(*(x['heads'] for x in data))))))
    def split(name):
        groups=defaultdict(list)
        for x in rows:groups[name(x)].append(x)
        return {k:losses(v) for k,v in groups.items()}
    grad=defaultdict(float)
    for row in logs:
        for key,val in row['rotation_postclip'].items():grad[key]+=val**2
    def energy(data):return {k:v/sum(data.values()) for k,v in data.items()}
    return dict(start=logs[0]['step'],end=logs[-1]['step'],seconds=sum(t['seconds'] for t in logs),
                preclip=metric(t['preclip'] for t in logs),clipped=sum(t['preclip']>1 for t in logs),
                preclip_heads={k:metric(t['heads_preclip'][k] for t in logs) for k in db.TERMS},
                rotation_share=energy(grad),loss=losses(rows),by_segment=split(lambda x:x['slot']['k']),
                by_stage=split(lambda x:stage(x['slot']['k'])),by_system=split(lambda x:CASES[x['i']]),
                by_source=split(lambda x:'old' if x['slot']['p']<18 else 'new'),
                end_updates=sum(t['end_count']>0 for t in logs),peak=max(t['peak'] for t in logs))


def training(root,complete=False):
    d=root/'fit';a=contract();logs=[];fixed=defaultdict(list)
    for j,f in enumerate(sorted((d/'steps').glob('*.json')),1):
        t=read(f);assert t['step']==int(f.stem)==j and t['optimizer']==385675+j and t['seen']==j*6
        assert t['epoch']==(j-1)//12+1 and [x['slot'] for x in t['rows']]==a['batches'][j-1]
        assert abs(mean(v['total'] for v in t['rows'])-t['loss'])<1.e-6
        for x in t['rows']:
            k=x['slot']['k'];p=x['slot']['p']
            assert all(x[n]==a['sources'][p][n] for n in ('i','seed','uid','build'))
            expected=x['clean']+.25*x['turn']+.5*(x['end']+.1*x['chain'])
            assert math.isclose(expected,x['total'],abs_tol=1e-5,rel_tol=1e-5)
            if k in (0,19):
                assert x['slot']['f']==0
                fixed[k,p].append(dict(step=j,epoch=t['epoch'],seed=x['seed'],i=x['i'],rot=x['heads'][1],
                                       **{term:x[term] for term in ('turn','clean','end','chain','total')}))
        logs.append(t)
    if not logs:return {}
    blocks=[training_block(logs[j:j+120]) for j in range(0,len(logs),120)]
    total=training_block(logs);same={}
    for k in (0,19):
        pairs=[(p,data[0],data[-1]) for (kk,p),data in sorted(fixed.items()) if kk==k and len(data)>1]
        def compare(pp):
            return {key:dict(n=len(pp),first=mean(l[key] for _,l,r in pp),last=mean(r[key] for _,l,r in pp),
                             better=sum(l[key]>r[key] for _,l,r in pp)) for key in ('rot','turn','clean','end','chain','total')}
        if pairs:
            groups={'old':[(p,l,r) for p,l,r in pairs if p<18],'new':[(p,l,r) for p,l,r in pairs if p>=18],
                    **{name:[(p,l,r) for p,l,r in pairs if l['i']==i] for i,name in CASES.items()}}
            same[k]=dict(all=compare(pairs),by_group={g:compare(z) for g,z in groups.items() if z})
    if complete:
        assert len(logs)==600 and len(fixed)==72 and all(len(v)==5 for v in fixed.values())
        assert read(d/'complete.json')['signature']['steps']==[386275]
        frozen(root/'fit_report.json',dict(total=total,blocks=blocks,same=same,
                  fixed={f'{k}_{p}':z for (k,p),z in fixed.items()},plan=sha(DEST/'full50.json')))
    print('fit',len(logs),'loss',round(total['loss']['terms']['total'],5),'clip',total['clipped'])
    for z in blocks:
        print(z['end'],{k:round(v,5) for k,v in z['loss']['terms'].items()},
              'rotation',round(z['loss']['heads']['lig_rotation'],5),'gain',round(z['rotation_share']['log_gain'],4))
    for k,data in same.items():print('same',k,data['all']['turn'])
    return total


def trace_stats(rows):
    result={}
    for k in range(21):
        node=[r['trace'][k] for r in rows]
        result[k]={key:metric(v[key] for v in node) for key in ('pose','center','shape')}
        result[k]['unexplained']=metric(math.sqrt(max(0,x['pose']**2-x['center']**2-x['shape']**2)) for x in node)
        result[k]['position']=sum(x['pose']<2 for x in node)
    return result


def turns(rows):
    def group(steps):
        return dict(n=len(steps),better=sum(t['improvement']>1e-5 for t in steps),
                    worse=sum(t['improvement']< -1e-5 for t in steps),
                    beats_reverse=sum(t['reverse']>t['actual']+1e-5 for t in steps),
                    gain=mean(t['improvement'] for t in steps),deg=mean(t['deg'] for t in steps))
    data=defaultdict(list)
    for r in rows:
        for k,t in enumerate(r['turn']['steps']):
            data['all'].append(t);data[stage(k)].append(t)
    return {k:group(v) for k,v in data.items()}


def aggregate(rows,full):
    n=len(rows);entered=[r for r in rows if min(v['pose'] for v in r['trace'])<2]
    out=dict(n=n,position=sum(r['pose']<2 for r in rows),gap=sum(r['orientation_gap'] for r in rows),
             center_ok=sum(r['center']<2 for r in rows),never=n-len(entered),lost_pose=sum(r['pose']>=2 for r in entered),
             trace=trace_stats(rows),turns=turns(rows),terminal_turn_gain=metric(r['turn']['improvement'] for r in rows),
             arc=metric(r['turn']['arc'] for r in rows),net=metric(r['turn']['net'] for r in rows),
             replay_rad=max(r['turn']['max_replay_rad'] for r in rows))
    if not full:return out
    assert all(not r['problems'] and r['pb'] is not None and r['joint'] is not None for r in rows)
    for key in ('pb','joint','joint50','joint100'):
        out[key]=sum(r[key] is True for r in rows);out[key+'_known']=sum(r[key] is not None for r in rows)
    out['failed_pb']=Counter(k for r in rows for k in r['fail_pb'])
    out['hits']=sum(sum(r['hits'].values()) for r in rows)
    out['folded']=sum(bool(r['fold']) for r in rows)
    out['path_folded']=sum(bool(r['path']['fold_any']) for r in rows)
    for key in ('pose','center','gap','r5','side','chi','fold','bond','pp','ca','pp_inner','ca_inner',
                'pp_severity','ca_severity','f1','recall','seconds'):
        out[key if key!='gap' else 'min_ratio']=metric(r[key] for r in rows)
    for kind in ('pp','ca'):
        for region in ('R5','boundary','outside'):
            out[kind+'_'+region]=metric((r[kind+'_severity']-r[kind+'_inner'] if region=='outside' else
                                         r[kind+'_zones'][region]) for r in rows)
    out['path']={k:metric(r['path'][k] for r in rows) for k in ('deep_per_20','joint_arc_integral','peak','ligand_roughness',
            'global_roughness','local_roughness','ligand_jump','residue_longest','residue_long10','res_recur','late','tail',
            'fold_any','replay','max_bond_error')}
    for k in ('per_step_deep','node_gap','fold_frames'):
        out['path'][k]=[mean(x) for x in zip(*(r['path'][k] for r in rows),strict=True)]
    return out


def pair(a,b):
    assert all(a[k]==b[k] for k in ('index','q0','uid','build','i','seed','tape','number'))
    changes={}
    for key in ('position','pb','joint','joint50','joint100'):
        changes[key]='NA' if None in (a[key],b[key]) else ('kept' if b[key] else 'lost') if a[key] else ('rescued' if b[key] else 'neither')
    for key in ('pose','center','gap','ca_inner','pp_inner','ca_severity','pp_severity','f1','recall','fold'):
        changes['d_'+key]=b[key]-a[key] if None not in (a[key],b[key]) else None
    for key in ('deep_per_20','joint_arc_integral','residue_longest','fold_any','late','tail'):
        changes['d_'+key]=b['path'][key]-a['path'][key]
    for kind in ('ca','pp'):
        left,right=[set(v[kind+'_new_ids']) for v in (a,b)]
        changes[kind+'_events']=dict(new=len(right-left),fixed=len(left-right),persistent=len(left&right))
    h,g=Counter(a['hits']),Counter(b['hits'])
    return dict(i=a['i'],pdb=CASES[a['i']],index=a['index'],seed=a['seed'],q0=a['q0'],uid=a['uid'],
                parent_gap=a['orientation_gap'],gap_resolved=a['orientation_gap'] and b['position'],
                hit_kept=sum((h&g).values()),hit_lost=sum((h-g).values()),hit_gain=sum((g-h).values()),
                new_fold=not a['fold'] and bool(b['fold']),new_path_fold=not a['path']['fold_any'] and bool(b['path']['fold_any']),
                d_turn=b['turn']['improvement']-a['turn']['improvement'],**changes)


def compare(pairs):
    out={k:Counter(r[k] for r in pairs) for k in ('position','pb','joint','joint50','joint100')}
    for k in ('gap_resolved','new_fold','new_path_fold','hit_kept','hit_lost','hit_gain'):
        out[k]=sum(r[k] for r in pairs)
    for k in pairs[0]:
        if k.startswith('d_'):
            v=[r[k] for r in pairs if r[k] is not None]
            out[k]=dict(**metric(v),lower=sum(x< -1e-5 for x in v),higher=sum(x>1e-5 for x in v))
    for key in ('ca_events','pp_events'):out[key]=sum((Counter(r[key]) for r in pairs),Counter())
    return out


def outcomes(root,full):
    ready=read(root/'scored.json') if full else read(root/'gate.json')
    models=ready['models'] if full else {'parent':PARENT_MODEL}
    assert models['parent']==PARENT_MODEL
    if 'tuned' in models:assert models['tuned']==read(root/'fit/complete.json')['signature']['model']
    assert ready['n']==60*len(models)
    ev=read(DEST/'k10.json');data={};totals={}
    for phase,h in models.items():
        rr=[]
        for j,t in enumerate(ev):
            r=read(root/('scores' if full else 'quick')/phase/f'{j:02d}.json')
            assert all(r[k]==v for k,v in t.items()) and r['index']==j and r['model']==h and r['arm']==phase
            assert r['sha']==read(root/phase/'cases'/f'{j:02d}.json')['sha']
            assert len(r['trace'])==21 and len(r['turn']['steps'])==20
            if full and phase=='parent':
                quick=read(root/'quick'/phase/f'{j:02d}.json')
                assert r['sha']==quick['sha'] and abs(r['pose']-quick['pose'])<1e-4
                assert r['orientation_gap']==quick['orientation_gap'] and r['position']==(quick['pose']<2)
            rr.append(r)
        data[phase]=rr
    for i,name in [(None,'ALL'),*CASES.items()]:
        panel={k:[r for r in v if i is None or r['i']==i] for k,v in data.items()}
        assert all(len(v)==(10 if i else 60) for v in panel.values())
        totals[name]={k:aggregate(rr,full) for k,rr in panel.items()}
        if 'tuned' in panel:
            pairs=[pair(a,b) for a,b in zip(panel['parent'],panel['tuned'],strict=True)]
            totals[name]['paired']=compare(pairs)
            if not i:frozen(root/'paired.json',pairs)
        print(name,[(k,v['position'],v['gap'],v.get('pb'),v.get('joint'),v.get('joint50'))
                    for k,v in totals[name].items() if k!='paired'])
    if 'tuned' in models:
        base,after=[totals['ALL'][k] for k in ('parent','tuned')];pp=totals['ALL']['paired']
        delta={n:totals[n]['tuned']['joint']-totals[n]['parent']['joint'] for n in CASES.values()}
        leaveout={n:sum(delta.values())-v for n,v in delta.items()}
        guard=dict(net=sum(delta.values())>0,not_one_case=min(leaveout.values())>0,
                   position=after['position']>=base['position'],hits=after['hits']>=base['hits'],
                   recall=after['recall']['mean']>=base['recall']['mean'],f1=after['f1']['mean']>=base['f1']['mean'],
                   angles=after['ca_inner']['mean']<=base['ca_inner']['mean'],
                   probe=after['pp_inner']['mean']<=base['pp_inner']['mean'],folds=not pp['new_fold'],
                   path_folds=not pp['new_path_fold'])
        print('gates',guard)
        totals['decision']=dict(checks=guard,net_by_case=delta,leave_one_out=leaveout,advance=all(guard.values()))
    frozen(root/('results.json' if full else 'parent_summary.json'),dict(panel=totals,models=models,code=sha(__file__)))


if __name__=='__main__':
    name,mode=sys.argv[1:];root=OUT/name
    assert name.startswith('job') and name[3:].isdigit() and not os.environ['CUDA_VISIBLE_DEVICES']
    assert mode in ('progress','quick','finish')
    assert sha(DEST/'k10.json')==contract()['evaluation']
    if mode=='progress':training(root)
    elif mode=='quick':outcomes(root,False)
    else:
        if read(root/'gate.json')['proceed']:training(root,True)
        outcomes(root,True)
