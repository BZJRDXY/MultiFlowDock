"""Validate downloaded training receipts and render an offline review with no dependencies."""
import csv, hashlib, io, json, math, sys, zipfile
from pathlib import Path
from collections import defaultdict
from statistics import median
from c1stats import allocation,by_rollout,split,paired_anchors,probe_anchors,checked_probes,trajectory_stats,output_stats

ROOT=Path(__file__).resolve().parent
FIELDS='n grad_rms energy_share net net_rms rel relative_to_init from_zero alignment end moved frozen active start grad_norm recent_m_norm max_delta'.split()
MOTION='directness turn radial'.split()


def number(x):
    if x is None or x=='':return None
    x=float(x);assert math.isfinite(x)
    return int(x) if x.is_integer() else float(f'{x:.7g}')


def one_arm(arm,csvrows,raw,study,meta,drift):
    data={};intervals=[];sizes=[]
    for scope,file in [('module','modules'),('tensor','tensors')]:
        counts=defaultdict(int);by_name={}
        for r in csvrows(file):
            if r['arm']!=arm:continue
            end=int(r['step_end']);start=int(r['step_start']);counts[end]+=1
            name=r['name'];point=drift.get((scope,name,end),{})
            if scope=='module' and name=='all' and arm=='A':point=drift.get((scope,'shared',end),{})
            if int(point.get('step_start',start))!=start:point={}
            values=[number(r.get(k)) for k in FIELDS]+[number(point.get(arm+'_'+k)) for k in MOTION]
            values.extend(number(point.get(k)) for k in ('step_cos','total_cos','separation'))
            by_name.setdefault(name,[]).append(values)
            if r.get('requires_grad')=='False':assert float(r['net'])==float(r['grad_norm'])==0
        assert len(set(counts.values()))==1 and list(counts)[-1]==meta['n']
        if scope=='tensor':assert len(by_name)=={'A':798,'B':843}[arm]
        data[scope]=by_name;sizes.append(sum(counts.values()))
    rows=raw(f'{arm}/steps');assert all(s['step']==i and s['seen']==6*i for i,s in enumerate(rows,1))
    assert len(rows)==meta['n']
    for rec in meta['digests'][arm]:
        a,b=rec['step_start'],rec['step_end'];intervals.append([a,b]);assert rec['coverage']
        assert sum(s['step']>a and s['step']<=b for s in rows)==b-a
    assert all(len(v)==len(intervals) for scope in ('module','tensor') for v in data[scope].values())
    for j in range(len(intervals)):
        assert math.isclose(sum(data['module'][k][j][2] for k in ['inputs','backbone','heads']+(['joint'] if arm=='B' else [])),1,abs_tol=5.e-6)
    blocks=[]
    for i,q in enumerate(study['blocks']):
        part=meta['parts'][arm][i];t=part['total'];r=q['measured'];assert q['end']==30*(i+1)
        assert math.isclose(t['actual']/t['null_response'],q['relative']['weighted_ratio'],rel_tol=1.e-5)
        batch=rows[i*30:i*30+30]
        blocks.append(dict(step=q['end'],loss=sum(s['total'] for s in batch)/30,clean=r['terms']['clean'],
            clip=r['clipped'],pre=median(s['preclip'] for s in batch),peak=max(s['preclip'] for s in batch),
            adj=q['grad']['joint'],heads=q['grad']['heads'],rest=q['grad']['rest'],weighted=q['weighted'],
            relative=t['actual']/t['null_response'],gain=t['aligned']/t['null_response'],power=(t['power']/t['null_response'])**.5,
            end=r['activated'].get('end',0),request=q['proposal']['request'] if q['proposal'] else None))
    data.update(intervals=intervals,sizes=sizes,blocks=blocks,anchor=study['anchor']['all'],observed=meta['observed'][arm],
         steps=[[s['step'],s['total'],s['preclip'],s['delta']] for s in rows],quartiles=[])
    data['direct']={k+'_head':[number(s['heads'][k]) for s in rows] for k in rows[0]['heads']}
    data['direct'].update({'joint.'+k:[number(s['branch'][k]) for s in rows] for k in rows[0]['branch']})
    data['has_end']=[bool(s['den']['end']) for s in rows]
    cross=output_stats(list(csvrows(arm+'/axes')),rows)
    data['cross']={k:v['axis_scale'] for k,v in {'all':cross['total'],**cross['quarters']}.items()}
    if arm=='B':
        proposals=[dict(**p,s=r['step']) for r in rows for u in r['rows'] if u['axes'] for p in u['proposals']]
        data['allocation']=split(proposals,lambda x:(x['s']-1)//150+1,allocation)
    for q in study['quarter']:
        data['quartiles'].append({k:q[k] for k in ('start','end','relative','axis','scale','stage','weighted')})
    return data


def build(file):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        def raw(name):return json.loads(z.read(name+'.json'))
        def csvrows(name):return csv.DictReader(io.TextIOWrapper(z.open(name+'.csv'),encoding='utf-8-sig'))
        meta=raw('meta');stats=raw('analysis');n=meta['n'];assert n==stats['n']
        drift={(x['scope'],x['name'],int(x['step_end'])):x for x in csvrows('motion')}
        checks=list(csvrows('crosschecks'));gap=max(float(x['abs_error']) for x in checks);assert gap<.001
        result=dict(n=n,ready=meta['complete'],file=file.name,sha=hashlib.sha256(file.read_bytes()).hexdigest(),
            teacher=meta['teacher'],schedule=meta['full_schedule'],gap=gap,checks=len(checks),
            fields=FIELDS+MOTION+['step_cos','total_cos','separation'])
        for a in 'AB':result[a]=one_arm(a,csvrows,raw,stats['stats'][a],meta,drift)
        result['probes']=[]
        result['center_pairs']=paired_anchors(list(csvrows('A/anchors')),list(csvrows('B/anchors')))
        probes=checked_probes(raw('probe'),csvrows('teacher_axes'))
        result['center_probe']=probe_anchors(probes)
        for x in probes:
            for kind,r in x['results'].items():
                y=lambda data:r[data]['terms']['response']/r['null_response']
                result['probes'].append(dict(point=x['point'],case=x['case'],k=x['k'],kind=kind,base=y('base'),corrected=y('corrected'),
                    before=r['base']['terms'],after=r['corrected']['terms'],price=sum(i['cost'] for i in r['proposal'])/3,
                    low=sum(i['low'] for i in r['proposal'])/3,high=sum(i['high'] for i in r['proposal'])/3,
                    order=r['order'],gram=r['gram'],check=r['relative_error']))
        if meta['complete']:
            assert n==600 and raw('gpu_done')['count']==120
            result['report']=raw('report');result['pairs']=raw('pairs')
            result['paths']=trajectory_stats(z,raw)
            result['rollout']=by_rollout(raw('B/scores'))['stage']
            result['scores']={a:[{k:r.get(k) for k in ('i','seed','index','pose','position','pb','joint','joint50','recall','f1','ca','pp','gap','fail_pb')} for r in raw(a+'/scores')] for a in ('A','B','B0')}
            for a,rs in result['scores'].items():
                assert len(rs)==60 and len({(x['i'],x['seed']) for x in rs})==60
                for k in ('pb','position','joint','joint50'):
                    assert sum(r[k] is True for r in rs)==result['report']['panel']['ALL'][a][k]
        return result


def render(src):
    r=build(src);body=(ROOT/'diagnostic.html.in').read_text(encoding='utf-8')
    payload=json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    assert body.count('__C1_DATA__')==1
    dst=ROOT/('训练诊断.html' if r['ready'] else f'训练诊断_{r["n"]:03d}.html')
    dst.write_text(body.replace('__C1_DATA__',payload),encoding='utf-8')
    print(dst,dst.stat().st_size,r['n'],r['checks'],r['gap'],r['A']['sizes'],r['B']['sizes'],len(r['probes']))


if __name__=='__main__':render(ROOT/sys.argv[1])
