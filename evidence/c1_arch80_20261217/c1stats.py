"""Secondary summaries of a verified export; all computations are offline."""
import csv,io,json,math,sys,zipfile,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median,mean

ROOT=Path(__file__).resolve().parent
SCALE=(.10,math.radians(2),math.radians(5),.05,math.radians(1),math.radians(5))
def ratio(a,b):return a/b if b else None
AXES=('translation','rotation','torsion','frame_t','frame_r','chi')


def compare_centers(steps):
    aa,bb=steps
    assert len(aa)==len(bb)
    result={}
    for name in ('total',*AXES):
        delta=[y[name]-x[name] for x,y in zip(aa,bb)]
        result[name]=dict(n=len(aa),better=sum(x<0 for x in delta),worse=sum(x>0 for x in delta),
                          tied=sum(x==0 for x in delta),delta=ranges(delta),before=mean(x[name] for x in aa),after=mean(x[name] for x in bb))
    return result


def paired_anchors(aa,bb):
    assert len(aa)==len(bb);out={}
    for x,y in zip(aa,bb):
        assert all(x[k]==y[k] for k in ('p','k','cycle','pdb','step'))
    for cycle in ('0','1'):
        same=[[{k:float(v[k]) for k in ('total',*AXES)} for v in data if v['cycle']==cycle] for data in (aa,bb)]
        if same[0]:out[cycle]=compare_centers(same)
    return out


def checked_probes(probes,axes):
    null=defaultdict(float);step={}
    for x in axes:
        null[x['key']]+=float(x['y2'])/float(x['normalizer']);step[x['key']]=int(x['step'])
    for item in probes:
        for r in item['results'].values():
            key='_'.join(str(r['slot'][k]) for k in ('p','c','k'))
            assert step[key]==r['step'] and null[key]>0
            # FP32 subtracting the same proposal twice can round differently at different snapshots.
            r['null_fp32']=r['null_response'];r['null_relative_diff']=abs(r['null_response']/null[key]-1.)
            assert r['null_relative_diff']<1.e-6,(key,r['null_response'],null[key])
            r['null_response']=null[key]
    return probes


def probe_anchors(probes):
    def pair(items):
        sets=[]
        for k in ('base','corrected'):
            rows=[]
            for r in items:
                a,b=[r['results'][group][k]['heads'] for group in ('joint','large')]
                assert a==b and len(a)==6
                rows.append(dict(zip(('total',*AXES),[sum(a),*a])))
            sets.append(rows)
        return compare_centers(sets)
    for x in probes:
        if x['point']==150:continue
        first=next(t for t in probes if t['point']==150 and t['p']==x['p'])
        assert all(first[k]==x[k] for k in ('case','k','plan','code'))
        for kind,y in x['results'].items():
            assert all(first['results'][kind][k]==y[k] for k in ('slot','step','den','null_response'))
    return split(probes,lambda x:x['point'],pair)


def split(rows,key,fn):
    g=defaultdict(list)
    for r in rows:g[str(key(r))].append(r)
    return {k:fn(v) for k,v in g.items()}


def ranges(xs):
    v=sorted(x for x in xs if x is not None)
    return dict(n=len(v),mean=mean(v),median=median(v),p95=v[math.ceil(.95*len(v))-1],max=max(v),min=min(v)) if v else dict(n=0)


def target_stats(sides,axes):
    scales={x['key']:x['scale'] for x in axes};assert len(scales)==714
    for r in sides:
        v=json.loads(r['changes']);r['ctrl']=float(r['ctrl']);r['after']=float(r['after']);r['scale']=scales[r['key']]
        r['type']='improved' if r['improved']=='True' else 'worse' if r['worse']=='True' else 'neither'
        assert not (r['improved']==r['worse']=='True')
        assert (r['type']=='improved')==(any(x>.001 for x in v) and min(v)>-.01)
    def stats(a):
        return dict(n=len(a),closer=sum(r['after']<r['ctrl']-1.e-5 for r in a),ctrl=mean(r['ctrl'] for r in a),
            after=mean(r['after'] for r in a),conditions=Counter(r['type'] for r in a),
            closer_despite_worse=sum(r['type']=='worse' and r['after']<r['ctrl']-1.e-5 for r in a))
    return dict(total=stats(sides),scale=split(sides,lambda r:r['scale'],stats),stage=split(sides,lambda r:r['stage'],stats))


def output_stats(rows,steps):
    for x in rows:
        s=int(x['step']);clip=min(1,1/(steps[s-1]['preclip']+1.e-6));w=float(x['weight']);err=float(x['err'])
        x['dimless']=8*w*w*err;x['raw']=float(x['grad2']);x['dimless_scaled']=x['dimless']*clip**2;x['raw_scaled']=x['raw']*clip**2
        assert math.isclose(x['dimless']*((.025 if x['k']=='0' else .05)/SCALE[int(x['j'])])**2,x['raw'],rel_tol=1.e-6)
        x['actual']=float(x['actual']);x['null']=float(x['null_response']);x['align']=float(x['aligned']);x['power']=float(x['power'])
        x['proj']=float(x['weight'])*float(x['orth']);x['clip']=clip
    def summarize(a):
        masses=['raw','raw_scaled','dimless','dimless_scaled','actual','null'];totals={k:sum(x[k] for x in a) for k in masses}
        def frac(g):
            result={k:ratio(sum(x[k] for x in g),v) for k,v in totals.items()};y=sum(x['null'] for x in g)
            return dict(**result,n=len(g),better=sum(x['better']=='True' for x in g),
                relative=ratio(sum(x['actual'] for x in g),y),projected=ratio(sum(x['align'] for x in g),y),
                amplitude=math.sqrt(sum(x['power'] for x in g)/y),orth=ratio(sum(x['proj'] for x in g),y),
                projection_median=median(float(x['gain']) for x in g),clip_median=median(x['clip'] for x in g))
        def axis_split(items):
            baseline=sum(x['null'] for x in items)
            def detail(g):
                return dict(**frac(g),within_axis=ratio(sum(x['null'] for x in g),baseline),
                    worst=[dict(step=int(x['step']),k=int(x['k']),pdb=x['pdb'],key=x['key'],axis_index=int(x['ix']),
                        actual=x['actual'],baseline=x['null'],gain=float(x['gain'])) for x in sorted(g,key=lambda x:-x['actual'])[:5]])
            return split(items,lambda x:x['scale'],detail)
        return dict(total=frac(a),axis_scale=split(a,lambda x:x['axis'],axis_split),
                    **{k:split(a,lambda x:x[k],frac) for k in ['axis','scale','excess','stage','pdb']})
    return dict(total=summarize(rows),quarters=split(rows,lambda x:x['quarter'],summarize))


def active(steps):
    def channels(name):
        def clipped2(r):return (r['heads'][name]*min(1.,1./(r['preclip']+1.e-6)))**2
        energy=sum(clipped2(r) for r in steps)
        return split(steps,lambda r:bool(r['den']['end']),lambda g:dict(n=len(g),
            pre=ranges(r['heads'][name] for r in g),post2=ratio(sum(clipped2(r) for r in g),energy)))
    def stat(rows):
        def share(r,k):return sum(v*v for v in r[k].values())/(r['preclip']**2 if k=='heads' else min(r['preclip'],r['preclip']/(r['preclip']+1.e-6))**2)
        return dict(n=len(rows),norm=ranges(r['preclip'] for r in rows),clipped=sum(r['preclip']>1. for r in rows),
                 heads_mean=mean(share(r,'heads') for r in rows),branch_mean=mean(share(r,'branch') for r in rows),
                 pointer_net_per_step=ranges(r['delta'] for r in rows),wall=sum(r['wall'] for r in rows))
    return dict(total=stat(steps),by_end=split(steps,lambda x:bool(x['den']['end']),stat),
                heads_by_end={k:channels(k) for k in steps[0]['heads']},
                quarters=split(steps,lambda x:(x['step']-1)//150+1,stat),
                by_response=split(steps,lambda x:x['den']['response'],stat),
                max_recompute=max(v for r in steps for u in r['rows'] for v in u.get('recompute',[])),
                peak=max(steps,key=lambda x:x['preclip'])['step'])


def gradients(data,arm,drift):
    def stat(v):
        last=v[-1];n=int(last['n']);time=sum(int(x['step_end'])-int(x['step_start']) for x in v)
        def avg(k):return sum(float(x[k])*(int(x['step_end'])-int(x['step_start'])) for x in v)/time
        def val(x,k):return float(x[k]) if x[k] else None
        def val2(x,k):return val(x,k) if k in x else None
        d=drift.get((last['name'],last['step_end']),{})
        def quarter(rs):
            widths=[int(z['step_end'])-int(z['step_start']) for z in rs]
            return sum(w*float(z['energy_share']) for z,w in zip(rs,widths))/sum(widths)
        return dict(n=n,share=avg('energy_share'),first=val(v[0],'energy_share'),last=val(last,'energy_share'),
            quarterly_share=split(v,lambda x:(int(x['step_end'])-1)//150+1,quarter),
            late_rms=val(last,'grad_rms'),initial=val(v[0],'start'),final=val(last,'end'),
            to_init=val(last,'from_zero'),relative=val(last,'relative_to_init'),last_move=val(last,'net'),
            last_move_rms=val(last,'net_rms'),last_move_rel=val(last,'rel'),
            latest_direction=val2(d,arm+'_turn'),directness=val2(d,arm+'_directness'),ab=val2(d,'total_cos'),
            never_signal=all(float(r['grad_norm'])==0 for r in v),never_moved=all(not int(r['moved']) for r in v))
    return split([x for x in data if x['arm']==arm],lambda x:x['name'],stat)


def allocation(states):
    supported=[v for v in states if v.get('edges',0)]
    if not supported:return dict(n=len(states),active=0)
    requested=[v['b'] for v in supported];linear=[v['linear'] for v in supported]
    assert min(requested)>=0 and max(requested)<=.200001
    # sat(b,.2) has radial derivative 1-(length/.2)^2. Jensen gives a bound from per-state means.
    z=dict(n=len(states),active=len(supported),request=ranges(requested),linear=ranges(linear),near=sum(t>=.19 for t in requested),
           radial_upper=mean(max(0.,1-(t/.2)**2) for t in requested),ratio_of_means=ratio(sum(linear),sum(requested)),
           rigid_near=sum(t['delta'][0]>=.095 for t in supported),rigid_translation=ranges(t['delta'][0] for t in supported))
    if 'executed' in supported[0]:
        z.update({k:ranges(t[k] for t in supported) for k in ('executed','projected','residual','lig','prot')})
        z['solve_relative']=ranges(ratio(x['solve'][0],x['solve'][1]) for x in supported)
        z['rotation_correction_deg']=ranges(math.degrees(x['delta'][1]) for x in supported)
        z['residual_over_linear']=ratio(sum(t['residual'] for t in supported),sum(linear))
        z['negative_projection']=sum(t['projected']<0 for t in supported if t['linear']>1.e-7)
    return z


def by_rollout(scores):
    states=[dict(**v,k=k,i=s['i'],j=s['index'],joint=s['joint']) for s in scores for k,v in enumerate(s['extra'])]
    assert len(states)==1200
    return dict(total=allocation(states),step=split(states,lambda x:x['k'],allocation),
        stage=split(states,lambda x:'0-4' if x['k']<5 else '5-13' if x['k']<14 else '14-18' if x['k']<19 else '19',allocation),
        case=split(states,lambda x:x['i'],allocation),by_success=split(states,lambda x:x['joint'],allocation))


def depth_groups(modules):
    def summarize(start):
        parts=[modules[f'L{i:02d}'] for i in range(start,start+6)]
        norm=lambda key:math.sqrt(sum(x[key]**2 for x in parts))
        n=sum(x['n'] for x in parts)
        return dict(n=n,share=sum(x['share'] for x in parts),net=norm('to_init'),relative=norm('to_init')/norm('initial'),
            late_rms=math.sqrt(sum(x['n']*x['late_rms']**2 for x in parts)/n),late_net=norm('last_move'),
            quarters={q:sum(x['quarterly_share'][q] for x in parts) for q in parts[0]['quarterly_share']})
    return {f'{s}-{s+5}':summarize(s) for s in (1,7,13)}


def signed_projections(probes):
    # Gram row sums are g_loss dot g_combined; normalize per triplet before grouping.
    def project(rs):
        names=rs[0]['order'];assert all(v['order']==names for v in rs)
        out={}
        for k in rs[0]['gram']:
            proj=[]
            for v in rs:
                g=v['gram'][k];total=sum(map(sum,g))
                if total<=1.e-18:continue
                row=[sum(line)/total for line in g]
                assert abs(sum(row)-1)<1.e-7
                proj.append(row)
            out[k]={t:dict(**ranges(x),opposed=sum(j<0 for j in x)) for t,x in zip(names,zip(*proj))}
        return out
    def group(q):
        return {kind:split([v['results'][kind] for v in q],lambda x:x['order'][-1],project) for kind in ('joint','large')}
    return split(probes,lambda x:x['point'],group)


def trajectory_stats(z,read):
    course,turn=read('course'),read('turn');digest=lambda k:hashlib.sha256(z.read(k)).hexdigest()
    assert turn['course']==digest('course.json')
    for k,v in read('meta')['sources'].items():assert digest('source/'+k)==v,k
    evals=read('manifest/evaluation');scores={k:read(k+'/scores') for k in ('A','B','B0')}
    assert len(course['records'])==len(turn['records'])==138 and len(evals)==60
    for a,rows in scores.items():
        for i,(task,r) in enumerate(zip(evals,rows,strict=True)):
            assert r['index']==i and r['arm']==a and not r['problems'] and all(r[k]==v for k,v in task.items())
            assert r['checkpoint']==read(a[0]+'/epoch100')['model_sha']
            assert r['joint']==(r['pose']<2 and r['pb']) and r['joint50']==(r['joint'] and r['recall']>=.5)
    for x,y in zip(course['records'],turn['records'],strict=True):
        assert all(x[k]==y[k] for k in ('arm','i','seed','source','pdb','index'))
        assert len(x['trace'])==21 and len(y['steps'])==20
        if x['arm']=='teacher':continue
        row=scores[x['arm']][x['index']]
        assert (row['seed'],row['i'],row['src'])==(x['seed'],x['i'],x['source'])
        assert abs(row['pose']-x['trace'][-1]['pose'])<.0001
        for arm,src in y['regions'].items():
            s=scores[arm][x['index']];assert s['src']==row['src']
            for kind in ('pp','ca'):
                assert math.isclose(sum(q['severity'] for q in src[kind].values()),s[kind+'_severity'])
                assert sum(q['n'] for q in src[kind].values())==s[kind]
    def summarize(rs):
        a=rs[0]['arm'];final=[x['trace'][-1] for x in rs];ids={x['index'] for x in rs}
        selected=[t for t in turn['records'] if t['arm']==a and t['index'] in ids];assert len(selected)==len(rs)==len(ids)
        return dict(n=len(rs),position=sum(z['pose']<2 for z in final),center=sum(z['center']<2 for z in final),
            oracle_center_only=sum(z['pose']**2-z['center']**2<4 for z in final),
            oracle_orientation_only=sum(z['shape']**2+z['center']**2<4 for z in final),
            residual_0=mean(x['trace'][0]['residual'] for x in rs),residual_20=mean(z['residual'] for z in final),
            arc=mean(t['arc'] for t in selected),net=mean(t['net'] for t in selected),
            better=sum(t['improvement']>1.e-5 for t in selected),gain=mean(t['improvement'] for t in selected),
            step_improved=sum(q['improvement']>1.e-5 for t in selected for q in t['steps']))
    def regions(arm):
        rs=[r['regions'][arm] for r in turn['records'] if r['arm']==arm[0]];assert len(rs)==60
        def group(k):
            total={}
            for reg in sorted(set().union(*(r[k] for r in rs))):
                sev=[r[k].get(reg,{}).get('severity',0) for r in rs]
                total[reg]=dict(severity=ranges(sev),events=sum(r[k].get(reg,{}).get('n',0) for r in rs))
            return total
        return {k:group(k) for k in ('pp','ca')}
    def pair(rs):
        return dict(gap_up_pp_worse=sum(x['delta']['gap']>1.e-6 and x['delta']['pp_severity']>1.e-6 for x in rs),
            lost_hits=sum(sum(r['lost_hits'].values()) for r in rs),added_hits=sum(sum(r['added_hits'].values()) for r in rs))
    def region_change(a,b):
        def values(arm,key,reg):
            return {r['index']:sum(v['severity'] for k,v in r['regions'][arm][key].items()
                if (k!='outside' if reg=='R5+boundary' else k==reg)) for r in turn['records'] if r['arm']==arm[0]}
        def change(key,reg):
            left,right=values(a,key,reg),values(b,key,reg);assert len(left)==len(right)==60
            ds=[right[j]-left[j] for j in left]
            return dict(**ranges(ds),worse=sum(v>1.e-6 for v in ds),better=sum(v< -1.e-6 for v in ds))
        return {k:{r:change(k,r) for r in ('R5','boundary','R5+boundary','outside')} for k in ('pp','ca')}
    return dict(course=course['groups'],turn=turn['groups'],regions={a:regions(a) for a in scores},
        region_change=dict(arms=region_change('A','B'),last=region_change('B0','B')),
        endpoints=split(course['records'],lambda x:x['arm'],summarize),
        position=split(course['records'],lambda x:x['arm'],lambda rs:split(rs,lambda x:x['trace'][-1]['pose']<2,summarize)),
        case=split(course['records'],lambda x:x['pdb'],lambda g:split(g,lambda x:x['arm'],summarize)),
        matched={name:pair(v) for name,v in read('pairs').items()},
        path={a:dict(ligand_arc=ranges(r['path']['ligand_rms_arc_A'] for r in scores[a]),
            first_fold=Counter(str(next((i for i,n in enumerate(r['path']['fold_frames']) if n),'none')) for r in scores[a])) for a in 'AB'})


def fixed(probes):
    def stats(items):
        def calc(k):
            pairs=[];conflict=Counter();n=Counter()
            for item in items:
                m=item['gram'][k];norm=[math.sqrt(max(0.,r[i])) for i,r in enumerate(m)]
                for x,y in [(0,2),(0,3),(2,3)]:
                    if norm[x]*norm[y]>0:
                        tag=str(x)+str(y);n[tag]+=1;conflict[tag]+=int(m[x][y]<0)
                pairs.append(norm)
            return dict(median=list(map(median,zip(*pairs))),response_over_clean=ranges(ratio(v[2],v[0]) for v in pairs),
                          task_over_clean=ranges(ratio(v[3],v[0]) for v in pairs),negative=conflict,comparable=n)
        def change(k):
            delta=[(x['corrected']['terms'][k]-x['base']['terms'][k])/(x['null_response'] if k=='response' else 1.) for x in items if k in x['corrected']['terms']]
            return dict(**ranges(delta),helped=sum(x<0 for x in delta))
        return dict(n=len(items),losses={k:change(k) for k in ('clean','common','response','end','step')},
            branches={k:calc(k) for k in ['all_readouts','heads','joint.request','joint.cost','joint.rounds','joint.edge_price']},
            cost=ranges(v['cost'] for x in items for v in x['proposal']),low=mean(v['low'] for x in items for v in x['proposal']),
            high=mean(v['high'] for x in items for v in x['proposal']),error=max(x['relative_error'] for x in items))
    def period(rows):
        parts={k:stats([r['results'][k] for r in rows]) for k in ('joint','large')}
        parts['pairs']=len(rows);return parts
    return split(probes,lambda x:x['point'],period)


def main(f):
    with zipfile.ZipFile(f) as z:
        def read(k):return json.loads(z.read(k+'.json'))
        def rows(k):return list(csv.DictReader(io.TextIOWrapper(z.open(k+'.csv'),encoding='utf-8-sig')))
        meta=read('meta');probes=checked_probes(read('probe'),rows('teacher_axes'))
        stats=dict(n=meta['n'],sha=hashlib.sha256(f.read_bytes()).hexdigest(),
            teacher=target_stats(rows('teacher_sides'),rows('teacher_axes')),probe=fixed(probes))
        stats.update(center_pairs=paired_anchors(rows('A/anchors'),rows('B/anchors')),center_probe=probe_anchors(probes),
          null_relative_diff=ranges(r['null_relative_diff'] for x in probes for r in x['results'].values()))
        drift=rows('motion');modules=rows('modules');params=rows('tensors')
        for a in 'AB':
            steps=read(a+'/steps');terms=active(steps)
            assert terms['max_recompute']<=1.e-5 and len(steps)==meta['n']
            def load(table,scope):return gradients(table,a,{(x['name'],x['step_end']):x for x in drift if x['scope']==scope})
            m=load(modules,'module');t=load(params,'tensor')
            assert math.isclose(sum(v['share'] for v in t.values()),1.,abs_tol=1.e-6)
            stats[a]=dict(steps=terms,output=output_stats(rows(a+'/axes'),steps),modules=m,tensors=t,depth=depth_groups(m))
            if a=='B':
                states=[dict(**p,s=r['step'],center=j==0,k=u['slot']['k']) for r in steps for u in r['rows'] if u['axes'] for j,p in enumerate(u['proposals'])]
                assert len(states)==3*sum(s['den']['response'] for s in steps)
                stats[a]['allocation']=dict(total=allocation(states),quarters=split(states,lambda x:(x['s']-1)//150+1,allocation),
                    step=split(states,lambda x:x['k'],allocation),center=split(states,lambda x:x['center'],allocation))
        if meta['complete']:
            stats['inference']=by_rollout(read('B/scores'))
            stats['trajectories']=trajectory_stats(z,read)
            stats['grad_projection']=signed_projections(probes)
        out=ROOT/('stats_final.json' if meta['complete'] else f'stats_{meta["n"]:03d}.json')
        out.write_text(json.dumps(stats,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf-8');print(out.name,stats['sha'])
        print(stats['teacher']['total'])
        for a in 'AB':
            v=stats[a];o=v['output']['total']['scale'];print(a,'max_norm_step',v['steps']['peak'],'joint_share',*[round(o['joint'][k],6) for k in ['actual','raw','dimless','dimless_scaled']])
            print('no signal', [k for k,x in v['tensors'].items() if x['never_signal']][:8])


if __name__=='__main__':main(ROOT/sys.argv[1])
