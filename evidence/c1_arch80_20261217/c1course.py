"""Diagnostic-only analysis of the trajectories already saved by the independent generator."""
from c1score import *
import math,inspect
from statistics import mean,median


def one(item):
    job,i=item;ctx=b.context(i);records=[]
    def append(arm,seed,states,source,index):
        assert len(states)==21 and all(abs(float(q.t)-j/20)<1.e-5 for j,q in enumerate(states))
        trace=[]
        for j,q in enumerate(states):
            v=b.state_metrics(ctx,q);pose=v['pose_A'];center=v['ligand_center_error_A'];shape=v['ligand_internal_shape_A']
            gap=pose**2-center**2-shape**2;assert gap>-.001,(arm,i,j,gap)
            trace.append(dict(pose=pose,center=center,shape=shape,residual=math.sqrt(max(0.,gap)),bb=v['BB_R5_A'],
                              side=v['SC_R5_resmacro_A'],chi=v['chi_R5_resmacro_deg'],fixed=v['pose_fixed_gauge_A']))
        record=dict(arm=arm,i=i,seed=seed,index=index,pdb=CASES[i],source=source,trace=trace)
        if arm!='teacher':
            score=job/'scores'/arm/f'{index:02d}.json'
            if score.exists():
                hit=read(score);assert hit['src']==source and abs(hit['pose']-trace[-1]['pose'])<1.e-4
        records.append(record)
    for p,(j,seed) in enumerate(db.pairs()):
        if j!=i:continue
        f=D/f'labels/{p}.pt';h=sha(f);assert h==read(R/f'labels/{p}.json')['sha']
        path=rt.load_st(f)['path'];assert path['i']==i and path['seed']==seed
        append('teacher',seed,path['nodes'],h,p)
    for j,todo in enumerate(read(D/'evaluation.json')):
        if todo['i']!=i:continue
        for arm in 'AB':
            folder=job/'infer'/arm;r=read(folder/'cases'/f'{j:02d}.json');f=folder/f'{j:02d}.pt'
            assert sha(f)==r['sha'] and all(r[k]==v for k,v in todo.items())
            x=rt.load_st(f);assert x['arm']==arm and x['q0']==todo['q0']==k20.state_hash(x['states'][0],torch)
            append(arm,todo['seed'],x['states'],r['sha'],j)
        assert records[-1]['trace'][0]==records[-2]['trace'][0]
    assert len(records)==23;print(i,'done',flush=True);return records


def summary(rs):
    pts=[]
    for step in range(21):
        g=[r['trace'][step] for r in rs];pt=dict(step=step,position=sum(z['pose']<2 for z in g),center_ok=sum(z['center']<2 for z in g))
        for k in g[0]:
            vals=[z[k] for z in g if z[k] is not None]
            pt[k]=mean(vals) if vals else None
        pts.append(pt)
    poses=[[z['pose'] for z in r['trace']] for r in rs]
    last=[r['trace'][-1] for r in rs];den=sum(z['pose']**2 for z in last)
    return dict(n=len(rs),steps=pts,ever=sum(min(v)<2 for v in poses),entered=sum(v[0]>=2 and min(v)<2 for v in poses),
       lost=sum(min(v)<2<=v[-1] for v in poses),worse_19=sum(v[-1]>v[19]+1.e-5 for v in poses),
       late_rise=sum(v[-1]-min(v)>=.5 for v in poses),improved=sum(v[-1]<v[0] for v in poses),
       shortfall=sum(z['center']<2<=z['pose'] for z in last),mean_best=mean(min(v) for v in poses),
       mean_best_step=mean(v.index(min(v)) for v in poses),median_best_step=median(v.index(min(v)) for v in poses),
       squared={k:sum(z[k]**2 for z in last)/den for k in ['center','shape','residual']})


if __name__=='__main__':
    job=R/sys.argv[1];assert job.parent==R and job.name.startswith('job') and not torch.cuda.is_available()
    assert read(job/'gpu_done.json')['count']==120 and sha(D/'evaluation.json')==read(job/'infer/launch.json')['eval']
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('fork')) as pool:
        records=sum(pool.map(one,[(job,i) for i in CASES]),[])
    groups={a:summary([x for x in records if x['arm']==a]) for a in ('teacher','A','B')}
    frozen(job/'course.json',dict(records=records,groups=groups,code=sha(P/'c1course.py'),metric=sha(Path(inspect.getfile(b.state_metrics)))))
    for a,x in groups.items():print(a,x['n'],x['ever'],x['lost'],x['steps'][-1],x['squared'])
