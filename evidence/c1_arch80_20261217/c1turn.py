"""Audit recorded rotations with fixed geometry, without invoking a network or selecting poses."""
from c1score import *
from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
from statistics import mean,median
import math,inspect


def geometry(ctx,q,point):
    a=q.prot_atom_pos.float()[ctx['core']];ref=ctx['refp'][ctx['core']]
    rot,_=_proper_kabsch(a,ref)
    x=q.lig_atom_pos.double();x=x-x.mean(0)
    y=ctx['refl'].double();y=y-y.mean(0)
    def error(x):
        return float(((x@rot.double().T)[ctx['perms']]-y).square().sum(-1).mean(-1).min().sqrt())
    now=error(x)
    assert abs(now**2+point['center']**2-point['pose']**2)<.002
    return x,error,now


def turns(ctx,x,r):
    qs=x['nodes'] if r['arm']=='teacher' else x['states']
    mat=torch.stack([q.lig_rotation.double().reshape(3,3) for q in qs])
    v=x['v'][1].double().reshape(20,3)*.05
    observed=sm.so3_log(mat[1:]@mat[:-1].transpose(1,2))
    gap=float((observed-v).norm(dim=1).max());assert gap<1.e-4,gap
    # For each step keep both torsions and protein at the right node. Undo only its rigid turn.
    delta=sm.so3_exp(v);steps=[]
    for k,q in enumerate(qs[1:]):
        l,error,now=geometry(ctx,q,r['trace'][k+1]);undo=l@delta[k];off=error(undo)
        steps.append(dict(deg=math.degrees(float(observed[k].norm())),actual=now,without=off,
                          improvement=off-now,reverse=error(undo@delta[k])))
    net=sm.so3_log(mat[-1]@mat[0].T)
    no_turn=error(l@sm.so3_exp(net))
    return dict(steps=steps,arc=sum(t['deg'] for t in steps),net=math.degrees(float(net.norm())),
                same_final_shape_start_rotation=no_turn,improvement=no_turn-now,max_replay_rad=gap)


def regions(job,r,arm):
    f=job/'scores'/arm/f"{r['index']:02d}.json";score=read(f)
    assert score['src']==r['source'] and score['seed']==r['seed'] and not score['problems']
    folder=Path(score['dir']);assert folder.is_relative_to(b.folder(r['i'])/job.name/arm)
    result=dict(sha=sha(f),events=sha(folder/'native_events_vs_apo_holo.json'))
    for key,events in b.native(folder).items():
        added=[e for e in events.values() if e['new']]
        assert sorted(v['event_id'] for v in added)==score[key+'_new_ids']
        result[key]={}
        for region,n in score[key+'_region'].items():
            vals=[e['absolute'] for e in added if e['region']==region];assert len(vals)==n
            result[key][region]=dict(n=n,severity=sum(vals))
        assert math.isclose(sum(d['severity'] for d in result[key].values()),score[key+'_severity'])
    return result


def one(item):
    job,i,rs=item;ctx=b.context(i);out=[]
    for r in rs:
        a,j=r['arm'],r['index'];teacher=a=='teacher'
        f=D/f'labels/{j}.pt' if teacher else job/'infer'/a/f'{j:02d}.pt'
        assert sha(f)==r['source'];x=rt.load_st(f);x=x['path'] if teacher else x
        assert x['seed']==r['seed'] and x['i']==i
        row={k:v for k,v in r.items() if k!='trace'};row.update(turns(ctx,x,r))
        if not teacher:row['regions']={g:regions(job,r,g) for g in (('B','B0') if a=='B' else ('A',))}
        out.append(row)
    assert len(out)==23;print(i,'done',flush=True);return out


def summary(rs):
    def part(rows):
        return dict(n=len(rows),angle=mean(t['deg'] for t in rows),gain=mean(t['improvement'] for t in rows),
                    better=sum(t['improvement']>1.e-5 for t in rows),worse=sum(t['improvement']< -1.e-5 for t in rows),
                    beats_reverse=sum(t['reverse']>t['actual']+1.e-5 for t in rows))
    return dict(n=len(rs),mean_arc=mean(r['arc'] for r in rs),median_arc=median(r['arc'] for r in rs),
        mean_net=mean(r['net'] for r in rs),median_net=median(r['net'] for r in rs),
        improves=sum(r['improvement']>1.e-5 for r in rs),mean_gain=mean(r['improvement'] for r in rs),
        base=mean(r['same_final_shape_start_rotation'] for r in rs),actual=mean(r['steps'][-1]['actual'] for r in rs),
        max_replay_rad=max(r['max_replay_rad'] for r in rs),
        stage={f'{l}:{h}':part([t for r in rs for t in r['steps'][l:h]]) for l,h in ((0,20),(0,5),(5,14),(14,19),(19,20))})


if __name__=='__main__':
    job=R/sys.argv[1];assert job.parent==R and job.name=='job01' and not torch.cuda.is_available()
    src=job/'course.json';study=read(src);assert study['code']==sha(P/'c1course.py')
    assert study['metric']==sha(Path(inspect.getfile(b.state_metrics))) and not read(job/'report.json')['problems']
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork')) as pool:
        records=sum(pool.map(one,[(job,i,[r for r in study['records'] if r['i']==i]) for i in CASES]),[])
    groups={a:summary([x for x in records if x['arm']==a]) for a in ('teacher','A','B')}
    frozen(job/'turn.json',dict(records=records,groups=groups,course=sha(src),code=sha(P/'c1turn.py'),
        fit=sha(Path(inspect.getfile(_proper_kabsch))),native=sha(Path(inspect.getfile(b.native)))))
    for a,g in groups.items():print(a,g)
