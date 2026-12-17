"""Separate actual closed-loop outcomes, within-B intervention and fitting statistics."""
from c1core import *
from c1status import logs,train_report,Counter,avg,mean,math,median


def metric(values):
    v=sorted(x for x in values if x is not None)
    if not v:return None
    return dict(n=len(v),mean=mean(v),median=median(v),p95=v[math.ceil(.95*len(v))-1],max=max(v))


def aggregate(g):
    s=dict(n=len(g),failed=Counter(k for r in g for k in r['fail_pb']),problems=sum(bool(v['problems']) for v in g))
    for key in ('position','pb','joint','joint50','joint100'):
        s[key]=sum(v[key] is True for v in g);s[key+'_known']=sum(v[key] is not None for v in g)
    for key in ('pose','f1','recall','pp','ca','pp_severity','ca_severity','fold','r5','side','chi','bond','gap','seconds'):
        s[key]=metric([v.get(key) for v in g])
    for key in ('pp','ca'):
        s[key+'_sum']=sum(v.get(key,0) for v in g)
        s[key+'_worst']=max([dict(i=v['i'],seed=v['seed'],**v[key+'_worst']) for v in g if v.get(key+'_worst')],
            key=lambda z:z['absolute'],default=None)
    paths=[v['path'] for v in g if 'path' in v]
    if paths:
        s['paths']={k:metric([v[k] for v in paths]) for k in ('deep_per_20','joint_arc_integral','peak','ligand_roughness',
            'global_roughness','local_roughness','ligand_jump','residue_longest','residue_long10','res_recur','late','tail','fold_any','replay','max_bond_error')}
        for k in ('per_step_deep','node_gap','fold_frames'):s['paths'][k]=[mean(z) for z in zip(*(v[k] for v in paths))]
    return s


def paired(left,right):
    counts=Counter();rows=[]
    for a,b in zip(left,right,strict=True):
        assert all(a[k]==b[k] for k in ('index','q0','i','seed','tape','uid','build'))
        if a['arm']=='B0':assert a['src']==b['src'] and a['checkpoint']==b['checkpoint']
        state='unknown' if None in [a['joint'],b['joint']] else {(True,True):'kept',(False,True):'saved',
                    (True,False):'lost',(False,False):'failed'}[a['joint'],b['joint']]
        counts[state]+=1
        delta={k:b[k]-a[k] for k in ('pose','f1','recall','pp','ca','gap','fold','pp_severity','ca_severity') if a.get(k)!=None and b.get(k)!=None}
        if 'path' in a and 'path' in b:
            delta.update({k:b['path'][k]-a['path'][k] for k in ('joint_arc_integral','deep_per_20','peak','residue_longest','local_roughness','late')})
        rows.append(dict(index=a['index'],i=a['i'],seed=a['seed'],state=state,delta=delta,
            before_fail=a['fail_pb'],after_fail=b['fail_pb'],lost_hits=dict(Counter(a['hits'])-Counter(b['hits'])),
            added_hits=dict(Counter(b['hits'])-Counter(a['hits'])),new_pp=sorted(set(b.get('pp_new_ids',[]))-set(a.get('pp_new_ids',[]))),
            new_ca=sorted(set(b.get('ca_new_ids',[]))-set(a.get('ca_new_ids',[])))))
    summary={k:counts[k] for k in ('kept','saved','lost','failed','unknown')}
    for k in ('pose','f1','gap','pp','ca','pp_severity','ca_severity','fold','joint_arc_integral','peak','residue_longest','local_roughness','late'):
        vals=[v['delta'][k] for v in rows if k in v['delta']]
        if vals:summary[k]=dict(n=len(vals),mean=mean(vals),decreased=sum(x<-1.e-6 for x in vals),increased=sum(x>1.e-6 for x in vals))
    return summary,rows


def check_training(job):
    result={};a=read(D/'schedule.json')
    for arm in 'AB':
        data=logs(job,arm)
        for r in data:
            s=r['step']-1
            assert [u['slot'] for u in r['rows']]==sum(a['batches'][s],[]) and r['den']==a['den'][s]
        result[arm]=train_report(data)
    return result


def stagewise(rows):
    stages={}
    for start,end in ((0,5),(5,14),(14,19),(19,20)):
        values=[v for r in rows for v in r['extra'][start:end]]
        m={key:metric([v.get(key) for v in values]) for key in ('lig','prot','b','linear','executed','residual','projected')}
        m['delta']=[mean(z) for z in zip(*(q['delta'] for q in values))];stages[f'{start}:{end}']=m
    return stages


def summarize(job):
    train=check_training(job);todo=read(D/'evaluation.json');assert len(todo)==60
    arms=('A','B','B0');groups={};details={};totals={}
    for arm in arms:
        rows=[read(job/'scores'/arm/f'{j:02d}.json') for j in range(60)]
        assert all(v['index']==j and v['arm']==arm and all(v[k]==z for k,z in todo[j].items()) for j,v in enumerate(rows))
        groups[arm]=rows
    for i in (*CASES,None):
        label=CASES.get(i,'ALL');g={k:[r for r in v if i is None or r['i']==i] for k,v in groups.items()}
        assert all(len(v)==(10 if i else 60) for v in g.values())
        result={arm:aggregate(z) for arm,z in g.items()}
        for key,left in [('arms','A'),('last','B0')]:
            result[key],pairs=paired(g[left],g['B'])
            if i is None:details[key]=pairs
        totals[label]=result
        print(label,[(k,result[k]['position'],result[k]['joint'],result[k]['joint50'],result[k]['pp_sum'],result[k]['ca_sum']) for k in arms],flush=True)
    meta=dict(panel=totals,adapter=stagewise(groups['B']),problems=[(r['arm'],r['index'],r['problems']) for z in groups.values() for r in z if r['problems']],
              at=time.time(),gpu=read(job/'gpu_done.json'),job=job.name,files={k:sha(P/k) for k in ('c1status.py','c1score.py','c1summary.py')})
    frozen(job/'training_summary.json',train);frozen(job/'pairs.json',details)
    frozen(job/'report.json',meta)


if __name__=='__main__':
    job=R/sys.argv[1];assert job.parent==R and job.name.startswith('job');summarize(job)
