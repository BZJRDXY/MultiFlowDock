"""Paired summary for parent diagnostic and future blinded K10, no best-of-K selection."""
import dsal_base as db
from collections import Counter
from statistics import mean
from pathlib import Path
import csv,sys
def avg(g,k):
    return mean(r[k] if k in r else r['summary'][k] for r in g)
def summary(rows):
    result=[]
    for i in (*db.PANEL,None):
        g=[r for r in rows if i is None or i==r['i']]
        db.require(g,'missing i')
        a=dict(pdb='ALL' if i is None else g[0]['pdb'],n=len(g),**{k:sum(r[k] for r in g) for k in ('S2','pb','joint')})
        a.update({k:avg(g,k) for k in ['pose','pp','angle','ppSeverity','angleSeverity','f1','joint_arc_integral','deep_per_20','peak','residue_longest','local_roughness','global_roughness']})
        a.update(any_joint=len({r['i'] for r in g if r['joint']}),failures=Counter(z for r in g for z in r['failed_pb']))
        result.append(a)
    return result
def pair(x,y):
    base={(r['i'],r['s']):r for r in x}
    cand={(r['i'],r['s']):r for r in y}
    db.require(len(x)==len(base)==len(y)==len(cand) and set(base)==set(cand),'unequal inputs')
    paired=[]
    for key,a in base.items():
        b=cand[key]
        db.require(a['q0']==b['q0'] and a['sub']==b['sub'] and a['uid']==b['uid'],'unpaired state')
        score=lambda r:r['summary']['joint_arc_integral']
        loss=Counter(a['hits'])-Counter(b['hits'])
        long=lambda r:{k for k,v in r['summary']['residues'].items() if v['duration']>=10}
        row=dict(i=a['i'],pdb=a['pdb'],seed=a['s'],joint0=a['joint'],joint1=b['joint'],change=int(b['joint'])-int(a['joint']),
            pose0=a['pose'],pose1=b['pose'],lost_hits=dict(loss),added_long=sorted(long(b)-long(a)),f1=b['f1']-a['f1'],pp=b['pp']-a['pp'],angles=b['angle']-a['angle'],
            arc0=score(a),arc1=score(b),peak=b['summary']['peak']-a['summary']['peak'],
            new_fold=max(0,b['folds_end']-a['folds_end']),ratio=b['summary']['min_ratio_end']-a['summary']['min_ratio_end'])
        paired.append(row)
    systems=[]
    for i in db.PANEL:
        g=[r for r in paired if r['i']==i]
        a=sum(t['arc0'] for t in g);b=sum(t['arc1'] for t in g)
        systems.append(dict(i=i,pdb=g[0]['pdb'],n=len(g),before=sum(t['joint0'] for t in g),after=sum(t['joint1'] for t in g),
              saved=sum(t['change']==1 for t in g),lost=sum(t['change']==-1 for t in g),arc_drop=(1-b/a) if a>0 else None))
    saved=sum(t['saved'] for t in systems);lost=sum(t['lost'] for t in systems)
    initial=sum(r['before'] for r in systems)
    return dict(system=systems,paired=paired,net=saved-lost,saved=saved,lost=lost,retained=(initial-lost)/initial if initial else None,
        net_positive_systems=sum(t['after']>t['before'] for t in systems),
        arc_drop_equal_systems=mean(t['arc_drop'] for t in systems) if all(t['arc_drop'] is not None for t in systems) else None)
def main(name):
    if name=='father01':
        scored=db.read(db.ROOT/(name+'_scores.json'))
        groups={k:[r for r in scored if r['decoder']==k] for k in ['original','oxygen']}
        db.require(all(len(t)==12 for t in groups.values()),'incomplete')
        comparison=[('original','oxygen')]
    else:
        groups={a:db.read(db.ROOT/(name+'_'+a+'_scores.json')) for a in ['parent','G','D']}
        evaluation={(t['i'],t['seed']):t['q0'] for t in db.read(db.ROOT/'screened.json')['evaluation']}
        db.require(len(evaluation)==40 and all(len(g)==40 and {(t['i'],t['s']):t['q0'] for t in g}==evaluation for g in groups.values()),'holdout incomplete')
        comparison=[('parent','G'),('parent','D'),('G','D')]
    result=dict(summaries={k:summary(v) for k,v in groups.items()},paired={a+'_vs_'+b:pair(groups[a],groups[b]) for a,b in comparison})
    db.write(db.ROOT/(name+'_report.json'),result)
    for k,v in result['summaries'].items():print(k,[(q['pdb'],q['joint'],q['n']) for q in v])
if __name__=='__main__':main(sys.argv[1])
