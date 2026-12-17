"""Secondary analysis of the verified C2 receipts. No checkpoint or model access."""
from collections import Counter
from statistics import mean, median
import hashlib
import json
import math
import sys
import zipfile

from c2_readback import CASES, HERE, table, save


def scopes(rows, key):
    yield 'ALL', rows
    for val in dict.fromkeys(key(r) for r in rows):
        yield val, [r for r in rows if key(r) == val]


def learning(read):
    logs = [read(f'fit/steps/{n:04d}.json') for n in range(1, 601)]
    heads = tuple(logs[0]['heads_preclip'])
    assert len(heads) == 6 and heads[1] == 'lig_rotation'
    states, grad, exposure = [], [], []
    for t in logs:
        assert t['end_count'] == sum(x['slot']['k'] == 19 for x in t['rows'])
        for x in t['rows']:
            u = x['slot']
            assert math.isclose(sum(x['heads']), x['clean'], rel_tol=1.e-5, abs_tol=1.e-7)
            assert u['k'] == 19 or x['end'] == x['chain'] == 0
            states.append(dict(step=t['step'], epoch=t['epoch'], block=(t['epoch']-1)//10+1,
                               pdb=CASES[x['i']], seed=x['seed'], source='original' if u['p']<18 else 'extra',
                               **u, **dict(zip(heads, x['heads'])), **{k:x[k] for k in ('clean','turn','end','chain','total')}))
    assert len(states) == 3600 and set(Counter((x['p'], x['k']) for x in states).values()) == {5}
    table('states.csv', states)
    for block, batch in scopes(logs, lambda t:(t['epoch']-1)//10+1):
        for has_end, group in scopes(batch, lambda t:bool(t['end_count'])):
            def share(t, k):
                return (t['heads_preclip'][k] / t['preclip'])**2 if t['preclip'] else 0.
            grad.append(dict(block=block, has_end=has_end, n=len(group), clipped=sum(t['preclip']>1 for t in group),
                             preclip_median=median(t['preclip'] for t in group),
                             clip_multiplier_mean=mean(min(1.,1./(t['preclip']+1e-6)) for t in group),
                             **{k:mean(share(t,k) for t in group) for k in heads}))
    table('batch_gradient.csv', grad)
    for block, part in scopes(states, lambda x:x['block']):
        for group, rows in scopes(part, lambda x:x['pdb']):
            last = [x for x in rows if x['k']==19]
            assert len(rows)==20*len(last)
            tot = sum(x['total'] for x in rows)
            exposure.append(dict(block=block, pdb=group, samples=len(rows), last=len(last),
                end_nonzero=sum(x['end']>0 for x in last), chain_nonzero=sum(x['chain']>0 for x in last),
                max_chain=max(x['chain'] for x in last), mean_end=mean(x['end'] for x in last),
                mean_chain=mean(x['chain'] for x in last), mean_total=tot/len(rows),
                **{k:coef*sum(x[k] for x in rows)/tot for k,coef in
                   (('clean',1), ('turn',.25), ('end',.50), ('chain',.05))}))
    table('objective_exposure.csv',exposure)
    fixed=[]
    for k in (0,19):
        for p in range(36):
            a,*_,b=[x for x in states if x['p']==p and x['k']==k]
            assert a['f']==b['f']==0 and a['seed']==b['seed'] and (a['block'],b['block'])==(1,5)
            fixed.append(dict(pdb=a['pdb'],seed=a['seed'],source=a['source'],k=k,p=p,
                       **{f'{label}_{term}':r[term] for label,r in (('first',a),('last',b))
                          for term in (*heads,'clean','turn','end','chain','total')}))
    table('fixed_states.csv',fixed)
    return dict(exposure=[t for t in exposure if t['pdb']=='ALL'], gradient=grad[:3])


def module_changes(read):
    entries=[read(f'tracking/modules_{ep:02d}.json')['groups'] for ep in range(5,51,5)]
    data=[]
    for k in entries[0]:
        v=[g[k] for g in entries]
        length=sum(t['net'] for t in v)
        assert v[-1]['from_parent']<=length+1e-6
        data.append(dict(name=k,n=v[0]['n'],energy=sum(t['grad_norm_rms']**2 for t in v)/
                         sum(g['all']['grad_norm_rms']**2 for g in entries),
                         first5=v[0]['energy'],last5=v[-1]['energy'],from_parent=v[-1]['from_parent'],
                         relative=v[-1]['relative'],snapshot_length=length,
                         net_over_length=v[-1]['from_parent']/length if length else None,
                         grad_rms=math.sqrt(mean(t['grad_rms']**2 for t in v))))
    table('module_changes.csv',data)
    by_key={t['name']:t for t in data}
    assert abs(sum(by_key[n]['energy'] for n in ('inputs','backbone','heads'))-1)<1e-5
    return dict(top_layers=[r['name'] for r in sorted(data,key=lambda t:-t['energy'])
                          if r['name'].startswith('L') and len(r['name'])==3][:4],
                all=by_key['all'],unchanged=[r['name'] for r in data if not r['from_parent']])


def movement(read):
    pairs=read('paired.json')
    intervals, profiles, fates = [], [], []
    rows={phase:[read(f'scores/{phase}/{j:02d}.json') for j in range(60)] for phase in ('parent','tuned')}
    for j, pair in enumerate(pairs):
        a,b=(rows[p][j] for p in ('parent','tuned'))
        assert a['q0']==b['q0']==pair['q0'] and a['tape']==b['tape'] and a['trace'][0]==b['trace'][0]
        old,new=(set(x['path']['res10']) for x in (a,b))
        assert len(old)==a['path']['residue_long10'] and len(new)==b['path']['residue_long10']
        fates.append(dict(pdb=pair['pdb'],seed=a['seed'],index=j,
            **{key:pair[key] for key in ('position','joint','pb','joint50','hit_gain','hit_lost','hit_kept')},
            pose_better=b['pose']<a['pose']-1.e-5, f1_worse=b['f1']<a['f1']-1.e-5,
            angle_worse=b['ca_inner']>a['ca_inner']+1.e-5, probe_worse=b['pp_inner']>a['pp_inner']+1.e-5,
            integral_better=b['path']['joint_arc_integral']<a['path']['joint_arc_integral']-1.e-5,
            kept_long=len(old&new),new_long=len(new-old),fixed_long=len(old-new),
            new_angle=pair['ca_events']['new'],fixed_angle=pair['ca_events']['fixed'],
            new_probe=pair['pp_events']['new'],fixed_probe=pair['pp_events']['fixed'],
            **{k:b[k]-a[k] for k in ('pose','center','f1','recall','ca_inner','pp_inner')}))
    table('tradeoffs.csv',fates)
    hot, margins=[], []
    for name in CASES.values():
        panel={arm:[r for r in rr if CASES[r['i']]==name] for arm,rr in rows.items()}
        counts={arm:Counter(k for r in rr for k in r['ca_new_ids']) for arm,rr in panel.items()}
        for tag in sorted(counts['parent'].keys()|counts['tuned'].keys()):
            atoms=json.loads(tag)
            point=dict(pdb=name,angle=' '.join(f'{a[0]}{a[1]}.{a[-1]}' for a in atoms),event_id=tag)
            for arm,rr in panel.items():
                top=[r['ca_worst'] for r in rr if r['ca_worst'] and r['ca_worst']['event_id']==tag]
                point[arm+'_present']=counts[arm][tag]
                point[arm+'_worst']=len(top)
                point[arm+'_worst_region']='|'.join(sorted({e['region'] for e in top}))
            hot.append(point)
    table('angle_sites.csv',hot)
    for a,b in zip(rows['parent'],rows['tuned'],strict=True):
        entry=dict(pdb=CASES[b['i']],seed=b['seed'],index=b['index'])
        for t in (a,b):
            key=t['arm']+'_'
            assert abs(t['path']['node_gap'][-1]-t['gap'])<1e-5
            entry.update({key+str(k):t['path']['node_gap'][k] for k in range(15,21)})
            entry.update({key+n:t[n] for n in ('pb','position','joint','ca_inner','pp_inner','ca_severity','pp_severity')})
        entry['both_inner_nonworse']=all(b[n]<=a[n]+1e-5 for n in ('ca_inner','pp_inner'))
        entry['below_all_15_20']=all(b['path']['node_gap'][k]<.75 for k in range(15,21))
        entry['last_cross_down']=b['path']['node_gap'][19]>=.75>b['path']['node_gap'][20]
        margins.append(entry)
    table('tail_pairs.csv',margins)
    for phase, items in rows.items():
        for group, rr in scopes(items, lambda x:CASES[x['i']]):
            for k in range(21):
                states=[r['trace'][k] for r in rr]
                pos,center,shape=[mean(s[key]**2 for s in states) for key in ('pose','center','shape')]
                assert pos-center-shape>=-.002
                profiles.append(dict(arm=phase,pdb=group,k=k,n=len(rr),below2=sum(s['pose']<2 for s in states),
                    pose2=pos,center2=center,shape2=shape,remaining2=pos-center-shape,
                    cur_deep=mean(r['path']['per_step_deep'][k-1] for r in rr) if k else None,
                    cur_ratio=mean(r['path']['node_gap'][k] for r in rr),
                    folds=sum(r['path']['fold_frames'][k]>0 for r in rr)))
            for l,h in ((0,5),(5,14),(14,19),(19,20),(0,20)):
                turns=[v for r in rr for v in r['turn']['steps'][l:h]]
                intervals.append(dict(arm=phase,pdb=group,from_k=l,to_k=h,n=len(rr),
                    arc_deg=sum(t['deg'] for t in turns)/len(rr),turn_gain=sum(t['improvement'] for t in turns)/len(rr),
                    turn_better=sum(t['improvement']>1e-5 for t in turns),turn_n=len(turns),
                    deep=mean(sum(r['path']['per_step_deep'][l:h]) for r in rr),
                    pose_gain=mean(r['trace'][l]['pose']-r['trace'][h]['pose'] for r in rr),
                    entered=sum(r['trace'][l]['pose']>=2>r['trace'][h]['pose'] for r in rr),
                    exited=sum(r['trace'][l]['pose']<2<=r['trace'][h]['pose'] for r in rr)))
    table('motion_by_stage.csv',intervals);table('motion_by_node.csv',profiles)
    groups={}
    for name, subset in scopes(fates, lambda r:r['joint']):
        groups[name]=dict(n=len(subset),**{k:sum(v[k] for v in subset) for k in
            ('pose_better','f1_worse','angle_worse','probe_worse','integral_better','new_long','fixed_long','kept_long',
             'new_angle','fixed_angle','new_probe','fixed_probe','hit_kept','hit_lost','hit_gain')},
             pose_better_f1_worse=sum(r['pose_better'] and r['f1_worse'] for r in subset),
             pose_better_angle_worse=sum(r['pose_better'] and r['angle_worse'] for r in subset))
    return groups


def proxy_check(read):
    source=HERE/'post_job01/proxy.json'
    meta=json.loads(source.read_bytes())
    assert meta['code']==hashlib.sha256((HERE/'post_terminal.py').read_bytes()).hexdigest()
    assert meta['scored']==hashlib.sha256((HERE/'job01/scored.json').read_bytes()).hexdigest()
    assert meta['network_calls']==meta['updates']==0 and max(meta['spread'].values())<.0005
    assert meta['plan']==read('fit/complete.json')['plan']
    rows=meta['data'];items=[];curves=[]
    assert len(rows)==len({(r['arm'],r['index']) for r in rows})==120
    for r in rows:
        scored=read('scores/{}/{:02d}.json'.format(r['arm'],r['index']))
        assert all(r[k]==scored[k] for k in ('sha','arm','seed','joint','pb','ca','ca_inner','pp_inner'))
        assert len(r['profile'])==21 and r['pdb']==CASES[scored['i']]
    for arm in ('parent','tuned'):
        data=[r for r in rows if r['arm']==arm]
        for name,part in scopes(data,lambda r:r['pdb']):
            assert len(part)==(60 if name=='ALL' else 10)
            items.append(dict(arm=arm,pdb=name,n=len(part),chain_active=sum(r['chain']>0 for r in part),
                gap_active=sum(r['gap_term']>0 for r in part),pb_fail=sum(not r['pb'] for r in part),
                discrepancy=sum((r['gap_term']>0)==r['pb'] for r in part),
                **{k:mean(r[k] for r in part) for k in ('end','chain','pose_term','gap_term','contact_term','rec_term','internal_term')}))
            for k in range(21):
                values=[r['profile'][k] for r in part]
                curves.append(dict(arm=arm,pdb=name,k=k,n=len(part),all_six_active=sum(v['low']>1e-8 for v in values),
                    **{stat:mean(v[stat] for v in values) for stat in ('low','mean','high')}))
    table('post_job01/end_components.csv',items)
    table('post_job01/angle_profile.csv',curves)
    print('proxy', [r for r in items if r['pdb']=='ALL'])


def main():
    archive=HERE/'job01_evidence.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==sys.argv[1]
    with zipfile.ZipFile(archive) as z:
        def read(key):return json.loads(z.read('job01/'+key))
        assert read('cpu_exit.json')['code']==0 and read('scored.json')['n']==120
        out=dict(archive=sys.argv[1],learning=learning(read),modules=module_changes(read),tradeoffs=movement(read))
        save('diagnostics.json',json.dumps(out,indent=2,allow_nan=False).encode())
        print(out['learning']['exposure'][0],out['modules']['top_layers'],out['tradeoffs']['ALL'])
        if (HERE/'post_job01/proxy.json').exists():proxy_check(read)


if __name__=='__main__':main()
