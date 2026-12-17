"""Independent analysis of the two studies from receipts. No model forward or updates."""
from pathlib import Path
from statistics import mean,median
from collections import Counter
import json,csv,hashlib,tarfile,math
D=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
    if not rows:return
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def load():
    f=D/'direct_and_bridge.tar.gz';assert sha(f.read_bytes())==(D/'direct_and_bridge.sha256').read_text().strip().lower()
    files={};docs={}
    with tarfile.open(f)as t:
        for rec in t:
            assert rec.isfile() and rec.name not in files
            b=t.extractfile(rec).read();k=rec.name
            if k=='receipt_data.json':meta=json.loads(b);continue
            files[k]=sha(b)
            if k.startswith('src/') and (D/k[4:]).is_file():assert (D/k[4:]).read_bytes().replace(b'\r\n',b'\n').strip()==b.replace(b'\r\n',b'\n').strip(),k
            if k.endswith('.json') and ('official/' not in k or k.endswith('/PLIF.json')):docs[k]=json.loads(b)
    assert files==meta['sha'] and len(meta['server_assets'])==43
    print('verified',len(files),'server assets',len(meta['server_assets']))
    return docs,meta
def study2(q):
    items=[];events=[]
    fields=('pose','pb','joint','recall','n','tp','f1','integral','bridge_arc','after_arc','peak','peak_after','min_ratio','deep','max_err','prot_err_at_join','remaining','failures')
    for key in sorted(q):
        s=q[key];a=s['out']['auto'];b=s['out']['first'];d=s['out']['full']
        assert s['key']==key and a['pb']==s['before'] and a['pb']==b['pb']
        assert d['controlled']==s['n'] and d['remaining']==20-s['k']-s['n']
        assert d['prot_err_at_join']<.0005 and s['rerun_error']<.0005
        h={n:s[n] for n in ('key','pdb','s','arm','k','n','accepted','rerun_error')}
        h.update(released=d['remaining']>0,originally_failed=not a['pb'],restored=not a['pb'] and d['joint'],lost=a['joint'] and not d['joint'])
        for mode,r in s['out'].items():
            assert math.isclose(r['recall'],r['tp']/r['n']) and r['max_err']<.0005
            h.update({mode+'_'+k:r[k] for k in fields})
            h[mode+'_lost_hits']=dict(Counter(a['hits'])-Counter(r['hits']))
            h[mode+'_more_hits']=dict(Counter(r['hits'])-Counter(a['hits']))
            for kind in ['ca','pp']:
                old=a['events'][kind];now=r['events'][kind]
                h[mode+'_'+kind+'_n']=len(now)
                h[mode+'_'+kind+'_severity']=sum(now.values())
                h[mode+'_'+kind+'_added']=len(now.keys()-old.keys())
                h[mode+'_'+kind+'_removed']=len(old.keys()-now.keys())
                if mode!='auto':
                    for atom in sorted(now.keys()|old.keys()):
                        if now.get(atom)==old.get(atom):continue
                        events.append(dict(key=key,mode=mode,family=kind,identity=atom,before=old.get(atom,0.),after=now.get(atom,0.),new=atom not in old,removed=atom not in now))
        items.append(h)
    save('handoff20',items);save('handoff_events',events)
    assert len(items)==20 and sum(not t['released']for t in items)==1 and sum(t['accepted'] for t in items)==13
    print('handoff, exact first matches',sum(t['rerun_error']==0 for t in items))
    subsets=[('all',items),('released',[t for t in items if t['released']]),('failed',[t for t in items if t['originally_failed']]),('kept',[t for t in items if t['accepted']]),('accepted_released',[t for t in items if t['accepted'] and t['released']])]
    for kind,subset in subsets:
        print(kind,len(subset),'distinct starts',len(set((r['pdb'],r['s'])for r in subset)),'rescues',sum(r['restored']for r in subset),'lost',sum(r['lost']for r in subset))
        for mode in ('auto','first','full'):
            print(mode,sum(t[mode+'_joint'] for t in subset),sum(t[mode+'_joint'] and t[mode+'_recall']>=.5 for t in subset),
                  *[round(mean(t[mode+'_'+key]for t in subset),4) for key in ('pose','recall','pp_severity','ca_severity','integral','peak')])
    for t in items:
        if t['originally_failed'] or t['lost'] or not t['released']:
            print(t['key'],'released',t['released'],'accepted',t['accepted'],'k,n',t['k'],t['n'],'results',
              [(t[m+'_joint'],round(t[m+'_min_ratio'],4),t[m+'_tp'],round(t[m+'_ca_severity'],1),round(t[m+'_pp_severity'],1)) for m in ('auto','first','full')])
    return items
def analyze(z,meta):
    get=lambda a:z['run/'+a+'.json']
    direct=get('direct')['rows'];ledger=get('screened')
    assert ledger['schedule'] and len(direct)==12 and len(set(q['goal']for q in direct.values()))==4
    assert max(max(q[k]for k in ('end_error','raw','error','inter','original_goal_error')) for q in direct.values())<.0005
    save('Ed12',[{k:v for k,v in q.items()if k!='h'}for q in direct.values()])
    print('Ed-G',max(t['end_error'] for t in direct.values()),max(t['error']for t in direct.values()))
    p='runs/fit50/A/'
    assert get('qualified')['initial']==z['compare/fit50/G/parent_0.json']==get(p+'parent_0')==get(p+'parent_1')
    for k in range(2):
        qa=get(f'runs/pairedQA/A/qualification_{k}')
        assert qa['logs']==z[f'compare/pairedQA/G/qualification_{k}.json']['logs']
    assert get(p+'first_0')['state']==get(p+'first_1')['state']
    assert get(p+'complete')['updates']==200 and get(p+'complete')['seen']==1200 and not get(p+'complete')['recovered']
    steps=[];slots=[];probes=[]
    for j,(e,ix,grp) in enumerate(ledger['schedule'],1):
        a=get(p+f'steps/{j:03d}');g=z[f'compare/G/steps/{j:03d}.json']
        assert a['step']==g['step']==j and a['epoch']==g['epoch']==e and a['optimizer']==g['optimizer']==385675+j and a['seen']==g['seen']==6*j
        assert len(a['samples'])==len(g['samples'])==len(grp)==6
        for t,u,v in zip(grp,a['samples'],g['samples']):
            assert all(t[k]==u[k]==v[k]for k in ('i','s','j','k','t'))
            assert not u['active'] and not v['active']
            r=direct[str(t['i'])+'_'+str(t['s'])]
            assert u['inputs']==r['h'][str(t['k'])+'_'+str(t['j'])]
            if t['t']==0:assert u['inputs']==v['inputs']
            slots.append(dict(epoch=e,update=j,**t,same_input=u['inputs']==v['inputs'],same_velocity=u['labels']==v['labels'],A=u['loss'],G=v['loss']))
        steps.append(dict(epoch=e,update=j,optimizer=a['optimizer'],A=mean(t['loss']for t in a['samples']),G=mean(t['loss']for t in g['samples']),preclip=a['preclip'],delta=a['delta'],wall=a['wall']))
    assert len(steps)==200 and len(slots)==1200
    save('updates200',steps);save('slots1200',slots)
    print('same input',sum(t['same_input']for t in slots),'same velocity',sum(t['same_velocity']for t in slots))
    for arm in ('A','G'):
        print('loss',arm,mean(t[arm]for t in steps[:40]),mean(t[arm]for t in steps[-40:]))
        for e in (0,10,25,50):
            r=sum([(get(p+f'response_{e}_{j}')if arm=='A' else z[f'compare/G/response_{e}_{j}.json'])for j in range(2)],[])
            assert len(r)==12
            probes.append(dict(arm=arm,epoch=e,**{h+'_'+a:mean(t[h][a] for t in r)for h in ('clean','perturbed')for a in ('lig','prot')}))
    save('fixed_probes',probes)
    report=get('report')
    arms={k:get(k+'_prior')for k in ('parent','G','D')}
    arms.update(A=get('k10_A_scores'),M=z['compare/previous_M.json'])
    assert len({t['q0']for t in ledger['evaluation']})==40
    tests={(t['i'],t['seed']):t for t in ledger['evaluation']}
    assert not set(t['q0']for t in tests.values())&set(t['start']for t in direct.values())
    allrows=[];systems=[]
    for arm,rows in arms.items():
        assert len(rows)==40 and len({t['q0']for t in rows})==40
        for r in rows:
            t=tests[r['i'],r['s']]
            assert t['q0']==r['q0'] and t['tape']==r['tape'] and r['arm']==arm and r['decoder']=='oxygen'
            assert r['joint']==(r['pb'] and r['pose']<2) and r['replay']<.0005
            if arm=='A':assert r['checkpoint']==get(p+'complete')['model'] and r['file_sha']==get(p+'epoch50')['digest']
            prefix=('run' if arm=='A' else 'compare')+f"/s{r['i']}/k10_{arm}/{r['i']}_{r['s']}_oxygen/"
            native=z[prefix+'native_events_vs_apo_holo.json']['records']
            pl=z[prefix+'official/PLIF.json']
            assert pl['status']=='MEASURED' and pl['true_positive']==sum(r['hits'].values())
            for label,fam in [('pp','native/clashscore2'),('ca','native/bond_angle/mp_angles')]:
                rec,=[a for a in native if a['reference']=='holo' and a['family']==fam]
                assert rec['status']=='MEASURED'
                ids={v['event_id']:v['absolute']for v in rec['events'] if v['predicted']and v['new']and(label=='pp' or v['connecting_backbone'])}
                assert set(ids)==set(r[label+'_new_ids']) and math.isclose(sum(ids.values()),r[label+'_severity_new'],abs_tol=1e-6)
            recall=pl['count_recall']
            allrows.append(dict(arm=arm,q=t['number'],**{k:r[k]for k in ['pdb','s','q0','uid','build','pose','pb','S2','joint','pp','angle','pp_severity_new','ca_severity_new','f1','hits','R5','side','replay','checkpoint','failed_pb']},
                tp=pl['true_positive'],reference=pl['native_count'],recall=recall,half=r['joint'] and recall>=.5,full=r['joint'] and recall>=1.,**{k:r['summary'][k]for k in ['joint_arc_integral','pl_arc_integral','deep_per_20','peak','longest','residue_longest','global_roughness','local_roughness','min_ratio_end']}))
        for i in ['5E13','8DCV','5LPB','4B1L','ALL']:
            x=[t for t in allrows if t['arm']==arm and i in ['ALL',t['pdb']]]
            assert len(x)==(40 if i=='ALL'else 10)
            h=dict(arm=arm,pdb=i,n=len(x),**{k:sum(t[k]for t in x)for k in ['joint','pb','S2','tp','reference','half','full']},
                  **{k:mean(t[k]for t in x)for k in ['pose','pp','angle','pp_severity_new','ca_severity_new','recall','f1','R5','side','joint_arc_integral','pl_arc_integral','deep_per_20','peak','longest','residue_longest','global_roughness','local_roughness','min_ratio_end']})
            systems.append(h)
            if arm in ['A','G'] or i=='ALL':print(arm,i,h['joint'],h['half'],h['full'],*[round(h[k],3) for k in ['pose','f1','pp_severity_new','ca_severity_new','joint_arc_integral']])
    save('all200',allrows);save('systems',systems)
    for arm,pairs in report['pairs'].items():
        print(arm,pairs['saved'],pairs['lost'],pairs['retained'],pairs['arc_drop_equal_systems'])
        save(arm+'_paired',pairs['paired'])
    print('G versus A',report['pairs']['A_to_G']['system'],report['predeclared'])
    q=get('verified_resume');first=q['first']
    assert first['update']==q['stop']['new_updates']+1 and first['first_slot']==q['stop']['slot'] and first['new_skips']==q['stop']['new_skips']
    assert [r['gpu']for r in first['samples']]==[4,5,7] and q['expected']==[{k:t[k]for k in ['UID','id','build_uid']}for t in first['samples']]
    print('TRUNK',first['update'],q['stop'],meta['trunk'])
    return study2({k:get('bridge_scores/'+k) for k in get('bridge_done')['files']})
if __name__=='__main__':analyze(*load())
