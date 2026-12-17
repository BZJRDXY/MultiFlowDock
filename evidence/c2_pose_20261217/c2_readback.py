"""Verify the transferred archive; compile matched outcome/trajectory and gradient tables locally."""
import csv, hashlib, io, json, math, sys, zipfile
from collections import Counter
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
CASES={1014:'4TU4',1118:'7RWO',1039:'2FLH',1074:'2P7G',1083:'5AKW',1108:'8D0E'}


def save(name,data):
    target=HERE/name
    if target.exists():
        if target.read_bytes()!=data:raise ValueError(f'pre-existing file differs: {name}')
        return
    target.parent.mkdir(exist_ok=True,parents=True)
    with target.open('xb') as f:f.write(data)


def table(name,rows):
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows);save(name,out.getvalue().encode('utf-8-sig'))


def flatten(r):
    steps=r['turn']['steps'];trace=r['trace'];path=r['path']
    assert len(steps)==20 and len(trace)==21
    status='miss' if not r['position'] else 'PB_fail' if not r['pb'] else 'low_recall' if not r['joint50'] else 'joint50'
    fields=['position','pb','joint','joint50','joint100','pose','center','f1','recall','orientation_gap','gap',
            'fold','ca_inner','pp_inner','ca_severity','pp_severity','r5','side','chi','bond']
    out={k:r[k] for k in fields}
    for key in ('pp','ca'):
        z=r[key+'_zones'];assert abs(z['R5']+z['boundary']-r[key+'_inner'])<1e-5
        for region in ('R5','boundary'):out[key+'_'+region]=z[region]
        out[key+'_outer']=r[key+'_severity']-r[key+'_inner']
    for key in ('deep_per_20','joint_arc_integral','residue_longest','res_recur','late','tail','fold_any','ligand_roughness'):
        out[key]=path[key]
    return dict(status=status,**out,shape=trace[-1]['shape'],arc=r['turn']['arc'],net=r['turn']['net'],
                terminal_gain=r['turn']['improvement'],good_turns=sum(x['improvement']>1.e-5 for x in steps),
                first_hit=next((k for k,v in enumerate(trace) if v['pose']<2),None),
                failed_pb='|'.join(r['fail_pb']),native_hits=sum(r['hits'].values()))


def by_candidate(read):
    pairs=read('paired.json');assert len(pairs)==60
    overview=[];by_step=[];grouped=[];fates=Counter()
    for j,pair in enumerate(pairs):
        row={key:pair[key] for key in ('index','pdb','seed','uid','q0','position','pb','joint','joint50','hit_lost','hit_gain','hit_kept')}
        source=[]
        for phase in ('parent','tuned'):
            r=read(f'scores/{phase}/{j:02d}.json');source.append(r)
            assert r['index']==j and r['arm']==phase and r['joint']==(r['position'] and r['pb'])
            assert r['position']==(r['pose']<2) and not r['problems'] and CASES[r['i']]==pair['pdb']
            assert all(r[k]==pair[k] for k in ('seed','index','uid','q0'))
            assert r['sha']==read(f'{phase}/cases/{j:02d}.json')['sha']
            row.update({phase+'_'+k:v for k,v in flatten(r).items()})
            for k,step in enumerate(r['turn']['steps']):
                trace=r['trace'][k+1];path=r['path']
                by_step.append(dict(pdb=pair['pdb'],seed=r['seed'],index=j,arm=phase,step=k+1,**trace,
                    turn_deg=step['deg'],benefit_A=step['improvement'],rot_actual_A=step['actual'],
                    rot_undone_A=step['without'],rot_reversed_A=step['reverse'],
                    deep=path['per_step_deep'][k],distance_ratio=path['node_gap'][k+1],folds=path['fold_frames'][k+1]))
        a,b=source
        assert a['tape']==b['tape'] and a['trace'][0]==b['trace'][0] and a['build']==b['build']
        fates[(row['parent_status'],row['tuned_status'])]+=1
        overview.append(row)
    table('cases.csv',overview);table('motions.csv',by_step)
    for group,rows in [('all',overview)]+[(k,[x for x in overview if x['parent_status']==k]) for k in ('miss','PB_fail','low_recall','joint50')]+[(k,[x for x in overview if x['pdb']==k]) for k in CASES.values()]:
        if not rows:continue
        for phase in ('parent','tuned'):
            fields=('pose','center','shape','terminal_gain','arc','net','good_turns','f1','recall','pp_inner','ca_inner',
                    'pp_outer','ca_outer','joint_arc_integral','residue_longest','late','tail','ligand_roughness')
            out={k:mean(x[phase+'_'+k] for x in rows) for k in fields}
            for k in ('position','pb','joint','joint50','joint100','native_hits','fold'):
                out[k]=sum(x[phase+'_'+k] for x in rows)
            grouped.append(dict(parent_group=group,arm=phase,n=len(rows),**out))
    table('breakdown.csv',grouped)
    print('flow',dict(fates))


def by_parameter(read):
    modules=[];tensors=[];steps=[]
    params=read('fit/parameters.json')
    assert len(set(k['name'] for k in params))==len(params) and sum(math.prod(k['shape']) for k in params)==73441713
    for n in range(1,601):
        item=read(f'fit/steps/{n:04d}.json')
        assert item['step']==n and item['seen']==n*6 and item['optimizer']==385675+n
        assert len(item['grad_postclip'])==794
        post=math.sqrt(sum(v*v for v in item['grad_postclip'].values()))
        assert abs(post-min(item['preclip'],1))<1e-4
        steps.append(dict(step=n,epoch=item['epoch'],loss=item['loss'],preclip=item['preclip'],postclip=post,
            terminal_n=item['end_count'],seconds=item['seconds'],**item['heads_preclip'],
            **{'post_'+k:v for k,v in item['rotation_postclip'].items()},
            **{'move_'+k:v for k,v in item['rotation_delta'].items()}))
    for ep in range(5,51,5):
        stats=read(f'tracking/modules_{ep:02d}.json');parts=read(f'tracking/tensors_{ep:02d}.json')
        assert stats['end']==ep*12 and stats['check']<1e-4 and list(parts)==[p['name'] for p in params]
        assert abs(sum(v['energy'] for v in parts.values())-1)<1e-5
        assert stats['source']==read(f'fit/epoch{ep:02d}.json')['signature']
        for group,entries,store in [('module',stats['groups'],modules),('tensor',parts,tensors)]:
            for k,v in entries.items():store.append(dict(epoch=ep,start_excl=stats['start'],end_incl=stats['end'],name=k,**v))
    table('steps.csv',steps);table('modules.csv',modules);table('tensors.csv',tensors)
    print('verified',len(steps),len(modules),len(tensors))


def main():
    file=HERE/'job01_evidence.zip'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==sys.argv[1]
    with zipfile.ZipFile(file) as z:
        manifest=json.loads(z.read('digests.json'))
        assert z.testzip() is None and len(z.namelist())==len(manifest)+1
        for k,h in manifest.items():
            assert hashlib.sha256(z.read(k)).hexdigest()==h
            if k.startswith('src/c2_'):assert hashlib.sha256((HERE/Path(k).name).read_bytes()).hexdigest()==h
        def read(k):return json.loads(z.read('job01/'+k))
        assert read('cpu_exit.json')['code']==0 and read('gpu_done.json')['trained']
        assert read('verified_resume.json')['first']['update']==read('trunk_stopped.json')['boundary']['new_updates']+1
        by_candidate(read);by_parameter(read)
        for key in manifest:
            if not key.startswith('job01/'):continue
            if len(key.split('/'))==2 or key.split('/')[-1] in ('exit.json','initial.json','verified_first.json','complete.json','epoch50.json','qa_0.json'):
                save(key,z.read(key))
        print('verified files',len(manifest))


if __name__=='__main__':main()
