"""Portable evidence export. No model evaluation, no optimizer and no GPU."""
import csv,io,zipfile,math
from c1analysis import *
from c1status import read


def cap_table(labels):
    data=[];a=plan()
    for s,(batch,den) in enumerate(zip(a['batches'],a['den']),1):
        for u in sum(batch,[]):
            if u['kind']!='T':continue
            k=u['k'];key=f"{u['p']}_{u['c']}_{k}"
            for z in labels.get(key,[]):
                w=.5*min(1.,s/20)/(den['response']*z['normalizer'])
                h=.025 if k==0 else .05;u2=8*(w*h/SCALE[z['j']])**2
                data.append(dict(**z,step=s,weight=w,null_response=w*z['y2'],conditional_min=w*z['y2']*z['floor'],
                                 grad_coeff=u2,null_grad2=u2*z['y2']))
    return data


def distribution(data):
    def stats(g):
        return {k:sum(x[k] for x in g) for k in ('null_response','conditional_min','null_grad2','grad2','actual','aligned','power') if k in g[0]} | dict(n=len(g),examples=len(set(x['key'] for x in g)))
    out={'total':stats(data)}
    for k in ('axis','kind','stage','scale','pdb','excess'):out[k]=bucket(data,k,stats)
    return out


def add_csv(z,name,rows):
    s=io.StringIO();keys=list(dict.fromkeys(k for r in rows for k in r))
    wr=csv.DictWriter(s,fieldnames=keys);wr.writeheader()
    for r in rows:
        wr.writerow({k:json.dumps(v,ensure_ascii=False) if type(v) in (tuple,list,dict) else v for k,v in r.items()})
    z.writestr(name,s.getvalue().encode('utf-8-sig'))


def add_json(z,name,data):z.writestr(name,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))


def extras(z,d,n,meta,complete):
    drift=[];checks=[];probes=[];summary=[]
    for t in range(60,n+1,30):
        f=d/'drift'/f'interval_{t:03d}.json';a=read(f)
        assert a['start']==(0 if t==60 else t-30) and a['end']==t and a['code']==sha(P/'c1drift.py')
        for key,x in a['rows'].items():
            scope,name=key.split(':',1);drift.append(dict(step_start=a['start'],step_end=t,scope=scope,name=name,**x))
        checks.append(dict(end=t,file=f.name,sha=sha(f)))
    add_csv(z,'motion.csv',drift)
    for f in sorted((d/'fixed').glob('B_*.json')):
        item=read(f);point=item['point']
        if point>n:continue
        assert item['model']==read(d.parent/'train/B'/f'epoch{point//6}.json')['model_sha']
        probes.append(item)
        for category,r in item['results'].items():
            keys=r['order']
            for module,g in r['gram'].items():
                grads={name:math.sqrt(max(0.,g[i][i])) for i,name in enumerate(keys)}
                dots={}
                for i,j in itertools.combinations(range(len(keys)),2):
                    a,b=keys[i],keys[j];dots['cos_'+a+'_'+b]=div(g[i][j],grads[a]*grads[b])
                total=math.sqrt(max(0.,sum(map(sum,g))))
                summary.append(dict(point=point,case=item['case'],k=item['k'],scale=category,name=module,
                                    combined=total,retention=div(total,sum(grads.values())),**grads,**dots))
    add_json(z,'probe.json',probes)
    if summary:add_csv(z,'probe.csv',summary)
    meta.update(probes=len(probes),drift=checks)
    meta['analysis_sources']={k:sha(P/k) for k in ['c1trace.py','c1moments.py','c1status.py','c1analysis.py','c1drift.py','c1probe.py','c1zero.py','c1report.py']}
    for f in sorted(d.glob('zero_*.json')):
        if int(f.stem[5:])<=n:
            assert read(f)['code']==meta['analysis_sources']['c1zero.py']
            z.write(f,f.name)
    if complete:
        assert (d/'zero_600.json').exists()
        assert len(probes)==12 and all(x['coverage'] for entries in meta['digests'].values() for x in entries)
        assert all({x['case'] for x in probes if x['point']==t}==set(CASES.values()) for t in (150,450))
        assert all(len(meta['digests'][a])==count for a,count in [('A',19),('B',20)])


def final_records(z,job,meta):
    assert not read(job/'report.json')['problems']
    pre=read(job/'preflight.json');launch=read(job/'infer/launch.json');turn=read(job/'turn.json')
    course=read(job/'course.json');assert turn['course']==sha(job/'course.json')
    assert pre['sha']==launch['code']==meta['training']['code']
    code={**pre['sha'],**read(job/'report.json')['files'],**meta['analysis_sources'],
          'c1course.py':course['code'],'c1turn.py':turn['code'],'source.py':turn['native']}
    assert all((P/key).is_file() and sha(P/key)==value for key,value in code.items())
    for f in sorted(P.glob('c1*.py')):code.setdefault(f.name,sha(f))
    for key in sorted(code):z.write(P/key,'source/'+key)
    meta['sources']=code
    for k in ['report.json','training_summary.json','pairs.json','verified_resume.json','trunk_stopped.json',
              'gpu_done.json','infer/launch.json','infer/exit.json','preflight.json','course.json','turn.json']:
        z.write(job/k,k)
    for k in ('bound.json','bank.json'):z.write(R/k,k)
    for k in ('schedule.json','evaluation.json'):
        assert sha(D/k)==(launch['eval'] if k=='evaluation.json' else pre['plan'])
        z.write(D/k,'manifest/'+k)
    identity=lambda r:tuple(r[k] for k in ('arm','index','seed','i','source'))
    assert len(turn['records'])==len(course['records'])==138
    assert list(map(identity,course['records']))==list(map(identity,turn['records']))
    by_arm={(r['arm'],r['index']):r for r in turn['records']};assert len(by_arm)==138
    for a in ('A','B','B0'):
        items=[]
        for i,task in enumerate(read(D/'evaluation.json')):
            f=job/'scores'/a/f'{i:02d}.json';v=read(f);r=by_arm[a[0],i]
            assert sha(f)==r['regions'][a]['sha'] and v['src']==r['source'] and v['arm']==a
            assert v['index']==i and all(v[k]==val for k,val in task.items()) and not v['problems']
            assert v['checkpoint']==read(job/'train'/a[0]/'epoch100.json')['model_sha']
            items.append(v)
        assert len(items)==60
        add_json(z,f'{a}/scores.json',items)
        add_csv(z,f'{a}/scores.csv',[{**{k:v for k,v in r.items() if k not in ('tape','extra','native','path')},**r.get('path',{})} for r in items])


def package(job,n,complete=False):
    d=job/'tracking';labels,guards=load_labels();all_rows=cap_table(labels)
    assert len(all_rows)==1428 and len({z['key'] for z in all_rows})==714
    study=read(d/f'analysis_{n:03d}.json');cap={(x['key'],x['j'],x['ix']):x for x in all_rows}
    meta=dict(n=n,at=time.time(),job=job.name,complete=complete,code=sha(Path(__file__)),
              full_schedule=distribution(all_rows),observed={},parts={},digests={},training=read(job/'train/launch.json'),
              teacher=read(d/'teacher.json'))
    file=job/('evidence_final.zip' if complete else f'evidence_{n:03d}.zip')
    temp=job/f'.evidence_{time.time_ns()}.zip';module_rows=[];tensor_rows=[];checks=[]
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        add_json(z,'analysis.json',study);add_csv(z,'teacher_axes.csv',all_rows);add_csv(z,'teacher_sides.csv',guards)
        for arm in 'AB':
            rows=logs(job,arm)[:n];assert len(rows)==n and rows[-1]['step']==n
            obs=measured(rows,labels);assert obs['max_loss_error']<.0001
            add_json(z,f'{arm}/steps.json',rows)
            for x in obs['axes']:
                key=(x['key'],x['j'],x['ix']);ref=cap[key];w=ref['weight']
                assert w==x['weight'] and x['step']==ref['step']
                x.update(null_response=ref['null_response'],conditional_min=ref['conditional_min'],null_grad2=ref['null_grad2'],
                         grad2=ref['grad_coeff']*x['err'],actual=w*x['err'],aligned=w*x['dot'],power=w*x['pred2'])
            meta['observed'][arm]=distribution(obs['axes'])
            meta['parts'][arm]=[distribution([x for x in obs['axes'] if j<x['step']<=j+30]) for j in range(0,n,30)]
            for key in ('axes','anchors','grads','weighted','proposal'):
                if obs[key]:add_csv(z,f'{arm}/{key}.csv',obs[key])
            for name in ('start_0','start_1','first_0','first_1','epoch0','epoch25','epoch50','epoch75','epoch100','complete'):
                if name.startswith('epoch') and int(name[5:])*6>n or name=='complete' and n<600:continue
                src=job/'train'/arm/(name+'.json')
                if src.exists():z.write(src,f'{arm}/{src.name}')
            prev=0;records=[]
            for f in sorted((d/arm).glob('modules_*.json')):
                m=read(f);end=m['end']
                if end>n:continue
                assert m['start']==prev and m['arm']==arm
                head=dict(arm=arm,step_start=prev,step_end=end)
                records.append(dict(**head,**{k:m[k] for k in ('model','old','new','coverage','code','observed','max_abs_error','max_rel_error')}))
                tensor=read(d/arm/f'tensors_{end:03d}.json')
                assert len(tensor)=={'A':798,'B':843}[arm]
                module_rows.extend(dict(**head,name=k,**v) for k,v in m['groups'].items())
                tensor_rows.extend(dict(**head,name=k,**v) for k,v in tensor.items())
                checks.extend(dict(**head,name=k,**v) for k,v in m['checks'].items());prev=end
            assert prev==n,('missing moment file',arm,n,prev)
            meta['digests'][arm]=records
        add_csv(z,'modules.csv',module_rows);add_csv(z,'tensors.csv',tensor_rows);add_csv(z,'crosschecks.csv',checks)
        extras(z,d,n,meta,complete)
        if complete:
            assert n==600 and (job/'verified_resume.json').exists() and read(job/'gpu_done.json')['count']==120
            final_records(z,job,meta)
        add_json(z,'meta.json',meta)
    with zipfile.ZipFile(temp) as chk:assert not chk.testzip()
    digest=sha(temp);os.link(temp,file);temp.unlink()
    print(file.name,file.stat().st_size,digest,'modules',len(module_rows),'tensors',len(tensor_rows))
    for k in ('total','scale','excess'):print(k,meta['full_schedule'][k])
    print('max validation gap',max(x['abs_error'] for x in checks))


if __name__=='__main__':
    name,n,*mode=sys.argv[1:];job=R/name;assert name.startswith('job') and job.parent==R and not os.environ['CUDA_VISIBLE_DEVICES']
    package(job,int(n),mode==['final'])
