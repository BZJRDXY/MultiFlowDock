"""Match every submitted output to the individual motion supervised by its two sides."""
import math,itertools,gzip,os,csv,subprocess,fcntl
from collections import Counter,defaultdict
from statistics import mean,median
from c1core import *
from c1loss import SCALE,COEFF,plan
from c1solve import UNIT
from c1status import HEADS,logs,span


def div(a,b):return a/b if b else None
def avg(v):return mean(v) if v else None
def phase(k):return '0-4' if k<5 else '5-13' if k<14 else '14-18' if k<19 else '19'
def bucket(vals,key,func):
    d=defaultdict(list)
    for r in vals:d[str(r[key])].append(r)
    return {k:func(g) for k,g in d.items()}


def load_labels():
    a=plan();labels={};guards=[]
    for p,row in enumerate(a['bank']):
        meta=read(R/f'labels/{p}.json');f=Path(row['file']);assert row['sha']==sha(f)==meta['sha']
        packet=rt.load_st(f);cases=packet['examples'];path=packet['path'];i=path['i']
        for u in meta['rows']:
            if not u['accepted']:continue
            example=cases[u['key']];k=int(u['key'].split('_')[-1]);axes=sorted(example['axes'],key=lambda x:x[0])
            assert axes==sorted(map(tuple,u['axes']),key=lambda x:x[0])
            h=.025 if not k else .05;times=Counter(j for j,n in axes);data=[];affected=set(axes)
            for sign,((q,v),stats) in enumerate(zip(example['sides'],u['stats'])):
                for j,vel in enumerate(v):
                    delta=vel-path['v'][j][k]
                    if len(delta):assert all((j,idx) in affected for idx in torch.where(delta.reshape(len(delta),-1).abs().amax(-1)>1.e-5)[0].tolist())
                d=stats['local_delta']
                guards.append(dict(key=u['key'],kind=u['kind'],arm=sign,pdb=CASES[i],k=k,stage=phase(k),
                    rho=stats['rho'],improved=stats['improved'],changes=d,worse=any(x<-.01 for x in d),
                    ctrl=stats['ctrl'],after=stats['err_to_ref'],executed_change=stats['actual_delta']))
            for j,ix in axes:
                x,y=[v[j][ix].double() for q,v in example['sides']];d=x.numel()
                r=(x-y)*(h/SCALE[j]);y2=float(r.square().sum());q=math.sqrt(y2)*SCALE[j]/2
                cap=UNIT[j]*h/.05;energy=y2/(4*d);norm=4*d*len(times)*times[j]
                ratio=q/cap;factor=180/math.pi if j in (1,2,4,5) else 1.
                data.append(dict(key=u['key'],p=p,i=i,pdb=CASES[i],seed=path['seed'],axis=HEADS[j],j=j,ix=ix,k=k,stage=phase(k),
                     kind=u['kind'],scale='joint' if u['kind']=='joint' else 'large' if u['large'] else 'small',
                     dim=d,y2=y2,normalizer=norm,energy=energy,target=q*factor,cap=cap*factor,ratio=ratio,
                     excess=ratio>1.001,floor=max(0.,1.-1/ratio)**2 if ratio else 0.,label_asymmetry=u['stats'][0]['rho']!=u['stats'][1]['rho']))
            labels[u['key']]=data
    assert set(labels)==set(a['active'])
    return labels,guards


def restrictions(g):
    e=sum(z['y2']/z['normalizer'] for z in g)
    return dict(n=len(g),groups=len(set(r['key'] for r in g)),axes=len(set((r['i'],r['j'],r['ix']) for r in g)),
        beyond=sum(r['excess'] for r in g),beyond_energy=div(sum(z['y2']/z['normalizer'] for z in g if z['excess']),e),
        null_energy=e,conditional_floor=div(sum(z['floor']*z['y2']/z['normalizer'] for z in g),e),
        median_ratio=median(z['ratio'] for z in g),max_ratio=max(z['ratio'] for z in g),asymmetric=sum(z['label_asymmetry'] for z in g))


def guard_summary(rows):
    return dict(n=len(rows),improved=sum(z['improved'] for z in rows),worse=sum(z['worse'] for z in rows),
       worsened_by_proxy=[sum(q<-.01 for q in x) for x in zip(*(r['changes'] for r in rows))],
       zero_retention=sum(z['rho']==0. for z in rows),ctrl=mean(z['ctrl'] for z in rows),
       after=mean(z['after'] for z in rows),displacement=mean(z['executed_change'] for z in rows))


def teacher(labels,guards):
    flat=sum(labels.values(),[])
    out=dict(total=restrictions(flat),guards=guard_summary(guards),joint_groups=sum(len(z)>1 for z in labels.values()),
          guard_kind=bucket(guards,'kind',guard_summary),guard_stage=bucket(guards,'stage',guard_summary))
    for key in ('axis','kind','scale','stage','pdb'):out[key]=bucket(flat,key,restrictions)
    return out


def measured(rows,labels):
    data=[];clean=[];grads=[];cap=[];terms=[];max_err=0.
    for v in rows:
        s=v['step'];norm=v['preclip'];clip=min(1.,1/(norm+1.e-6));all2=(norm*clip)**2
        heads={k:(val*clip)**2 for k,val in v['heads'].items()};joint={k:val**2 for k,val in v['branch'].items()}
        residual=all2-sum(heads.values())-sum(joint.values());assert residual>-.0001
        grads.append(dict(step=s,preclip=norm,scale=clip,heads=sum(heads.values()),joint=sum(joint.values()),rest=residual,
                         **{'head.'+k:x for k,x in heads.items()},**{'joint.'+k:x for k,x in joint.items()}))
        w={k:COEFF[k]*val*(1. if k=='clean' else min(s/20,1.)) for k,val in v['terms'].items()}
        assert math.isclose(sum(w.values()),v['total'],rel_tol=1.e-5,abs_tol=1.e-6)
        terms.append(dict(update=s,**w))
        for u in v['rows']:
            slot=u['slot'];p,c,k=[slot[t] for t in ('p','c','k')];key=f'{p}_{c}_{k}'
            if slot['kind']=='T':
                clean.append(dict(p=p,k=k,stage=phase(k),cycle=c,pdb=CASES[u['i']],step=s,
                                 total=sum(u['heads']),**dict(zip(HEADS,u['heads']))))
            if not u.get('axes'):continue
            target=labels[key];loss=0.
            assert [[z['j'],z['ix']] for z in target]==sorted(u['axes'],key=lambda v:v[0])
            for z,(dot,y2,v2) in zip(target,u['dot'],strict=True):
                assert math.isclose(y2,z['y2'],rel_tol=5.e-5,abs_tol=1.e-7),(key,z,y2)
                err=max(0.,y2+v2-2*dot);loss+=err/z['normalizer']
                gain=div(dot,y2);ratio=div(err,y2);orth=max(0.,v2-(dot**2/y2 if y2>0 else 0.))
                data.append(dict(**z,step=s,epoch=(s+5)//6,quarter=(s-1)//150+1,cycle=c,dot=dot,pred2=v2,
                    weight=COEFF['response']*min(1.,s/20)/(v['den']['response']*z['normalizer']),
                    err=err,gain=gain,relative=ratio,orth=orth,better=err<y2,measurable=y2>1.e-10,
                    direction=div(dot,math.sqrt(y2*v2)),amplitude=math.sqrt(v2/y2) if y2 else None))
            max_err=max(max_err,abs(loss-u['terms']['response']))
            assert math.isclose(loss,u['terms']['response'],abs_tol=1.e-5,rel_tol=1.e-4),(loss,u['terms'])
            if 'proposals' in u:
                for j,prop in enumerate(u['proposals']):
                    cap.append(dict(step=s,stage=phase(k),kind=target[0]['kind'],position='center' if j==0 else 'side',
                             request=prop['b'],linear=prop['linear'],iterations=prop['solve'][-1],
                             residual=prop['solve'][0],edges=prop['edges'],**dict(zip(HEADS,prop['delta']))))
    return dict(axes=data,anchors=clean,grads=grads,weighted=terms,proposal=cap,max_loss_error=max_err)


def response(g):
    g=[r for r in g if r['measurable']]
    if not g:return dict(n=0)
    def ss(k):return sum(q[k]/q['normalizer'] for q in g)
    y=ss('y2');e=ss('err');p=ss('pred2');proj=ss('dot')
    weighted=sum(q['weight']*q['y2'] for q in g);cost=sum(q['weight']*q['err'] for q in g)
    return dict(n=len(g),examples=len(set(r['key'] for r in g)),axes=len(set((r['i'],r['j'],r['ix']) for r in g)),
            weighted_target=weighted,weighted_sse=cost,weighted_ratio=cost/weighted,
            weighted_beyond=sum(q['weight']*q['y2'] for q in g if q['excess'])/weighted,
            weighted_floor=sum(q['weight']*q['y2']*q['floor'] for q in g)/weighted,
            target=y,sse=e,vs_flat=e/y,parallel_slope=proj/y,pred_relative=math.sqrt(p/y),orthogonal=ss('orth')/y,
            per_axis_median=median(x['relative'] for x in g),positive=sum(x['dot']>0 for x in g),
            better=sum(x['better'] for x in g),weak=sum(x['amplitude']<.1 for x in g),opposite=sum(x['dot']<0 for x in g))


def means(g):return {k:avg([v[k] for v in g]) for k in g[0] if k!='step' and isinstance(g[0][k],(int,float))}


def window(data,rows,a,b):
    def selected(k):return [x for x in data[k] if a<x['update' if k=='weighted' else 'step']<=b]
    axes=selected('axes');grad=selected('grads');proposal=selected('proposal');contrib=selected('weighted')
    assert len(grad)==len(contrib)==b-a
    groups={k:bucket(axes,k,response) for k in ('axis','stage','pdb','scale','kind','excess')}
    weight={k:mean(v.get(k,0.) for v in contrib) for k in COEFF}
    assert math.isclose(weight['response']*(b-a),sum(x['weight']*x['err'] for x in axes),rel_tol=1.e-4,abs_tol=1.e-5)
    return dict(start=a,end=b,measured=span(rows[a:b]),relative=response(axes),**groups,
                grad=means(grad),weighted=weight,proposal=means(proposal) if proposal else None,
                by_position=bucket(proposal,'position',means),by_phase=bucket(proposal,'stage',means),
                anchor_errors=means(selected('anchors')) if selected('anchors') else {})


def anchors(data):
    by_id={(r['p'],r['k']):r for r in data if not r['cycle']}
    paired=[]
    for x in data:
        if not x['cycle']:continue
        y=by_id[x['p'],x['k']]
        paired.append(dict(first=y,second=x,pdb=y['pdb'],stage=y['stage']))
    def stats(g):
        results={}
        for k in ['total',*HEADS]:
            old=[q['first'][k] for q in g];new=[q['second'][k] for q in g]
            results[k]=dict(n=len(g),improved=sum(x>y for x,y in zip(old,new)),early=avg(old),late=avg(new),
                            early_median=median(old),late_median=median(new),ratio=div(sum(new),sum(old)))
        return results
    return dict(pairs=len(paired),all=stats(paired) if paired else {},pdb=bucket(paired,'pdb',stats),stage=bucket(paired,'stage',stats))


def compressed(path,obj):
    if path.exists():return
    tmp=path.with_name('.'+path.name+str(os.getpid()))
    with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=5) as stream:json.dump(obj,stream,allow_nan=False,separators=(',',':'))
    os.link(tmp,path);tmp.unlink()


def extract(job,labels,n):
    out=job/'tracking';all_arms={};events={}
    for arm in 'AB':
        rows=logs(job,arm)[:n];assert [r['step'] for r in rows]==list(range(1,n+1))
        obs=measured(rows,labels);events[arm]=obs
        all_arms[arm]=dict(total=window(obs,rows,0,n),blocks=[window(obs,rows,j,j+30) for j in range(0,n,30)],
                           quarter=[window(obs,rows,j,j+150) for j in range(0,n-149,150)],
                           anchor=anchors(obs['anchors']),max_loss_error=obs['max_loss_error'])
        print(n,arm,'latest',all_arms[arm]['blocks'][-1]['relative'],'error',obs['max_loss_error'],flush=True)
    if n==600:compressed(out/'all_training_events.json.gz',events)
    publish(out/f'analysis_{n:03d}.json',dict(n=n,stats=all_arms,at=time.time(),version=sha(Path(__file__))))


def analyze(job,once):
    with (job/'tracking/analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);t=time.monotonic();out=job/'tracking'
        labels,guards=load_labels();info=teacher(labels,guards)
        frozen(out/'teacher.json',info);compressed(out/'teacher_details.json.gz',dict(labels=labels,guards=guards))
        print('teacher',info['total'],info['guards'],flush=True)
        while True:
            n=min(len(list((job/'train'/arm/'steps').glob('*.json'))) for arm in 'AB')//30*30
            if n>0 and not (out/f'analysis_{n:03d}.json').exists():extract(job,labels,n)
            if once or n==600 or (job/'error.json').exists():break
            if time.monotonic()-t>22000:raise TimeoutError('missing step receipts')
            time.sleep(45)


if __name__=='__main__':
    mode,name=sys.argv[1:];job=R/name
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and job.parent==R and (job/'tracking').is_dir()
    if mode=='start':
        with (job/f'analysis_{time.time_ns()}.log').open('xb') as fp:
            proc=subprocess.Popen([sys.executable,'-Bu',str(P/'c1analysis.py'),'watch',name],cwd=P,stdin=subprocess.DEVNULL,
                                  stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            print(proc.pid,fp.name)
    elif mode in ('once','watch'):analyze(job,mode=='once')
    else:raise ValueError(mode)
