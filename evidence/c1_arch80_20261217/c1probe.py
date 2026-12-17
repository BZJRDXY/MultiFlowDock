"""Fixed-state FP32 diagnostics of the readouts. Never loads a live module or steps an optimizer."""
from c1engine import L,m,predict
from c1core import *
from c1moments import group_names
from collections import defaultdict
import math,resource,subprocess,fcntl,gc

# Latest matched k per system with a joint and large singleton label at the same clean state.
PANEL=((2,19,0),(3,18,0),(7,19,0),(9,19,1),(12,17,1),(17,19,1))
CHECKS=(150,450)


def tensors(c,u,rows,axes,vs,den,s):
    h=.05*(1-u['f']);q,y=rows[0]
    clean,_=L.clean(c,q,vs[0],y)
    common,response,dots=L.paired(c,axes,rows[1:],vs[1:],h)
    terms=dict(clean=clean,common=common,response=response)
    if u['k']==19:
        terms['end']=sum(L.endpoint(c,*L.physical(c,q,v,y,h))[0] for (q,y),v in zip(rows,vs))
    else:
        terms['step']=L.step(c,axes,[L.physical(c,q,v,y,h) for (q,y),v in zip(rows[1:],vs[1:])])
    weighted={k:v*L.COEFF[k]*(1. if k=='clean' else min(1.,(s+1)/20))/den[k] for k,v in terms.items()}
    with torch.no_grad():
        check,log=L.objective(c,u,rows,axes,vs,den,s)
        assert torch.allclose(check,sum(weighted.values()),atol=2.e-6,rtol=1.e-5)
        log['weighted_terms']={k:float(v) for k,v in weighted.items()}
    return weighted,log


def gram(model,losses):
    params=[(n,p) for n,p in model.named_parameters() if n.startswith('joint.') or n.split('.')[0].endswith('_head')]
    keys=list(losses);grads=[]
    for k in keys:
        grads.append(torch.autograd.grad(losses[k],[v for n,v in params],retain_graph=True,allow_unused=True))
    actual=torch.autograd.grad(sum(losses.values()),[v for n,v in params],retain_graph=True,allow_unused=True)
    groups=defaultdict(lambda:torch.zeros(len(keys),len(keys),dtype=torch.float64));peak=0.;den=0.
    for j,(name,p) in enumerate(params):
        x=torch.stack([(g[j] if g[j] is not None else torch.zeros_like(p)).double() for g in grads])
        z=actual[j] if actual[j] is not None else torch.zeros_like(p)
        peak+=float((z-x.sum(0)).square().sum());den+=float(z.double().square().sum())
        def add(key,y):
            a=y.flatten(1);groups[key]+=a@a.T
        for k in group_names(name):add('all_readouts' if k=='all' else k,x)
        if name in ('joint.readout.2.weight','joint.readout.2.bias'):
            add('joint.request',x[:,:131]);add('joint.edge_price',x[:,131:])
    err=math.sqrt(peak/max(1.e-30,den))
    assert err<.002 and abs(float(groups['all_readouts'].sum())/den-1)<.004,err
    return dict(order=keys,relative_error=err,gram={k:v.tolist() for k,v in groups.items()})


def run_pair(model,a,cache,p,k,cycle):
    c=L.load(a,p,'cpu',cache);begin=time.monotonic();result={};memo={}
    for j,category in [(cycle,'joint'),(1-cycle,'large')]:
        s,u=next((t,v) for t,batch in enumerate(a['batches']) for v in sum(batch,[]) if v['kind']=='T' and (v['p'],v['k'],v['c'])==(p,k,j))
        rows,axes=L.group(c,u);assert len(rows)==3 and (len(axes)>1)==(category=='joint')
        vv=[];bb=[];proposal=[]
        for ix,(q,y) in enumerate(rows):
            # Freeze the center and random tape across the two disturbance types at each checkpoint.
            seed=202612170+p*200+k*5+ix
            if ix==0 and 'center' in memo:
                v,st,old=memo['center'];assert k20.state_hash(old,torch)==k20.state_hash(q,torch)
            else:
                v,st=predict(model,c,q,seed,True);assert not st.get('empty')
                if ix==0:memo['center']=(v,st,q)
            vv.append(v);bb.append(st['base'])
            proposal.append(dict(request=float(st['b'].norm(dim=-1).mean()),linear=float(st['linear'].norm(dim=-1).mean()),
               cost=float(st['price'].detach().mean()),low=float((st['price'].detach()<.30).float().mean()),
               high=float((st['price'].detach()>1.70).float().mean()),edges=len(st['b'])))
        den=a['den'][s];weighted,log=tensors(c,u,rows,axes,vv,den,s)
        with torch.no_grad():
            _,base=tensors(c,u,rows,axes,bb,den,s)
            _,flat,_=L.paired(c,axes,rows[1:],[bb[0],bb[0]],.05)
        result[category]=dict(slot=u,step=s+1,den=den,base=base,corrected=log,null_response=float(flat),proposal=proposal,
                              **gram(model,weighted))
        print(p,k,category,'elapsed',round(time.monotonic()-begin,1),'ratio',base['terms']['response']/float(flat),log['terms']['response']/float(flat),
              'relerr',result[category]['relative_error'],'peak MB',resource.getrusage(0).ru_maxrss//1024,flush=True)
    return dict(p=p,k=k,i=c.i,case=CASES[c.i],seconds=time.monotonic()-begin,results=result)


def probe(job,points,limit):
    assert not torch.cuda.is_available();d=job/'tracking'/'fixed';d.mkdir(exist_ok=True)
    with (d/'probe.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);a=L.plan();cache={};model=m.create('B','cpu')
        # Only differentiate the six heads and the joint readout downstream of the fixed features.
        forward=model.backbone.forward
        model.backbone.forward=torch.no_grad()(forward)
        torch.set_num_threads(6);t0=time.monotonic()
        for point in points:
            path=job/'train'/'B'/f'epoch{point//6}.json'
            while not path.exists():
                if (job/'error.json').exists() or (R/'STOP').exists() or time.monotonic()-t0>15000:return
                time.sleep(30)
            r=read(path);f=Path(r['file']);assert sha(f)==r['digest']
            packet=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
            assert packet['arm']=='B' and packet['step']==point and packet['plan']==L.PLAN
            model.load_state_dict(packet['model'],strict=True);assert r['model_sha']==rt.checksum(model.state_dict())
            for p,k,cycle in PANEL[:limit]:
                out=d/f'B_{point}_{p:02d}.json'
                if out.exists():
                    assert read(out)['code']==sha(P/'c1probe.py');continue
                if (job/'error.json').exists() or (R/'STOP').exists() or time.monotonic()-t0>15000:return
                record=run_pair(model,a,cache,p,k,cycle);gc.collect()
                publish(out,dict(**record,point=point,model=r['model_sha'],plan=L.PLAN,at=time.time(),code=sha(P/'c1probe.py')))
            print('finished',point,flush=True)


if __name__=='__main__':
    mode,name=sys.argv[1:];job=R/name
    assert job.parent==R and name.startswith('job') and (job/'tracking').is_dir() and not os.environ['CUDA_VISIBLE_DEVICES']
    if mode=='start':
        with (job/f'probe_{time.time_ns()}.log').open('xb') as fp:
            proc=subprocess.Popen([sys.executable,'-Bu',str(P/'c1probe.py'),'watch',name],cwd=P,stdin=subprocess.DEVNULL,
                                  stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            print(proc.pid,fp.name)
    elif mode=='watch':probe(job,CHECKS,len(PANEL))
    elif mode=='once':probe(job,CHECKS[:1],1)
    else:raise ValueError(mode)
