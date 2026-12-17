"""One state at a time; no backbone activation survives another graph's rotation cache."""
from c1core import *
import c1model as m
import c1loss as L


def predict(model,c,q,seed,trace=False):
    rt.seed(seed)
    return m.predict(model,c.orig,q,trace=trace)


def backward(model,c,u,den,s):
    rows,axes=L.group(c,u);seed=u['rng'];extra=[]
    if len(rows)==1:
        v=predict(model,c,rows[0][0],seed)
        loss,log=L.objective(c,u,rows,axes,[v],den,s);loss.backward()
    else:
        outputs=[]
        with torch.no_grad():
            for j,(q,y) in enumerate(rows):
                v,st=predict(model,c,q,seed+j,True)
                if st and not st.get('empty'):
                    extra.append(dict(solve=st['solve'].tolist(),edges=len(st['b']),
                        b=float(st['b'].norm(dim=-1).mean()),linear=float(st['linear'].norm(dim=-1).mean()),
                        delta=[float((x-y).norm()*.05) for x,y in zip(v,st['base'])]))
                outputs.append(tuple(x.detach().requires_grad_(True) for x in v))
                del st,v
        loss,log=L.objective(c,u,rows,axes,outputs,den,s);loss.backward()
        errors=[]
        for j,((q,y),teacher) in enumerate(zip(rows,outputs)):
            v=predict(model,c,q,seed+j)
            err=torch.stack([(x.detach()-t.detach()).abs().amax() for x,t in zip(v,teacher) if t.numel()]).amax()
            if not err<=1.e-5:raise ArithmeticError(('recompute failed',s,j,u,float(err)))
            errors.append(float(err))
            pairs=[(x,t.grad) for x,t in zip(v,teacher) if x.requires_grad and t.grad is not None]
            torch.autograd.backward(*zip(*pairs));del pairs,v
        log.update(recompute=errors,proposals=extra)
    return dict(slot=u,i=c.i,uid=c.uid,build=c.build,**log)


def branch_grads(model):
    if model.arm=='A':return {}
    return {name:float(torch.stack([p.grad.detach().square().sum() for p in layer.parameters() if p.grad is not None]).sum().sqrt())
            for name,layer in model.joint.named_children() if any(p.grad is not None for p in layer.parameters())}


def smoke():
    from common import locks,CARDS
    from contextlib import ExitStack
    with ExitStack() as stack:
        locks(stack,[6]);assert not torch.cuda.is_initialized()
        os.environ.update(CUDA_VISIBLE_DEVICES=CARDS[6],CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        assert torch.cuda.device_count()==1
        model=m.create('B','cuda');a=L.plan();cache={};test=[]
        for n,(p,k,kind) in enumerate([(9,19,'T'),(12,10,'T'),(0,0,'T'),(15,5,'S')]):
            c=L.load(a,p,'cuda',cache);model.zero_grad(set_to_none=True)
            if n==1:
                with torch.no_grad():model.joint.readout[-1].weight[:131].normal_(0,.0002)
            u=dict(kind=kind,k=k,f=.5 if k==0 else 0.,p=p,c=0,rng=998+n)
            start_time=time.time();log=backward(model,c,u,dict.fromkeys(L.COEFF,1),50)
            heads,norm=rt.reduce(model,1);branches=branch_grads(model)
            row=dict(p=p,slot=u,wall=time.time()-start_time,loss=log['weighted'],terms=log['terms'],heads=heads,norm=norm,branches=branches,
                     rec=log.get('recompute'),peak=torch.cuda.max_memory_allocated(),preview=log.get('proposals'))
            print('GPU6',n,row['wall'],row['loss'],norm,branches,row['peak'],flush=True)
            if n==0:assert all(max(z['delta'])==0 for z in log['proposals'])
            else:assert min(branches.values())>0
            test.append(row)
        publish(R/f'qa_{time.time_ns()}.json',dict(model=m.check(model),init=model.shared_hash,updates=0,tests=test))


if __name__=='__main__':smoke()
