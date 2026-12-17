"""Validate schedule, masked loss, target closure and gradients without training."""
from c2_freeze import *
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

def one(p):
    a=contract();c=load(a,p,'cpu',{});peak=0.;reverse=0.;maxerr=0.
    assert not c.examples
    for k in (0,10,19):
        u=next(u for b in a['batches'] for u in b if u['p']==p and u['k']==k)
        q,y,h=sample(c,u)
        actual=db.advance(c.x,q,y,h,c.idx)
        for attr in ('lig_atom_pos','prot_atom_pos'):
            err=float((getattr(actual,attr)-getattr(c.nodes[k+1],attr)).norm(dim=-1).max())
            maxerr=max(maxerr,err)
            assert err<.0005,(p,k,attr,err)
        pred=[v.detach().clone().requires_grad_(True) for v in y]
        loss,_=objective(c,u,q,y,h,pred)
        assert abs(float(loss.detach()))<1.e-7
        loss.backward()
        assert all(v.grad is None or (torch.isfinite(v.grad).all() and v.grad.abs().max()<1.e-5) for v in pred if v.numel())
        negative=turnover(q,-y[1],y[1],h)
        reverse+=float(negative)
        pred[1]=(-y[1]).detach().requires_grad_(True)
        val,_=objective(c,u,q,y,h,pred)
        val.backward()
        assert torch.isfinite(pred[1].grad).all()
        peak=max(peak,float(pred[1].grad.norm()))
        shift=NS(lig_atom_pos=q.lig_atom_pos+torch.tensor([5.,-3.,2.]))
        assert torch.allclose(turnover(shift,-y[1],y[1],h),negative,rtol=1e-4,atol=1e-5)
    assert reverse>0 and peak>0
    return dict(p=p,maxerr=maxerr,reverse=reverse,peak=peak)

if __name__=='__main__':
    a=contract()
    with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork')) as pool:
        r=list(pool.map(one,range(len(a['sources']))))
    report=dict(sha=sha(DEST/'full50.json'),tests=len(r)*3,maxerr=max(x['maxerr'] for x in r),
        updates=0,checks=r,code=sha(Path(__file__)))
    frozen(OUT/'cpu_labels.json',report)
    print('passed',report['tests'],report['maxerr'])
