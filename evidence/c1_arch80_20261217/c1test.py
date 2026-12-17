"""No optimizer updates. Exercise the real graph, zero initialization and nonzero VJP."""
from c1core import *
import c1model as m
from c1solve import Allocate
from c1graph import graph,topology,select_local_residues


def algebra():
    torch.manual_seed(701)
    a=torch.randn(5,3,7,dtype=torch.double);K=torch.randn(4,7,dtype=torch.double)
    edge=torch.triu_indices(5,5,1);i,j=edge;M=a[i]-a[j]
    out=[]
    for scale in [0.,.2]:
        w=torch.rand(10,dtype=torch.double).requires_grad_();r=torch.rand(7,dtype=torch.double).requires_grad_()
        b=(scale*torch.randn(10,3,dtype=torch.double)).requires_grad_();v=torch.randn(7,dtype=torch.double)
        z,_=Allocate.apply(a,K,edge,w,r,b,torch.arange(7))
        A=torch.einsum('eid,e,eik->dk',M,w,M)+K.T@K+.1*torch.diag(r)
        y=torch.linalg.solve(A,torch.einsum('eid,e,ei->d',M,w,b))
        def grads(x):return (x,*torch.autograd.grad(v@x,(w,r,b)))
        out.append(max(float((x-t).abs().max().detach()) for x,t in zip(grads(z),grads(y))))
    assert max(out)<1e-8;return out


def main():
    print('adjoint',algebra())
    model=m.create('B','cpu');print('model',m.check(model),model.shared_hash)
    c=context(1014,'cpu',{});x=c.x;t=topology(x);q=start(c,101)
    print('elements',t.radius[:t.nl].tolist(),x['prot_res_ids'][0][:2]);nl=t.nl
    a=torch.where(select_local_residues(x,q,c.site,12.)[t.res])[0];n=len(a)+nl+len(c.site)
    layout=(a,nl,len(c.site),0,torch.zeros(n,dtype=torch.long))
    v=tuple(torch.zeros_like(z) for z in [q.lig_translation,q.lig_translation,q.lig_torsion,q.prot_frame_translation_raw,q.prot_frame_rotation_raw,q.prot_chi])
    g=graph(x,q,c.site,v,layout,t);print('edge',g.edge.shape,len(g.x))
    raw=m.DynamicV2Output(*v,torch.randn(n,192),torch.randn(n,9,192));details=[]
    for nonzero in [False,True]:
        model.zero_grad(set_to_none=True)
        if nonzero:
            with torch.no_grad():model.joint.readout[-1].weight[:131].normal_(0,.002)
        corr,stats=model.joint(g,t,x,raw,model.prot_atom_input)
        print('solve',stats['solve'],stats['z'].shape)
        sum((u*torch.randn_like(u)).sum() for u in corr).backward()
        touched={name:float(sum(v.grad.abs().sum() for v in mod.parameters() if v.grad is not None)) for name,mod in model.joint.named_children()}
        assert touched['readout']>0 and all(torch.isfinite(u).all() for u in corr)
        delta=[]
        for j in range(6):
            u=list(v);u[j]=corr[j].detach();z=db.advance(x,q,u,.05,c.idx)
            key='lig_atom_pos' if j<3 else 'prot_atom_pos'
            delta.append(float((getattr(z,key)-getattr(g.preview,key)).norm(dim=-1).max()))
        print('motion',delta,'grad',touched)
        if nonzero:assert min(delta)>0 and min(touched.values())>0
        else:assert max(delta)==0
        details.append(dict(grad=touched,motion=delta,solver=stats['solve'].tolist()))
    frozen(R/'cpu_model.json',dict(trials=details,adjoint=algebra(),count=m.check(model),common=model.shared_hash))


if __name__=='__main__':main()
