"""Kinematic tangent columns and implicit differentiation; geometry is proposal-only."""
import math
from types import SimpleNamespace as NS
import torch
import torch.nn.functional as F

UNIT=(.10,math.radians(2),math.radians(5),.04,math.radians(1),math.radians(5))


def sat(x,limit=1.):
    a=x.norm(dim=-1,keepdim=True)/limit
    return x*torch.where(a<1.e-5,1-a.square()/3,a.tanh()/a.clamp_min(1.e-10))


def support(g,t):
    # Each column is indexed by a real input action, not by an edge or a target mask.
    pos=g.y;device=pos.device;n=len(pos);nl=t.nl
    ligand=torch.arange(nl,device=device);prot=g.ids[nl:]-nl
    owner=t.source[t.res[prot]];frames=owner.unique(sorted=True);frames=frames[frames>=0]
    f=torch.where(owner>=0)[0];fids=torch.searchsorted(frames,owner[f]);atoms=f+nl
    chi=t.chi;tor=t.tor
    member=g.inverse[chi.members+nl];active=member>=0
    chis=chi.axis_id[active].unique(sorted=True);chidx=torch.searchsorted(chis,chi.axis_id[active]);chmem=member[active]
    ids=[ligand[:1],ligand[:1],tor.ids,frames,frames,chis]
    comp=[3,3,1,3,3,1];counts=[len(a)*b for a,b in zip(ids,comp)];d=sum(counts)
    start=[sum(counts[:j]) for j in range(6)];J=pos.new_zeros(n,d,3);eye=torch.eye(3,device=device)
    J[:nl,:3]=eye*UNIT[0]
    def rotational(arms):return torch.linalg.cross(eye.expand(len(arms),3,3),arms[:,None,:])
    J[:nl,3:6]=rotational(pos[:nl]-pos[:nl].mean(0))*UNIT[1]
    def twist(axis,which,members,sign):
        a,b=g.inverse[axis[which]].T
        assert not ((a<0)|(b<0)).any()
        return sign*torch.linalg.cross(F.normalize(pos[b]-pos[a],dim=-1),pos[members]-pos[a])
    if counts[2]:
        J[tor.members,tor.compact+start[2]]=twist(tor.axis,tor.axis_id,tor.members,UNIT[2])
        q=J[:nl,start[2]:start[3]];q.sub_(q.mean(0))
    col=fids[:,None]*3+torch.arange(3,device=device)
    src=atoms.repeat_interleave(3);col=col.flatten()
    J[src,start[3]+col]=eye.repeat(len(atoms),1)*UNIT[3]
    J[src,start[4]+col]=rotational(pos[atoms]-g.centers[owner[f]]).reshape(-1,3)*UNIT[4]
    J[chmem,start[5]+chidx]=twist(chi.axis+nl,chi.axis_id[active],chmem,-UNIT[5])
    J=J.transpose(1,2).contiguous()
    # For each block, aggregate owner and direct member atoms, independent of observability.
    b0=[sum(map(len,ids[:j])) for j in range(6)];zero=torch.zeros_like(ligand)
    members=[(zero,ligand),(zero,ligand),(tor.compact,tor.members),(fids,atoms),(fids,atoms),(chidx,chmem)]
    block=torch.cat([v+b0[j] for j,(v,a) in enumerate(members)])
    atom=torch.cat([a for v,a in members]);bn=sum(map(len,ids))
    counts0=pos.new_zeros(bn).index_add_(0,block,pos.new_ones(len(block)))
    block_id=torch.cat([torch.arange(len(a),device=device).repeat_interleave(w)+o for a,w,o in zip(ids,comp,b0)])
    sq=pos.new_zeros(bn).index_add_(0,block_id,J.square().sum((0,1)))
    typ=torch.cat([torch.full_like(ix,j) for j,ix in enumerate(ids)])
    size=counts0/torch.where(typ<3,nl,max(n-nl,1))
    geom=torch.cat((F.one_hot(typ,6).float(),size[:,None],(sq/counts0.clamp_min(1)).sqrt().clamp_max(1)[:,None]),-1)
    residue=t.res[prot];ridx=t.res.new_full((len(t.source),),-1)
    rid=residue.unique();ridx[rid]=torch.arange(len(rid),device=device)
    pool=torch.cat((zero,ridx[residue]+1))
    own=torch.cat((zero.new_zeros(b0[3]),ridx[frames]+1,ridx[frames]+1,ridx[t.chi_res[chis]]+1))
    assert (own[b0[3]:]>0).all()
    return NS(J=J,ids=ids,comp=comp,counts=counts,member=atom,block=block,bn=bn,typ=typ,
              pool=pool,own=own,groups=len(rid)+1,block_id=block_id,geom=geom)


def link_rows(g,t,J):
    # Only inter-frame connections and their adjacent angles constrain extra motion.
    def local(a):
        ids=g.inverse[a];return ids[(ids>=0).all(-1)]
    i,j=local(t.link).T
    n=F.normalize(g.y[i]-g.y[j],dim=-1)
    K=[torch.einsum('ai,aij->aj',n,J[i]-J[j])*(math.sqrt(.10)/.05)]
    idx=local(t.angles);i,j,k=idx.T
    def angle(p):
        u=p[i]-p[j];v=p[k]-p[j];a=u.norm(dim=-1);b=v.norm(dim=-1)
        x=F.normalize(u,dim=-1);y=F.normalize(v,dim=-1)
        cos=(x*y).sum(-1);sin=torch.linalg.cross(x,y).norm(dim=-1)
        good=(a>.1)&(b>.1)&(sin>.02)
        return torch.atan2(sin,cos),good,x,y,cos[:,None],sin.clamp_min(1.e-6)[:,None],a[:,None],b[:,None]
    y,ok,u,v,co,si,a,b=angle(g.y);x,xok,*_=angle(g.x);apo,aok,*_=angle(t.apo[g.ids])
    hurt=xok&aok&((y-apo).abs()>(x-apo).abs()+math.radians(3))
    coeff=torch.where(hurt,.02,.10).sqrt()/math.radians(3)
    def part(a,b,h):return torch.einsum('ti,tij->tj',h,J[a]-J[b])
    d0=(co*u-v)/(si*a.clamp_min(.1));d1=(co*v-u)/(si*b.clamp_min(.1))
    K.append(((part(i,j,d0)+part(k,j,d1))*coeff[:,None])[ok])
    return torch.cat(K)


def system(J,K,edge,w,r,rhs,groups):
    i,j=edge;n,_,d=J.shape
    def scatter(z):return z.new_zeros(n,3).index_add_(0,i,z).index_add_(0,j,-z)
    flat=J.reshape(-1,d)
    def op(x):
        v=(flat@x).view(n,3)
        return flat.T@scatter(w[:,None]*(v[i]-v[j])).flatten()+K.T@(K@x)+.10*r*x
    mag=rhs.norm();tol=torch.maximum(mag*1e-5,mag.new_tensor(1.e-7))
    if d<=512:
        A=K.T@K+torch.diag(.10*r)
        for a,b,wt in zip(i.split(1024),j.split(1024),w.split(1024)):
            M=(J[a]-J[b])*wt.sqrt()[:,None,None];M=M.flatten(0,1);A.addmm_(M.T,M)
        z=torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(A)).flatten();it=1
    else:
        # The operator is matrix-free in edges. Accumulate only block diagonals for Jacobi.
        tri=torch.where(groups[1:]==groups[:-1])[0];beg=tri[::2]
        ix=beg[:,None]+torch.arange(3,device=J.device)
        A=K.T@K+torch.diag(r*.1)
        diag=A.diagonal().clone();blocks=A[ix[:,:,None],ix[:,None,:]]
        for a,b,wt in zip(i.split(768),j.split(768),w.split(768)):
            M=(J[a]-J[b])*wt.sqrt()[:,None,None];M=M.flatten(0,1)
            diag+=M.square().sum(0)
            t=M[:,ix].transpose(0,1);blocks+=torch.bmm(t.transpose(1,2),t)
        chol=torch.linalg.cholesky(blocks)
        def pre(x):
            u=x/diag;u[ix]=torch.cholesky_solve(x[ix][...,None],chol).squeeze(-1);return u
        z=torch.zeros_like(rhs);res=rhs.clone();p=pre(res);rho=res@p;it=0
        if mag>0:
            for it in range(1,min(d*4,2048)+1):
                Ap=op(p);alpha=rho/(p@Ap);z+=alpha*p;res-=alpha*Ap
                if res.norm()<=tol*.3:break
                u=pre(res);new=res@u;p=u+(new/rho)*p;rho=new
    err=(op(z)-rhs).norm()
    if not err<=tol:raise ArithmeticError((float(err),float(tol),it,d))
    return z,torch.stack([err,mag,err.new_tensor(it)])


def checked_solve(J,K,edge,w,r,rhs,groups):
    try:return system(J,K,edge,w,r,rhs,groups)
    except (ArithmeticError,torch.linalg.LinAlgError):
        if J.dtype==torch.float64:raise
        z,info=system(J.double(),K.double(),edge,w.double(),r.double(),rhs.double(),groups)
        return z.float(),info.float()


class Allocate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,J,K,edge,w,r,b,groups):
        i,j=edge;f=w[:,None]*b
        rhs=J.flatten(0,1).T@f.new_zeros(len(J),3).index_add_(0,i,f).index_add_(0,j,-f).flatten()
        z,info=checked_solve(J,K,edge,w,r,rhs,groups)
        ctx.save_for_backward(J,K,edge,w,r,b,z,groups);ctx.mark_non_differentiable(info)
        return z,info

    @staticmethod
    def backward(ctx,grad,_):
        J,K,edge,w,r,b,z,groups=ctx.saved_tensors;i,j=edge
        u,info=checked_solve(J,K,edge,w,r,grad,groups)
        def move(v):
            x=(J.flatten(0,1)@v).reshape(-1,3);return x[i]-x[j]
        adj=move(u)
        return None,None,None,(adj*(b-move(z))).sum(1),-.1*u*z,w[:,None]*adj,None


def allocate(g,t,a,b,importance,cost):
    mask=g.typ!=3;edge=g.edge[:,mask];i,j=edge
    v=g.env[mask]*(.1+.9*importance.sigmoid());n=len(g.x);offset=g.typ[mask]*n
    deg=v.new_zeros(3*n).index_add_(0,offset+i,v).index_add_(0,offset+j,v)
    w=2*v/(2+deg[offset+i]+deg[offset+j]);r=.25+1.5*cost.sigmoid()
    K=link_rows(g,t,a.J)
    z,info=Allocate.apply(a.J/.1,K,edge,w,r[a.block_id],b/.1,a.block_id)
    capped=[sat(x.reshape(-1,d)) for x,d in zip(z.split(a.counts),a.comp)]
    return capped,dict(solve=info,weight=w,price=r,z=z,edge=edge)
