"""Experimental time-conditioned oxygen decoder. No reference or past state."""
import torch
from torch.nn.functional import normalize
def oxygen_select(p,apo,idx,t,mode=(4.,54.,20.,40.)):
    if not len(idx):return p
    ca,c,o,n=idx[:,1:].T
    def fr(q):
        X=normalize(q[ca]-q[c],dim=-1)
        L=normalize(q[n]-q[c],dim=-1)
        M=normalize(q[o]-q[c],dim=-1)
        Y=normalize(M-(X*M).sum(-1,keepdim=True)*X,dim=-1)
        V=normalize(-(X+L),dim=-1)
        return X,L,M,Y,V
    q=p.double();X,L,M,Y,V=fr(q)
    A,B,C,D,F=fr(apo.double())
    def phase(X,Y,L):
        return torch.atan2(-(torch.linalg.cross(X,Y)*L).sum(-1),-(Y*L).sum(-1))
    curr=phase(X,Y,L);a0=phase(A,D,B)
    phi=torch.atan2((curr-a0).sin(),(curr-a0).cos())
    tau=torch.as_tensor(t,dtype=torch.float64,device=p.device).reshape(())
    from_angle,mid,span0,span1=mode
    z0=((tau-.60)/.40).clamp(0,1)
    ease=z0*z0*(3-2*z0)
    lo=from_angle+mid*tau+(63.-mid-from_angle)*ease
    span=span0*(1.-tau)+tau*span1
    old=torch.rad2deg(torch.atan2(torch.linalg.cross(M,L).norm(dim=-1),(M*L).sum(-1)))
    g0=((tau-.82)/.18).clamp(0,1)
    weak=((old-72)/12).clamp(0,1)
    need=1.-(g0*g0*(3.-2.*g0))*(weak*weak*(3.-2.*weak))
    gain=((torch.rad2deg(phi.abs())-lo)/span).clamp(0.,1.)
    u=gain*gain*(3.-2.*gain)*need
    # Near-collinear or very acute inputs have a poor or ambiguous plane. Smoothly fade out.
    # Plateau on 105..135 degrees, disabled below 90 or above 155.
    cosine=(X*L).sum(-1)
    def fade(z):
        q=z.clamp(0,1)
        return q.square()*(3.-2.*q)
    valid=fade(-cosine/.258819)*fade((cosine+.906307)/.199200)
    u=u*valid
    z=torch.lerp((M*X).sum(-1),(V*X).sum(-1),u)
    # Damping the azimuth near +-pi would introduce a sign flip. Instead blend vectors,
    # and refuse the degenerate branch for validation when the resultant is near zero.
    angle=curr*gain.square()*(3.-2.*gain)*need
    perp=Y*angle.cos()[:,None]+torch.linalg.cross(X,Y)*angle.sin()[:,None]
    out=z[:,None]*X+(1-z.square()).clamp_min(1.e-12).sqrt()[:,None]*perp
    mix=torch.lerp(M,out,valid[:,None])
    if (mix.norm(dim=-1)<.10).any():
        raise ValueError("unreliable plane")
    out=normalize(mix,dim=-1)
    pos=q[c]+out*(q[o]-q[c]).norm(dim=-1,keepdim=True)
    ok=((D*B).sum(-1)<-.30)&((q[o]-q[c]).norm(dim=-1)>.8)&(u>0.)
    return p.index_copy(0,o,torch.where(ok[:,None],pos.to(p),p[o]))
