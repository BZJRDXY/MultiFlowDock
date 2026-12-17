"""C1-A and C1-B. No inputs other than INPUT_ONLY, current state and declared pocket."""
from c1core import db,rt,torch,NS,sha,Path
import torch.nn as nn
import torch.nn.functional as F
from c1solve import support,allocate,sat,UNIT
from c1graph import topology,graph
from multiflowdock.dynamic_v2 import equiformer_v3
from multiflowdock.dynamic_v2.contracts import DynamicV2Config,DynamicV2Output


def normalize(v):return v*torch.rsqrt(v.square().sum(1).mean(-1)[:,None,None]+1.e-8)
def mlp(i,h,o):return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))
def mean(v,i,n):
    den=v.new_zeros(n).index_add_(0,i,v.new_ones(len(i)))
    return v.new_zeros(n,v.shape[1]).index_add_(0,i,v)/den.clamp_min(1)[:,None]


def paired(g,s,u,sl):
    i,j=g.to[sl],g.fr[sl];m=u[i];n=u[j]
    def dot(x,y):return torch.bmm(x[:,None,:],y).squeeze(1)
    return torch.cat([s[i],s[j],dot(g.u[sl],m),dot(g.v[sl],m),dot(g.u[sl],n),dot(g.v[sl],n),g.e[sl]],dim=1)


class Round(nn.Module):
    def __init__(self):
        super().__init__();self.ln=nn.LayerNorm(256);self.scalar=nn.Linear(256,128)
        self.vector=nn.Linear(64,16,bias=False);self.msg=mlp(368,256,384)
        self.source=nn.Linear(64,64,bias=False);self.mix=nn.Linear(64,64,bias=False);self.update=mlp(448,512,320)

    def forward(self,g,s,v):
        h=self.ln(s);a=self.scalar(h);u=normalize(v);b=self.vector(u);src=self.source(u)
        total=s.new_zeros(len(s),128+3*64)
        for k in range(0,len(g.to),8192):
            sl=slice(k,k+8192);j=g.fr[sl]
            x,d,e,f,w=self.msg(paired(g,a,b,sl)).split([128,64,64,64,64],dim=1)
            y=g.u[sl,:,None]*d[:,None]+g.v[sl,:,None]*e[:,None]+g.cross[sl,:,None]*f[:,None]+src[j]*w[:,None]
            total.index_add_(0,g.to[sl],torch.cat([x,y.flatten(1)],1)*g.norm[sl,None])
        m=total[:,128:].reshape(-1,3,64)
        h,gate=self.update(torch.cat([h,total[:,:128],m.norm(dim=1)],1)).split([256,64],1)
        return s+h,v+self.mix(m)*gate.sigmoid()[:,None]


class Joint(nn.Module):
    def __init__(self):
        super().__init__();self.scalar=nn.Sequential(nn.Linear(416,256),nn.LayerNorm(256),nn.SiLU())
        self.vector=nn.Linear(385,64,bias=False);self.rounds=nn.ModuleList([Round(),Round()]);self.final=nn.LayerNorm(256)
        self.readout=mlp(816,256,132);self.cost=mlp(520,128,1)
        with torch.no_grad():
            self.readout[-1].weight[:131].zero_();self.readout[-1].bias.zero_();self.cost[-1].bias.zero_()

    def forward(self,g,t,x,raw,proj):
        nl=t.nl;rows=g.rows.clamp_min(0);r=t.res[g.ids[nl:]-nl]
        s=raw.node_scalar.float();u=raw.node_equivariant[:,1:4,:].float()
        def owner(z):return torch.cat([z[:nl].mean(0,keepdim=True).expand_as(z[:nl]),z[nl+r]])
        node=s[rows].clone();missing=torch.where(g.rows<0)[0]
        if len(missing):node[missing]=proj(x['prot_atom_feat'][g.ids[missing]-nl].float())
        s=self.scalar(torch.cat([node,owner(s),g.time,g.features],1))
        v=self.vector(torch.cat([u[rows]*(g.rows>=0)[:,None,None],owner(u),g.disp[:,:,None]],2))
        for layer in self.rounds:s,v=layer(g,s,v)
        s=self.final(s);v=normalize(v);buf=[]
        for k in range(0,len(g.to),8192):
            sl=slice(k,k+8192);y=self.readout(paired(g,s,v,sl))
            d=g.u[sl]*y[:,0:1]+g.v[sl]*y[:,1:2]+g.cross[sl]*y[:,2:3]
            for h,index in [(3,g.to),(67,g.fr)]:d=d+torch.bmm(v[index[sl]],y[:,h:h+64,None]).squeeze(2)
            buf.append(torch.cat([d,y[:,-1:]],-1))
        one,two=torch.cat(buf).chunk(2,0);nb=g.typ!=3
        b=sat(.5*(one[nb,:3]-two[nb,:3]),.2);logit=(one[nb,3]+two[nb,3])*.5
        a=support(g,t)
        h=mean(s,a.pool,a.groups)[a.own];m=mean(s[a.member],a.block,a.bn)
        cost=self.cost(torch.cat([h,m,a.geom],-1)).flatten()
        step,stats=allocate(g,t,a,b,logit,cost)
        corrections=[]
        for u,inc,ids,unit in zip(db.elt(raw),step,a.ids,UNIT,strict=True):
            out=torch.zeros_like(u,dtype=torch.float32)
            out.index_copy_(0,ids,(inc*unit/.05).reshape_as(out[ids]));corrections.append(out)
        with torch.no_grad():
            y=(a.J.flatten(0,1)@torch.cat([z.flatten() for z in step])).view(-1,3)
            i,j=stats['edge'];stats.update(b=b.detach(),linear=y[i]-y[j],ids=g.ids,preview=g.preview)
        return corrections,stats


class Expose(rt.DynamicV2Denoiser):
    def _nodes(self,*args,**kwargs):
        result=super()._nodes(*args,**kwargs)
        self.layout=(result[4],*result[-3:],result[3]);return result


def create(arm,device):
    assert arm in ('A','B') and sha(Path(equiformer_v3.__file__))=='086db6e3821541d75960709361bdced5f7edecb0a5a6f335a2adf1e349170ce3'
    rt.runtime();rt.seed(20261217)
    cfg=DynamicV2Config(lig_atom_feat_dim=31,prot_res_feat_dim=25,prot_atom_feat_dim=17,esm_dim=1280)
    cfg.validate();assert not cfg.use_static_context and cfg.num_layers==18
    m=Expose(cfg);m.shared_hash=rt.checksum(m.state_dict());m.arm=arm
    if arm=='B':
        rt.seed(2026121703);m.joint=Joint()
    m.eval();m.backbone.checkpoint_eval_with_grad=True
    check(m);return m.to(device)


def check(model):
    total=sum(p.numel() for p in model.parameters());frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert total=={'A':73441713,'B':75143670}[model.arm] and frozen==96768,(total,frozen)
    assert not model.training and not model.backbone.training and model.backbone.checkpoint_eval_with_grad
    return total


def predict(model,c,q,grid=False,trace=False):
    assert q.t.numel()==1 and not model.training
    with torch.autocast(device_type=q.t.device.type,dtype=torch.bfloat16,enabled=q.t.is_cuda):
        raw=model(c.x,q,c.site)
    v=tuple(x.float() for x in db.elt(raw));stats=None
    if model.arm=='B':
        if not hasattr(c,'top'):c.top=topology(c.x)
        g=graph(c.x,q,c.site,v,model.layout,c.top,grid)
        if (g.typ!=3).any():
            corr,stats=model.joint(g,c.top,c.x,raw,model.prot_atom_input)
            stats['base']=tuple(x.detach() for x in v);v=tuple(x+y for x,y in zip(v,corr))
        else:stats=dict(base=v,preview=g.preview,empty=True)
    check(model)
    return (v,stats) if trace else v
