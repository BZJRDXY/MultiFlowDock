"""Input-only topology, local graph and detached two-frame geometry."""
from itertools import combinations
import math
from c1core import torch,sm,NS,rt,db
from multiflowdock.dynamic_v2.local_selection import select_local_residues
import torch.nn.functional as F


def topology(x):
    device=x['lig_atom_feat'].device
    nl=len(x['lig_atom_feat']);res=x['prot_atom_res_index'].long();n=nl+len(res)
    def index(v):return torch.as_tensor(v,dtype=torch.long,device=device)
    action=x['prot_res_frame_action_valid'].bool().tolist();phys=x['prot_res_frame_input_valid'].bool().tolist()
    adj=sm._constraint_residue_adjacency(x)
    def parent(j):
        if not phys[j]:return -1
        seen=set();layer={j}
        while layer:
            hit=[u for u in layer if action[u]]
            if hit:return min(hit)
            seen.update(layer);layer={v for u in layer for v in adj[u] if phys[v] and v not in seen}
        return -1
    source=index([parent(j) for j in range(len(action))]);links=sm._frame_constraint_atom_pairs(x).T+nl
    peptide=x['prot_peptide_atom_pair_index'].T+nl
    bonds=torch.cat([x['lig_bond_edge_index'].T,x['prot_atom_bond_index'].T+nl,peptide]).long()
    ns=[set() for _ in range(n)];angles=[];excluded=[];ctx=[]
    for i,j in bonds.tolist():ns[i].add(j);ns[j].add(i)
    for i,j in links.tolist():
        angles.extend((v,i,j) for v in sorted(ns[i]-{j}));angles.extend((i,j,v) for v in sorted(ns[j]-{i}))
    for i,adjacent in enumerate(ns):
        u={i}
        for _ in range(3):u.update(set().union(*(ns[j] for j in u)))
        excluded.extend((i,j) for j in u if i<j)
        ctx.extend(combinations(sorted(adjacent),2))
    flags=torch.zeros(n,n,dtype=torch.uint8,device=device)
    for mask,val in [(index(excluded),1),(index(ctx),2),(bonds,2),(peptide,3)]:
        i,j=mask.view(-1,2).T;flags[torch.minimum(i,j),torch.maximum(i,j)]=val
    def axes(chi):
        pre='prot_chi_' if chi else 'lig_torsion_';offset=nl if chi else 0
        axis=x[pre+('axis' if chi else 'rotatable_bonds')].long();members=x[pre+('group_index' if chi else 'group_indices')].long()
        ptr=x[pre+'group_ptr'];valid=x[pre+'action_valid'].bool();ids=torch.where(valid)[0]
        k=torch.repeat_interleave(torch.arange(len(axis),device=device),ptr.diff());members=members[valid[k]];k=k[valid[k]]
        tag=torch.zeros(n,device=device);tag[members+offset]=1
        return NS(axis=axis,members=members,axis_id=k,compact=torch.searchsorted(ids,k),ids=ids,tag=tag)
    radii={6:1.70,7:1.55,8:1.52,9:1.47,15:1.8,16:1.8,17:1.75,35:1.85,53:1.98,34:1.90}
    elem=dict(C=6,N=7,O=8,S=16,P=15,SE=34)
    nums=(x['lig_atom_feat'][:,20]*100).round().long().tolist()+[elem.get(a.strip().upper(),0) for a in x['prot_atom_element']]
    radius=torch.tensor([radii.get(z,0.) for z in nums],device=device)
    rid=torch.cat([index([-1]*nl),res]);names=x['prot_res_ids'][0]
    keys=[str(r).split(':')[0] for r in names];chains={key:j for j,key in enumerate(sorted(set(keys)))}
    chain=torch.cat([index([-1]*nl),index([chains[k] for k in keys])[res]])
    return NS(nl=nl,n=n,res=res,source=source,flags=flags,chi=axes(True),tor=axes(False),chi_res=x['prot_chi_res_index'].long(),
              angles=index(angles).view(-1,3),link=links,idx=rt.links(x).to(device),radius=radius,rid=rid,chain=chain,
              apo=torch.cat([x['lig_atom_pos_seed'],x['prot_atom_pos_apo']]),res_edges=res[links-nl])


def unit(x):
    mag=x.norm(dim=-1);ok=mag>=1.e-6
    return x/mag.clamp_min(1.e-6)[:,None]*ok[:,None],mag,ok


def edge_features(g,t):
    i,j=g.edge;a,b=g.ids[i],g.ids[j]
    u,x,ux=unit(g.x[i]-g.x[j]);v,y,uy=unit(g.y[i]-g.y[j])
    ok=(t.radius[a]>0)&(t.radius[b]>0);rs=t.radius[a]+t.radius[b]
    def scale(d):return (d/6.).clamp(-1,1)
    def rbf(d):return torch.exp(-.5*(d[:,None]/.4-torch.arange(16,device=d.device))**2)
    inv=torch.stack([scale(x-rs)*ok,scale(y-rs)*ok,ok,scale(y-x),(u*v).sum(-1),ux,uy,
        (t.rid[a]==t.rid[b])&(a>=t.nl),g.flag==3,(t.chain[a]!=t.chain[b])&(a>=t.nl)&(b>=t.nl)],-1)
    base=torch.cat([rbf(x),rbf(y),F.one_hot(g.typ,4),inv],-1)
    role=torch.stack([b<t.nl,a<t.nl],1)
    g.e=torch.cat([torch.cat([base,role],-1),torch.cat([base,role.flip(1)],-1)])
    g.u=torch.cat([u,-u]);g.v=torch.cat([v,-v]);g.cross=torch.linalg.cross(g.u,g.v)
    g.to=torch.cat([i,j]);g.fr=torch.cat([j,i]);g.env=torch.where(g.typ==3,1.,.5+.5*torch.cos(math.pi*scale(torch.minimum(x,y))))
    w=g.env.repeat(2);off=g.to+g.typ.repeat(2)*len(g.x)
    g.norm=w/(1+w.new_zeros(4*len(g.x)).index_add_(0,off,w)[off])


def node_features(g,t,x,site,tau):
    n=len(g.x);nl=t.nl;res=t.res[g.ids[nl:]-nl];device=g.x.device
    a=g.ids[:nl];b=g.ids[nl:];ls=t.radius[a];ps=t.radius[b];valid=(ls[:,None]>0)&(ps>0)
    def gap(p):
        v=torch.cdist(p[:nl],p[nl:],compute_mode='donot_use_mm_for_euclid_dist')-ls[:,None]-ps
        v=v.masked_fill(~valid,1.e6);minimum=torch.cat([v.amin(1),v.amin(0)])
        return torch.where(minimum<1.e5,(minimum/6).clamp(-1,1),0.)
    ix=t.idx;at=t.res[ix[:,2]]
    def peptides(p):
        ca,c,o,n=p[ix[:,1:]].unbind(1)
        return torch.stack([(c-n).norm(dim=-1)/6,F.cosine_similarity(o-c,n-c)/2,F.cosine_similarity(ca-c,n-c)/2],1)
    unique=torch.bincount(at,minlength=len(site))==1;values=g.x.new_zeros(len(site),3)
    values[at[unique[at]]]=(peptides(g.preview.prot_atom_pos)-peptides(g.q.prot_atom_pos))[unique[at]]
    def protein(v):return torch.cat([v.new_zeros((nl,*v.shape[1:])),v[res]])
    action=x['prot_res_frame_action_valid'].bool()
    g.disp=g.y-g.x
    flags=torch.stack([g.ids<nl,protein(site),g.rows>=0,protein(action),protein((~action)&(t.source>=0)),
                       t.tor.tag[g.ids],t.chi.tag[g.ids],protein(unique)],1).float()
    extra=torch.stack([(g.disp.norm(dim=-1)/6).clamp_max(1),gap(g.x),gap(g.y),torch.cat([valid.any(1),valid.any(0)])],1)
    g.features=torch.cat([flags,extra,protein(values),g.x.new_full((n,1),tau/.05)],1)
    angle=math.pi*g.q.t.reshape(1)*2.**torch.arange(8,device=device)
    g.time=torch.cat([angle.sin(),angle.cos()]).expand(n,-1)


@torch.no_grad()
def graph(x,q,site,v0,layout,t,grid=False):
    assert q.t.numel()==1 and site.any() and not (q.t>=1).any()
    tau=.05 if grid else min(.05,1.-float(q.t))
    z=db.advance(x,q,tuple(u.detach().float() for u in v0),tau,t.idx)
    atoms,L,N,A,batch=layout;nl=t.nl;device=site.device
    assert nl==L and not batch.any()
    mask=select_local_residues(x,z,site,12.)|site;mask[t.res[atoms]]=True
    adj=t.res_edges;mask[adj[mask[adj].any(1)].flatten()]=True
    parent=t.source[mask];mask[parent[parent>=0]]=True
    p=torch.where(mask[t.res])[0];ids=torch.cat([torch.arange(nl,device=device),p+nl]);n=len(ids)
    inv=ids.new_full((t.n,),-1);inv[ids]=torch.arange(n,device=device)
    rows=ids.new_full((t.n,),-1);rows[:nl]=ids[:nl];rows[atoms+nl]=L+N+A+torch.arange(len(atoms),device=device)
    def coords(w):return torch.cat([w.lig_atom_pos,w.prot_atom_pos[p]]).float()
    g=NS(x=coords(q),y=coords(z),q=q,preview=z,ids=ids,inverse=inv,rows=rows[ids],
         centers=x['prot_res_frame_apo_t']+z.prot_frame_translation)
    flag=t.flags[ids[:,None],ids];near=torch.zeros(n,n,dtype=torch.bool,device=device)
    for xyz in [g.x,g.y]:
        for k in range(0,n,384):near[k:k+384]|=torch.cdist(xyz[k:k+384],xyz,compute_mode='donot_use_mm_for_euclid_dist')<6.
    i,j=torch.where((((flag==0)&near)|(flag>=2)).triu(1));g.edge=torch.stack([i,j]);g.flag=flag[i,j]
    g.typ=torch.where(g.flag>=2,3,torch.where(j<nl,2,(i>=nl).long()))
    edge_features(g,t);node_features(g,t,x,site,tau);return g
