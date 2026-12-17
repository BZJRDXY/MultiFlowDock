"""C1 losses on the output, including the actual projected, decoded step."""
import math
from c1core import *
from multiflowdock.dynamic_v2.contracts import DynamicV2Output,DynamicV2Targets
import torch.nn.functional as F
from c1schedule import counts,schedule

PLAN='c06bf5a0add1243082346104b3092f69bebbd258b7e73bcd9387e1cf88d0aac9'
COEFF=dict(clean=1.,common=.25,response=.50,step=.10,end=.50)
SCALE=(.10,math.radians(2),math.radians(5),.05,math.radians(1),math.radians(5))


def plan():
    assert sha(D/'schedule.json')==PLAN
    a=read(D/'schedule.json');active=set(a['active'])
    assert a['batches']==schedule() and [counts(v,active) for v in a['batches']]==a['den']
    assert a['inputs']==sha(D/'inputs.json') and a['evaluation']==sha(D/'evaluation.json')
    return a


def load(a,p,device,cache):
    row=a['bank'][p];file=D/f'labels/{p}.pt'
    assert row['p']==p and file==Path(row['file']) and sha(file)==row['sha']
    packet=rt.load_st(file);b=packet['path'];i,s=db.pairs()[p]
    if i not in cache:cache[i]=context(i,device,cache.setdefault('data',{}))
    cc=cache[i];c=NS(**vars(cc));c.orig=cc
    assert (i,s,c.uid,c.build,db.DEC,c.meta['starts'][str(s)],c.meta['topology'])==tuple(b[k] for k in ('i','seed','uid','build','decoder','source','topology'))
    assert set(packet['examples'])=={k for k in a['active'] if k.startswith(str(p)+'_')}
    def move(d):return {k:v.to(device) if torch.is_tensor(v) else v for k,v in d.items()}
    c.nodes=[db.map_state(q,device) for q in b['nodes']];c.v=tuple(z.to(device) for z in b['v'])
    c.m=move(b['masks']);c.w=move(b['weights']);c.examples=packet['examples']
    if not hasattr(cc,'geom'):
        g=NS(**move(packet['geometry']));cc.geom=g;ri=c.x['prot_atom_res_index'];g.ri=ri
        g.local=c.site[ri]&g.valid;g.pp&=g.valid[:,None]&g.valid[None,:]
        g.rp,g.rl=g.radii.float().split([len(ri),len(c.nodes[0].lig_atom_pos)])
        g.rs=g.rp[:,None]+g.rl;g.ok=g.valid[:,None]&(g.rp[:,None]>0)&(g.rl>0)
        assert g.angles.shape[1]==5 and g.angles[:,0:3].max()<len(ri)
        g.connect=c.x['prot_peptide_atom_pair_index'].long().T
    c.g=cc.geom
    return c


def group(c,u):
    k=u['k'];v=db.field(c.v,k);node=c.nodes[k]
    def at(f):return db.advance(c.x,node,v,.05*f,c.idx),v
    rows=[at(u['f'])];axes=[]
    if u['kind']=='T':
        key=f"{u['p']}_{u['c']}_{k}"
        if key in c.examples:
            hit=c.examples[key];axes=hit['axes'];assert axes
            for q,z in hit['sides']:rows.append((db.map_state(q,c.device),tuple(t.to(c.device) for t in z)))
            assert all(abs(float(q.t)-float(rows[0][0].t))<1.e-5 for q,_ in rows)
        else:
            f=(1+2*u['c'])/16;rows.extend([at(f),at(1-f)])
    return rows,axes


def clean(c,q,v,y):
    m=c.m;end=c.nodes[-1]
    t=DynamicV2Targets(*y,m['tor'],m['rot'],m['frame'],m['chi'],end.lig_atom_pos,end.prot_atom_pos)
    loss,terms=rt.dynamic_v2_flow_loss(DynamicV2Output(*v),t,c.w,inputs=c.x,state=q)
    return loss,torch.stack([terms[k] for k in db.TERMS]).detach()


def paired(c,axes,rows,vs,h):
    fm=c.m['frame']&(c.w['target_res_frame_loss_weight']>0);chi=c.m['chi']&(c.w['target_chi_loss_weight']>0)
    masks=(torch.ones_like(c.m['rot']),c.m['rot'],c.m['tor'],fm,fm,chi)
    common=[];response=[];held=[];dots=[]
    def mse(x):return x.square().mean(-1)
    for j,mask in enumerate(masks):
        ids=[n for a,n in axes if a==j];mask=mask.flatten();n=len(mask)
        if not n:continue
        x,y=[(p[j]-r[1][j]).reshape(n,-1)*(h/SCALE[j]) for r,p in zip(rows,vs)]
        inactive=mask.clone()
        if ids:
            assert mask[ids].all();inactive[ids]=False
            common.append(mse((x[ids]+y[ids])*.5).mean());response.append(mse((x[ids]-y[ids])*.5).mean())
            target=(rows[0][1][j][ids]-rows[1][1][j][ids]).reshape(len(ids),-1)
            pred=(vs[0][j][ids]-vs[1][j][ids]).detach().reshape_as(target)
            dots.append(torch.stack([(target*pred).sum(-1),target.square().sum(-1),pred.square().sum(-1)],1)*(h/SCALE[j])**2)
        if inactive.any():held.append((mse(x[inactive])+mse(y[inactive])).mean()*.5)
    assert common
    return torch.stack(common).mean()+(.1*torch.stack(held).mean() if held else 0.),torch.stack(response).mean(),torch.cat(dots)


def H(v):return F.smooth_l1_loss(v,torch.zeros_like(v),reduction='none')
def dist(x,y):return torch.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist')
def mean(x):return x.mean() if x.numel() else x.new_zeros(())
def loc(x,s):return mean(H(x.norm(dim=-1)/s))


def physical(c,q,v,y,h):
    a=db.advance(c.x,q,v,h,c.idx)
    with torch.no_grad():b=db.advance(c.x,q,y,h,c.idx)
    return a.prot_atom_pos.float(),a.lig_atom_pos.float(),b.prot_atom_pos.float(),b.lig_atom_pos.float()


def step(c,axes,products):
    g=c.g;dpairs=torch.zeros_like(g.ok);impacted=torch.zeros_like(c.site)
    for j,i in axes:
        if j in (3,4):impacted[i]=True
        if j==5:impacted[c.x['prot_chi_res_index'][i]]=True
    with torch.no_grad():
        for p,l,t,r in products:
            dpairs|=((dist(t,r)<g.rs+1.5)|(dist(p,l)<g.rs+1.5))&g.ok
        impacted[g.ri[dpairs.any(1)]]=True
        edge=g.ri[g.connect];impacted[edge[impacted[edge].any(1)].flatten()]=True
        mask=impacted[g.ri]&g.valid
        core=mask.clone()
        if core.any():
            for p,l,t,r in products:mask|=g.valid&(dist(t,t[core]).amin(1)<3.)
        i,j=torch.where(dpairs)
    values=[]
    for p,l,t,r in products:
        dx=p-t;dy=l-r
        local=loc(dx[i]-dy[j],.15);receptor=loc(dx[mask],.1)
        ligand=.5*(loc(dy,.2)+mean(H((dist(l,l)-dist(r,r))[g.ll]/.2)))
        values.append(.50*local+.30*receptor+.20*ligand)
    return torch.stack(values).mean()


def angle(p,ids):
    i,j,k=p[ids].unbind(1);a=i-j;b=k-j
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a,b).norm(dim=-1),(a*b).sum(-1)))


def endpoint(c,p,l,t,r):
    g=c.g;pose=loc(l-r,.25);rs=g.rs.clamp_min(.01)
    shortfall=(torch.minimum(dist(t,r)/rs,rs.new_tensor(.765))-dist(p,l)/rs).relu()
    worst=H(shortfall.masked_fill(~g.ok,0.).amax(0)/.02);gap=.5*(worst.max()+worst.mean())
    contacts=[]
    for kind,a,b in g.contacts:
        d=dist(p[a],l[b]);ref=dist(t[a],r[b]);value=H((d-ref)/.2).mean()
        if 'Pi' in kind and len(a)>=3 and len(b)>=3:
            def normal(z):return F.normalize(torch.linalg.cross(z[1]-z[0],z[2]-z[0]),dim=0)
            value=(value+H((normal(p[a])@normal(l[b])-normal(t[a])@normal(r[b]))/math.sin(math.pi/12)))*.5
        contacts.append(value)
    ct=torch.stack(contacts).mean() if contacts else pose*0.
    ids=g.angles[:,:3].long();mu=g.angles[:,3];sd=g.angles[:,4].clamp_min(.25)
    def z(v):return ((angle(v,ids)-mu)/sd).abs()
    ok=g.valid[ids].all(-1)&g.local[ids].any(-1)
    excess=H((z(p)-z(t).clamp_min(4.)).relu()[ok]);a=c.idx[:,[1,2,3,4]]
    def plane(x):
        u,v,w,y=x[a].unbind(1);n=F.normalize(torch.linalg.cross(u-v,w-v),dim=-1)
        return (n*F.normalize(y-v,dim=-1)).sum(-1).abs()
    tilt=H(((plane(p)-plane(t)).relu()/.05)[g.local[a].any(1)&g.valid[a].all(1)])
    def high(x):return .5*(x.max()+x.mean()) if x.numel() else pose*0.
    rec=.5*loc((p-t)[g.local],.25)+.25*(high(excess)+high(tilt))
    def internal(x,y,radii,keep):
        with torch.no_grad():
            mask=keep&(dist(x,x)<radii[:,None]+radii-.4);i,j=torch.where(mask)
        cut=torch.minimum((y[i]-y[j]).norm(dim=1),radii[i]+radii[j]-.4)
        return high(H((cut-(x[i]-x[j]).norm(dim=1)).relu()/.1))
    inside=.5*(internal(p,t,g.rp,g.pp)+internal(l,r,g.rl,g.ll))
    return .2*pose+.25*gap+.2*ct+.2*rec+.15*inside,torch.stack([pose,gap,ct,rec,inside]).detach()


def objective(c,u,rows,axes,vs,den,s):
    losses={};end_log=[];details={};h=.05*(1-u['f']);n=1 if axes else len(rows)
    for j in range(n):
        loss,heads=clean(c,rows[j][0],vs[j],rows[j][1])
        losses['clean']=losses.get('clean',0.)+loss
        if j==0:details['heads']=heads
    if axes:
        losses['common'],losses['response'],details['dot']=paired(c,axes,rows[1:],vs[1:],h)
        if 0<u['k']<19:
            losses['step']=step(c,axes,[physical(c,q,v,y,h) for (q,y),v in zip(rows[1:],vs[1:])])
    if u['kind']=='T' and u['k']==19:
        for (q,y),v in zip(rows,vs):
            if abs(float(q.t)-.95)>1.e-5:continue
            val,log=endpoint(c,*physical(c,q,v,y,h));end_log.append(log)
            losses['end']=losses.get('end',0.)+val
        assert len(end_log)==(3 if axes else 1);details['end']=torch.stack(end_log)
    total=sum(loss*COEFF[k]*(1. if k=='clean' else min(1.,(s+1)/20))/den[k] for k,loss in losses.items())
    if not torch.isfinite(total):raise FloatingPointError((s,u,losses))
    return total,dict(terms={k:float(z.detach()) for k,z in losses.items()},weighted=float(total.detach()),
                      axes=axes,**{k:v.detach().cpu().tolist() for k,v in details.items()})


def test():
    a=plan();cache={};tests=[]
    for p in range(0,18,3):
        c=load(a,p,'cpu',cache);print('case',p,len(c.g.rp),c.g.contacts,flush=True)
        for k in (0,11,19):
            u=dict(kind='T',k=k,f=.5 if k==0 else 0.,p=p,c=0);rows,axes=group(c,u)
            for off in [0.,.025]:
                vs=[tuple((z+torch.randn_like(z)*off).requires_grad_() for z in y) for q,y in rows]
                loss,log=objective(c,u,rows,axes,vs,dict.fromkeys(COEFF,1),100)
                loss.backward();assert all(z.grad is None or torch.isfinite(z.grad).all() for v in vs for z in v)
                assert loss<1.e-6 if not off else loss>0
                tests.append(float(loss.detach()))
    print('loss+grad',len(tests),max(tests[::2]),min(tests[1::2]))


if __name__=='__main__':test()
