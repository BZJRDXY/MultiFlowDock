"""C2. One A-architecture post-training phase. No job starts on import.
The only trainable targets are complete, certified trajectories. No isolated turns or paired labels.
"""
import math, random
from collections import Counter
from c2_common import *
import dsal_io
import torch.distributed as dist
EPOCHS=50
BATCH=6
COEFF={'clean':1.,'turn':.25,'end':.50,'chain_within_end':.10}

def signature(m,opt):
    return dict(model=rt.checksum(m.state_dict()),optimizer=rt.checksum(opt.state_dict()),
                steps=sorted({int(v['step']) for v in opt.state.values()}))

def parent(device='cpu'):
    # Frozen loader validates the training contract, optimizer parameter order,
    # every weight and buffer, group config, exp_avg and exp_avg_sq per parameter.
    assert sha(L.P/'dsal_engine.py')=='6b9ed753b7a7a26d8415d7317244555458eb559f424c8c9c80fef79eb3b437f5'
    m,opt=rt.create(device,optimizer=True)
    assert len(m.state_dict())==1055 and len(opt.state)==794
    assert sum(x.numel() for x in m.parameters())==73441713
    assert signature(m,opt)==dsal_io.PARENT
    m.eval();m.backbone.checkpoint_eval_with_grad=True
    return m,opt

def turnover(q,omega,goal,h):
    """Fixed conformer, shared mapped atoms, spatial SO(3). Translation and torsion cannot buy a lower score."""
    x=q.lig_atom_pos.float()
    x=x-x.mean(0,keepdim=True)
    def motion(v):
        return x@sm.so3_exp(v.float()*h)[0].T-x
    pred=motion(omega)
    ref=motion(goal.detach())
    scale=ref.square().sum(-1).mean().sqrt().clamp_min(.12*h/.05)
    return L.H((pred-ref).norm(dim=-1)/scale).mean()

def chain_protection(c,p,t):
    # All valid connecting angles including the moving/nonmoving boundary.
    # Use the same teacher on the NEXT node. Do not pull everything to apo.
    a=c.g.angles;ids=a[:,:3].long()
    ok=c.g.valid[ids].all(-1)
    ids=ids[ok]
    if not ids.numel():return p.sum()*0
    mu=a[ok,3];sd=a[ok,4].clamp_min(.25)
    def z(x):return (L.angle(x,ids)-mu).abs()/sd
    harm=L.H((z(p)-z(t).clamp_min(4.)).relu())
    inside=c.g.local[ids].any(-1)
    # Separate outside events so an improvement in the pocket cannot cancel them.
    terms=[.5*(v.mean()+v.max()) for v in (harm[inside],harm[~inside]) if v.numel()]
    return torch.stack(terms).mean()

def schedule(n):
    # Every 10 epochs, two distinct segments per path per epoch, covering
    # all 20 segments exactly once per path. Every batch contains six different graphs.
    assert n in (30,36)
    blocks=[];rng=random.Random(272317)
    for cycle in range(5):
        order=[rng.sample(range(20),20) for _ in range(n)]
        for j in range(10):
            paths=rng.sample(range(n),n)
            for bag in [paths[k:k+3] for k in range(0,n,3)]:
                row=[]
                for p in bag:
                    for k in order[p][2*j:2*j+2]:
                        f=0. if k in (0,19) else (cycle+.1+.8*rng.random())/5
                        row.append(dict(p=p,k=k,f=f,rng=rng.getrandbits(31)))
                rng.shuffle(row);blocks.append(row)
    assert len(blocks)==EPOCHS*n//3 and all(len(g)==BATCH for g in blocks)
    for j in range(EPOCHS):
        epoch=blocks[j*n//3:(j+1)*n//3]
        assert Counter(u['p'] for b in epoch for u in b)==Counter({p:2 for p in range(n)})
    assert Counter((u['p'],u['k']) for b in blocks for u in b)==Counter({(p,k):5 for p in range(n) for k in range(20)})
    return blocks

def row_case(p,record,device,cache):
    # L.load takes the verified C1 atom mapping, chemistry, masks and geometry.
    # Its old paired action labels are deliberately discarded.
    if p not in cache:
        cache[p]=L.load(plan(),p,device,cache.setdefault('context',{}))
        cache[p].examples={}
    c=NS(**vars(cache[p]))
    c.s=db.pairs()[p][1]
    if record is not None:
        f=Path(record['path'])
        require(sha(f)==record['sha'] and f.resolve().is_relative_to(DEST.resolve()),'C2 path hash or location')
        a=rt.load_st(f)
        assert a['source']==record['q0']==k20.state_hash(a['nodes'][0],torch)
        assert (c.uid,c.build,c.meta['topology'],db.DEC,c.i,record['seed'],record['goal'])==tuple(
            a[x] for x in ('uid','build','topology','decoder','i','seed','goal'))
        assert len(a['nodes'])==21 and len(a['v'])==6 and all(len(v)==20 for v in a['v'])
        assert all(torch.equal(a['masks'][k].cpu(),v.cpu()) for k,v in c.m.items())
        assert all(torch.equal(a['weights'][k].cpu(),v.cpu()) for k,v in c.w.items())
        c.s=a['seed']
        c.nodes=[db.map_state(q,device) for q in a['nodes']]
        c.v=tuple(v.to(device) for v in a['v'])
    return c

def load(a,p,device,cache):
    row=a['sources'][p]
    c=row_case(row['base'],row['record'],device,cache)
    assert (c.uid,c.build,c.i,c.s)==(row['uid'],row['build'],row['i'],row['seed'])
    return c

def sample(c,u):
    k=u['k'];f=u['f']
    assert k in range(20) and 0<=f<1 and (k not in (0,19) or f==0.)
    y=db.field(c.v,k)
    q=db.advance(c.x,c.nodes[k],y,.05*f,c.idx)
    assert abs(float(q.t)-(k+f)*.05)<1e-5
    return q,y,.05*(1.-f)

def objective(c,u,q,y,h,pred):
    fm,heads=L.clean(c,q,pred,y)
    turn=turnover(q,pred[1],y[1],h) if bool(c.m['rot'].all()) else pred[1].sum()*0
    end=chain=fm.new_zeros(())
    if u['k']==19:
        assert u['f']==0 and abs(h-.05)<1.e-7
        pp,ll,pt,lt=L.physical(c,q,pred,y,h)
        end=L.endpoint(c,pp,ll,pt,lt)[0]
        chain=chain_protection(c,pp,pt)
    total=fm+COEFF['turn']*turn+COEFF['end']*(end+COEFF['chain_within_end']*chain)
    if not torch.isfinite(total):raise FloatingPointError((u,c.uid))
    return total,dict(heads=heads.tolist(),clean=float(fm.detach()),turn=float(turn.detach()),
                 end=float(end.detach()),chain=float(chain.detach()),total=float(total.detach()))

def backward(model,c,u):
    assert not model.training and model.backbone.checkpoint_eval_with_grad
    rt.seed(u['rng'])
    q,y,h=sample(c,u)
    pred=tuple(v.float() for v in db.elt(rt.forward(model,c,q)))
    loss,row=objective(c,u,q,y,h,pred)
    (loss/BATCH).backward()
    return dict(slot=u,i=c.i,seed=c.s,uid=c.uid,build=c.build,**row)

def rotation_stats(model,grad=True):
    keys=('coefficients','vector_mix','output_mix','log_gain')
    result={}
    for k in keys:
        params=list(getattr(model.lig_rotation_head,k).parameters())
        a=[p.grad if grad else p for p in params]
        result[k]=math.sqrt(sum(float(t.detach().float().square().sum()) for t in a if t is not None))
    return result
