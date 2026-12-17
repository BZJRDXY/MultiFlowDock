"""One supervised phase; GPU process lifecycle and run ownership belong to the caller."""
from c2_freeze import contract
from c2_training import *
from c2_starts import draw
from pathlib import Path
import time

def open_training(device):
    a=contract();m,opt=parent(device)
    cache={}
    cases=[load(a,p,device,cache) for p in range(len(a['sources']))]
    assert len(opt.param_groups)==1 and opt.param_groups[0]['lr']==1.e-4
    # Parent moments, training phase cursor reset, lower post-training LR.
    opt.param_groups[0]['lr']=a['lr']
    return a,m,opt,cases

def optimizer_steps(opt):
    return {int(state['step']) for state in opt.state.values()}

def snapshot_rot(m):
    return {k:v.detach().cpu().clone() for k,v in m.lig_rotation_head.named_parameters()}

def batch_backward(m,opt,cases,a,step,rank,world):
    assert a['parent']==db.CKHASH and 0<=step<len(a['batches'])
    assert optimizer_steps(opt)=={a['step0']+step} and len(opt.state)==794
    if world>1:assert dist.get_world_size()==world and dist.get_rank()==rank and dist.get_backend()=='gloo'
    opt.zero_grad(set_to_none=True)
    batch=a['batches'][step];local=[]
    # Rotate the remainder across ranks; six states total even for four ranks.
    for pos,u in enumerate(batch):
        if (pos+step)%world==rank:local.append((pos,backward(m,cases[u['p']],u)))
    assert local
    heads,preclip=rt.reduce(m,world)
    if world>1:
        parts=[None]*world
        dist.all_gather_object(parts,local)
        local=sorted(sum(parts,[]))
    assert [p for p,_ in local]==list(range(6)) and [r['slot'] for _,r in local]==batch
    return dict(step=step+1,epoch=1+step//(len(cases)//3),seen=6*(step+1),lr=a['lr'],
        rows=[r for _,r in local],loss=sum(r['total'] for _,r in local)/6,heads_preclip=heads,preclip=preclip,
        rotation_postclip=rotation_stats(m),end_count=sum(u['k']==19 for u in batch))

def train_step(m,opt,cases,a,step,rank,world):
    # This is the sole updating helper; never called on import or in QA.
    assert os.environ.get('C2_RUN_MODE')=='fit' and next(m.parameters()).is_cuda
    assert opt.param_groups[0]['lr']==a['lr']==1.e-5
    start=time.monotonic()
    log=batch_backward(m,opt,cases,a,step,rank,world)
    old=snapshot_rot(m)
    opt.step()
    assert optimizer_steps(opt)=={a['step0']+step+1} and len(opt.state)==794
    changes=Counter()
    for key,z in snapshot_rot(m).items():changes[key.split('.')[0]]+=float((z-old[key]).square().sum())
    assert all(math.isfinite(z) for z in changes.values())
    log.update(optimizer=step+1+a['step0'],rotation_delta={k:math.sqrt(v) for k,v in changes.items()},
               seconds=time.monotonic()-start)
    if step==0:
        assert sum(changes.values())>0
        log['first_state']=signature(m,opt)
    return log

@torch.no_grad()
def generate_one(m,j,device,cache):
    # Input-only generation for both baseline and tuned weights; no label reader.
    assert 0<=j<60 and not m.training
    assert sha(DEST/'k10.json')==read(OUT/'sealed50.json')['evaluation']
    rec=read(DEST/'k10.json')[j];i=rec['i']
    if i not in cache:
        cpu=context(i,'cpu',cache.setdefault('cpu',{}));cache[i]=(cpu,context(i,device,cache.setdefault('loaded',{})))
    cpu,c=cache[i];q=draw(cpu,rec['seed'])
    assert (k20.state_hash(q,torch),c.uid,c.build)==(rec['q0'],rec['uid'],rec['build'])
    states=[q];q=db.map_state(q,device);vs=[]
    for n in rec['tape']:
        rt.seed(n);v=tuple(x.float() for x in db.elt(rt.forward(m,c,q)))
        q=db.advance(c.x,q,v,.05,c.idx)
        assert torch.isfinite(q.lig_atom_pos).all() and torch.isfinite(q.prot_atom_pos).all()
        states.append(db.map_state(q,'cpu'));vs.append(tuple(y.cpu() for y in v))
    assert len(states)==21 and abs(float(q.t)-1)<1e-5
    return dict(**rec,states=states,v=tuple(torch.stack(group) for group in zip(*vs)),decoder=db.DEC)
