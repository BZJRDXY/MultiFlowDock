"""Isolated C1 fit and standalone input-only generation."""
from c1core import *
from c1engine import m,L,backward,branch_grads
from torch import distributed as dist
import math


def gather(obj):
    out=[None]*2;dist.all_gather_object(out,obj);return out


def agree(obj):
    a,b=gather(obj);require(a==b,'different replicas');return a


def checkpoint(d,model,adam,step,rank,plan):
    digest=agree(rt.checksum(model.state_dict()))
    if rank==0:
        next_batch=plan['batches'][step] if step<600 else None
        meta=dict(step=step,epoch=step//6,arm=model.arm,plan=L.PLAN,model_sha=digest,shared=model.shared_hash,
                  next_batch=next_batch,seen=6*step,decoder=db.DEC,experimental=True,rng='per_graph_from_slot')
        packet=dict(**meta,model=model.state_dict(),optimizer=adam.state_dict(),
                    cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
        if step%150==0:
            file=d/f'step{step:03d}.pt';digest=commit(file,packet)
            publish(d/f'epoch{step//6}.json',dict(**meta,file=str(file),digest=digest))
        else:
            file=d/'resume.pt';temp=d/f'.resume_{step}.pt'
            with temp.open('xb') as f:torch.save(packet,f)
            os.replace(temp,file)
    dist.barrier()


def restore(file,model,adam,a):
    pkt=rt.load_st(file);n=int(pkt['step'])
    assert pkt['arm']==model.arm and pkt['decoder']==db.DEC and pkt['plan']==L.PLAN and pkt['experimental']
    assert pkt['shared']==model.shared_hash and rt.checksum(pkt['model'])==pkt['model_sha']
    model.load_state_dict(pkt['model'],strict=True)
    if adam is not None:
        assert 0<=n<=600 and pkt['next_batch']==(a['batches'][n] if n<600 else None)
        adam.load_state_dict(pkt['optimizer']);torch.set_rng_state(pkt['cpu_rng']);torch.cuda.set_rng_state(pkt['gpu_rng'])
        if n:assert int(adam.state[model.lig_translation_head.channel_mix.weight]['step'])==n
    else:assert n==600
    return n


def train(d,model,rank,manifest):
    a=L.plan();cache={};cases=[L.load(a,p,'cuda',cache) for p in range(18)]
    adam=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.01,betas=(.9,.999),eps=1.e-8)
    before=manifest.get('from',{}).get(model.arm);start=0
    if before:
        start=restore(Path(before),model,adam,a);agree((start,rt.checksum(model.state_dict())))
    else:checkpoint(d,model,adam,0,rank,a)
    publish(d/f'start_{rank}.json',dict(arm=model.arm,shared=model.shared_hash,params=m.check(model),start=start,card=os.environ['CUDA_VISIBLE_DEVICES']))
    pointer=model.lig_translation_head.channel_mix.weight
    for s in range(start,600):
        if (d.parent/'STOP').exists() or (R/'STOP').exists():raise InterruptedError('operator stop')
        t=time.monotonic();batch=a['batches'][s];den=a['den'][s];lr=1.e-4*min(1.,(s+1)/20)
        adam.param_groups[0]['lr']=lr;adam.zero_grad(set_to_none=True)
        rows=[backward(model,cases[u['p']],u,den,s) for u in batch[rank]]
        heads,norm=rt.reduce(model,2);branch=branch_grads(model)
        if model.arm=='B' and s==0:assert branch['readout']>0
        events=gather(rows)
        assert [[e['slot'] for e in rr] for rr in events]==batch
        saved=pointer.detach().clone();adam.step();delta=float((pointer.detach()-saved).norm())
        assert int(adam.state[pointer]['step'])==s+1 and math.isfinite(delta) and (s or delta>0)
        if s==start:
            key=agree(rt.checksum(model.state_dict()))
            publish(d/f'first_{rank}.json',dict(model=key,arm=model.arm,rank=rank,optimizer=s+1,delta=delta,heads=heads,branch=branch))
        if rank==0:
            items=sum(events,[]);totals={k:sum(z['terms'].get(k,0.) for z in items)/v for k,v in den.items() if v}
            val=sum(z['weighted'] for z in items);duration=time.monotonic()-t
            publish(d/'steps'/f'{s+1:03d}.json',dict(step=s+1,epoch=s//6+1,seen=(s+1)*6,lr=lr,total=val,terms=totals,den=den,
                    heads=heads,preclip=norm,branch=branch,delta=delta,rows=items,peak=torch.cuda.max_memory_allocated(),wall=duration,at=time.time()))
            if not s or (s+1)%6==0:print(model.arm,s+1,round(val,5),duration,flush=True)
        if (s+1)%30==0:checkpoint(d,model,adam,s+1,rank,a)
    if rank==0:publish(d/'complete.json',dict(arm=model.arm,seen=3600,steps=600,at=time.time(),model=read(d/'epoch100.json')['model_sha']))
    dist.barrier()


def move_inputs(cpu):
    c=NS(**vars(cpu));c.device='cuda';c.x={k:z.cuda() if torch.is_tensor(z) else z for k,z in cpu.x.items()}
    c.site=cpu.site.cuda();c.idx=cpu.idx.cuda();return c


@torch.no_grad()
def rollout(model,c,q,record):
    states=[q];q=db.map_state(q,'cuda');vel=[];extra=[];b0=None
    for j,seed in enumerate(record['tape']):
        rt.seed(seed);v,st=m.predict(model,c,q,grid=True,trace=True)
        actual=db.advance(c.x,q,v,.05,c.idx)
        if st:
            z=st['preview'];stats=dict(lig=float((z.lig_atom_pos-actual.lig_atom_pos).norm(dim=-1).max()),
                   prot=float((z.prot_atom_pos-actual.prot_atom_pos).norm(dim=-1).max()),
                   delta=[float((x-y).norm()*.05) for x,y in zip(v,st['base'])])
            if not st.get('empty'):
                x=torch.cat([z.lig_atom_pos,z.prot_atom_pos]);y=torch.cat([actual.lig_atom_pos,actual.prot_atom_pos])
                dx=(y-x)[st['ids']];a,b=st['edge'];move=dx[a]-dx[b];lin=st['linear']
                stats.update(solve=st['solve'].tolist(),edges=len(a),b=float(st['b'].norm(dim=-1).mean()),
                    linear=float(lin.norm(dim=-1).mean()),executed=float(move.norm(dim=-1).mean()),
                    residual=float((move-lin).norm(dim=-1).mean()),projected=float((move*lin).sum()/lin.square().sum().clamp_min(1.e-12)))
            extra.append(stats)
            if j==19:b0=db.map_state(z,'cpu')
        q=actual;assert torch.isfinite(q.prot_atom_pos).all() and torch.isfinite(q.lig_atom_pos).all()
        states.append(db.map_state(q,'cpu'));vel.append(tuple(z.cpu() for z in v))
    assert len(states)==21 and abs(float(q.t)-1.)<1.e-5 and (b0 is not None)==(model.arm=='B')
    return dict(**record,states=states,v=tuple(torch.stack(x) for x in zip(*vel)),decoder=db.DEC,arm=model.arm,extra=extra,b0=b0)


def infer(d,model,rank,manifest):
    src=read(Path(manifest['fit'][model.arm])/'epoch100.json');file=Path(src['file'])
    assert sha(file)==src['digest'] and sha(D/'evaluation.json')==manifest['eval'] and sha(D/'inputs.json')==manifest['inputs']
    restore(file,model,None,None);assert rt.checksum(model.state_dict())==src['model_sha']
    todo=read(D/'evaluation.json');assert len(todo)==60
    cache={};contexts={};done=[]
    for j in range(rank,60,2):
        if (R/'STOP').exists():raise InterruptedError('operator stop')
        r=todo[j];i=r['i'];t=time.monotonic()
        if i not in contexts:
            cpu=context(i,'cpu',cache);contexts[i]=(cpu,move_inputs(cpu))
        cpu,c=contexts[i];q=start(cpu,r['seed'])
        assert c.uid==r['uid'] and c.build==r['build'] and k20.state_hash(q,torch)==r['q0']
        out=rollout(model,c,q,r);name=d/f'{j:02d}.pt';digest=commit(name,out)
        publish(d/'cases'/f'{j:02d}.json',dict(**r,path=str(name),sha=digest,model=src['model_sha'],arm=model.arm,j=j,
                wall=time.monotonic()-t,extra=out['extra'],at=time.time()));done.append(j)
        print(model.arm,j,'done',flush=True)
    publish(d/f'finished_{rank}.json',dict(done=done,at=time.time()))


def main():
    mode,arm,folder=sys.argv[1:];d=Path(folder)/arm;rank=int(os.environ['C1_RANK']);manifest=read(d.parent/'launch.json')
    assert mode==manifest['mode'] and rank in (0,1) and arm in ('A','B') and d.resolve().is_relative_to(R)
    assert os.environ['CUDA_VISIBLE_DEVICES']==rt.CARDS[manifest['cards'][arm][rank]] and torch.cuda.device_count()==1
    for name,digest in manifest['code'].items():assert sha(P/name)==digest,name
    if mode=='train':dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(d/'sync').as_uri(),timeout=rt.timedelta(minutes=12))
    try:
        model=m.create(arm,'cuda');assert model.shared_hash==manifest['shared']
        if mode=='train':train(d,model,rank,manifest)
        elif mode=='infer':infer(d,model,rank,manifest)
        else:raise ValueError(mode)
    finally:
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':main()
