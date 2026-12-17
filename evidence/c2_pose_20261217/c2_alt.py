"""One supplementary bounded solve on already rejected frozen starts. Same acceptance."""
import math
from c2_paths import *
V=sha(Path(__file__))

def candidates(c,direct,reference):
    p,l=[torch.stack([getattr(z,a)for z in direct])for a in ('prot_atom_pos','lig_atom_pos')]
    ri=c.x['prot_atom_res_index']
    dist=torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')
    a,h=torch.where(c.radii-1.-dist.amin(0)>-1.5)
    if not len(a):return
    del dist
    ray=c.radii[a,h]-.4
    center=l.mean(1,keepdim=True);body=l-center
    f=torch.arange(21,dtype=torch.float32)[:,None]/20
    w=torch.arange(1.,5.)
    F=(f*math.pi*w).sin()/w.square()
    F[[0,-1]]=0
    rng=torch.Generator().manual_seed(884226+c.s)
    # Vary rotation timing and rotation axes as well as translation. Steer
    # sampled smooth perturbations into the half-space decreasing roughness.
    th=torch.zeros((4,3),requires_grad=True)
    rough=lambda z:z.diff(n=2,dim=0).square().sum(-1).mean().sqrt()
    def turn(theta):
        return body[::32]@sm.so3_exp(F@theta).transpose(-1,-2)
    gr=torch.autograd.grad(rough(turn(th)),th)[0]
    gr=gr/gr.norm().clamp_min(1e-12)
    nearest=reference[0][32][0]
    rr=torch.stack([q.lig_rotation[0] for q in direct[::32]]).double()
    def dense_rot(mat):
        # Evaluate the continuous shortest arc within each segment exactly.
        vel=sm.so3_log(mat[1:]@mat[:-1].transpose(1,2))
        z=torch.arange(641)/32;idx=z.long().clamp_max(19)
        r=sm.so3_exp((z-idx)[:,None].double()*vel[idx])@mat[idx]
        return r,vel
    initial,_=dense_rot(rr)
    internal=body.double()@initial
    ranked=[]
    for j in range(1000):
        amp=(.05,.022,.008,.003,.001,.0004)[j%6]
        theta=torch.randn(4,3,generator=rng)
        if float((theta*gr).sum())>0:theta=-theta
        theta=amp*theta
        shift=F@torch.randn(4,3,generator=rng)*amp*2.2
        coords=turn(theta)+center[::32]+shift[:,None]
        if rough(coords)>nearest['ligand_roughness']+4.e-8:continue
        r,vel=dense_rot(sm.so3_exp((F@theta).double())@rr)
        delta=torch.nn.functional.interpolate(shift.T[None],641,mode='linear',align_corners=True)[0].T
        y=(internal@r.transpose(1,2)).float()+center+delta[:,None]
        if (y-l).norm(dim=-1).max()>1.4:continue
        zz=ray-(p[:,a]-y[:,h]).norm(dim=-1)
        for n in (16,32):
            sl=slice(None,None,32//n);ref=reference[0][n][0]
            score=cp.summarize_local(zz[sl],p[sl],y[sl],n,ri[a],c.local,len(c.site))
            if any(score[k]>ref[k] for k in ('new_pairs','recurrent','res_recur','longest','last','residue_longest','long10','residue_long10')):break
            if any(score[k]>ref[k]+.001 for k in ('late','tail')) or set(score['res10'])-set(ref['res10']):break
            if score['peak']>ref['peak']+.01:break
            if any(score[k]>=ref[k]-.0015 for k in ('joint_arc_integral','pl_arc_integral','deep_per_20')):break
        else:ranked.append((score['joint_arc_integral'],vel,shift))
    for _,omega,delta in sorted(ranked,key=lambda a:a[0])[:3]:
        v=[a.clone() for a in c.base]
        v[0]+=delta.diff(dim=0)[:,None,:]*20
        v[1]=omega.float()[:,None,:]*20
        yield 'rotation_and_translation',tuple(v)

def generate(pair):
    i,index=pair;r=starts(i)[index];tag=f"alt_{r['seed']}"
    d=cp.b.folder(i)/tag;d.mkdir(exist_ok=True,parents=True)
    result=d/'route.json'
    if result.is_file():
        prev=read(result)
        assert prev['code']==V and prev['q0']==r['q0']
        return prev
    c,r,donor_sha,donor=prepare(i,index)
    direct=cp.dense(c,c.base)
    goal=direct[-1]
    assert cp.state_error(goal,c.goal)<.0005
    ref=cp.inspect(c,direct)
    row=dict(code=V,i=i,index=index,seed=c.s,q0=r['q0'],uid=c.uid,build=c.build,goal=c.goal_id,
             donor=donor,donor_sha=donor_sha,accepted=False,trials=[])
    def options():
        
        yield from candidates(c,direct,ref)
    for n,(kind,v) in enumerate(options()):
        f=cp.dense(c,v)
        err=cp.state_error(f[-1],c.goal)
        raw=max(float((x-y).abs().max()) for x,y in zip(cp.chart(f[-1]),cp.chart(c.goal)) if x.numel())
        assert max(err,raw)<.0005
        detail,bad=cp.compare(ref,cp.inspect(c,f))
        frozen(d/f'dense{n}.json',detail)
        row['trials'].append(dict(kind=kind,reject=bad))
        if bad:continue
        off=0.;nodes=f[::32]
        for k,vel in enumerate(zip(*v)):
            for part in (.5,.317):
                mid=cp.advance(c,nodes[k],vel,part*.05)
                off=max(off,cp.state_error(cp.advance(c,mid,vel,(1-part)*.05),nodes[k+1]))
        assert off<.0005
        official=cp.certify(i,tag,d,nodes[-1])
        row['official']=official
        if official['fail']:break
        packet=dict(i=i,uid=c.uid,build=c.build,seed=c.s,source=r['q0'],goal=c.goal_id,
                 topology=c.meta['topology'],decoder=db.DEC,masks=c.masks,weights=c.weights,nodes=nodes,v=v)
        file=DEST/'alternate'/f'{c.tag}.pt'
        if not file.exists():commit(file,packet)
        assert rt.checksum(rt.load_st(file)['v'])==rt.checksum(v)
        row.update(path=str(file),sha=sha(file),accepted=True,off=off,raw=raw,end_error=err,
              reduction=1-detail['32']['actual']['joint_arc_integral']/detail['32']['ref']['joint_arc_integral'])
        break
    frozen(result,row);print('route',i,index,row['accepted'],row.get('reduction'),flush=True)
    return row


if __name__=='__main__':
    jobs=[]
    for i in CASES:
        for idx,r in enumerate(starts(i)[:3]):
            f=cp.b.folder(i)/f"c2_{r['seed']}"/'route.json'
            if f.exists() and not read(f)['accepted']:jobs.append((i,idx))
    print('first failures',jobs)
    with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(generate,jobs))
