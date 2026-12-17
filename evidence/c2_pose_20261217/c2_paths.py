"""C2 full expert paths, no fitting. Consume only the frozen input order."""
from c2_common import *
from c2_starts import draw
import c1paths as cp
import c1bank as bank
import source as src
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,traceback
# Isolated target for official scoring. Never change the C1 artifacts.
src.ROOT=OUT
src.assess.CPU_OUT=OUT
os.environ['TMPDIR']=str(OUT/'tmp')
assert cp.b.folder(1014)==OUT/'s1014'
assert not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES']
V=sha(Path(__file__))

def starts(i):
    meta=read(DEST/'starts.json')
    assert meta['code']==sha(HERE/'c2_starts.py') and sha(L.D/'inputs.json')==meta['input_sha']
    return [v for v in meta['rows'] if v['i']==i]

def prepare(i,index):
    # The donor and seed are selected using index only. Drop the donor's endpoints.
    r=starts(i)[index]; donor=101+index%3
    x=context(i,'cpu',{});q=draw(x,r['seed'])
    assert (r['uid'],r['build'],r['q0'])==(x.uid,x.build,k20.state_hash(q,torch))
    c=cp.case(i,donor)
    old=plan()['bank'][db.pairs().index((i,donor))]
    assert sha(Path(old['file']))==old['sha']
    path=rt.load_st(Path(old['file']))['path']
    assert path['goal']==c.goal_id and path['uid']==c.uid and path['source']==k20.state_hash(c.q0,torch)
    assert torch.equal(c.q0.prot_atom_pos,q.prot_atom_pos)
    # Left rotation residual relative to the donor's own shortest interpolation.
    # Reapply it to the new shortest arc, then finite difference all six blocks.
    template=[]
    for k,z in enumerate(path['nodes']):
        t=k/20
        Rold=sm.so3_exp(c.base[1][k%20].double()*t)@c.q0.lig_rotation.double()
        new=cp.endpoint_velocity(q,c.goal)[1]
        Rnew=sm.so3_exp(new.double()*t)@q.lig_rotation.double()
        template.append(replace(z,lig_rotation=(z.lig_rotation.double()@Rold.transpose(1,2)@Rnew).float(),
                           lig_translation=z.lig_translation+(1-t)*(q.lig_translation-c.q0.lig_translation)))
    c.hist=template;c.raw=c.goal;c.q0=q;c.s=r['seed'];c.tag=f'{i}_{c.s}'
    c.base=cp.baseline(q,c.goal)
    return c,r,old['sha'],donor

def candidates(c,direct,reference):
    # First screen curved translation detours at fixed internal motions.
    # Analytic shifts are exact for all sample positions. Always replay finalists.
    p,l=[torch.stack([getattr(z,a)for z in direct])for a in ('prot_atom_pos','lig_atom_pos')]
    ri=c.x['prot_atom_res_index']
    d0=torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')
    a,h=torch.where(c.radii-1.-d0.amin(0)>-2.)
    if not len(a):return
    del d0
    diff=p[:,a]-l[:,h];rad=c.radii[a,h]-.4
    rng=torch.Generator().manual_seed(c.s+217)
    t=torch.arange(21)/20;waves=(torch.pi*t[:,None]*torch.arange(1,4)).sin()/torch.arange(1,4).square()
    waves[[0,-1]]=0
    ranked=[]
    for scale in (.50,.25,.12,.055,.025,.008):
        for j in range(55):
            delta=waves@torch.randn(3,3,generator=rng)*scale
            if float(delta.norm(dim=-1).max())>1.5:continue
            delta64=torch.nn.functional.interpolate(delta.T[None],641,mode='linear',align_corners=True)[0].T
            z=rad-(diff-delta64[:,None]).norm(dim=-1)
            y=l+delta64[:,None]
            for n in (16,32):
                sl=slice(None,None,32//n);ref=reference[0][n][0]
                score=cp.summarize_local(z[sl],p[sl],y[sl],n,ri[a],c.local,len(c.site))
                if any(score[k]>ref[k] for k in ('new_pairs','recurrent','res_recur','longest','last','residue_longest','long10','residue_long10')):break
                if any(score[k]>ref[k]+.001 for k in ('late','tail')) or set(score['res10'])-set(ref['res10']):break
                if score['peak']>ref['peak']+.01 or score['ligand_roughness']>ref['ligand_roughness']+1.e-7:break
                if any(score[k]>=ref[k]-.001 for k in ('joint_arc_integral','pl_arc_integral','deep_per_20')):break
            else:ranked.append((score['joint_arc_integral'],delta))
    for _,shift in sorted(ranked,key=lambda r:r[0])[:3]:
        vel=[v.clone() for v in c.base]
        vel[0]+=shift.diff(dim=0)[:,None,:]*20
        yield 'detour',tuple(vel)
    for scale,prot,shift in cp.refine(c,direct,reference):
        yield 'mixed',cp.curve(c,scale,prot,shift)

def generate(pair):
    i,index=pair;r=starts(i)[index];tag=f"c2_{r['seed']}"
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
        yield 'template',cp.curve(c)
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
        file=DEST/'expert'/f'{c.tag}.pt'
        if not file.exists():commit(file,packet)
        assert rt.checksum(rt.load_st(file)['v'])==rt.checksum(v)
        row.update(path=str(file),sha=sha(file),accepted=True,off=off,raw=raw,end_error=err,
              reduction=1-detail['32']['actual']['joint_arc_integral']/detail['32']['ref']['joint_arc_integral'])
        break
    frozen(result,row);print('route',i,index,row['accepted'],row.get('reduction'),flush=True)
    return row

def run():
    plan();todo={i:0 for i in CASES};kept={i:[] for i in CASES};history=[]
    with ProcessPoolExecutor(18,mp_context=multiprocessing.get_context('fork')) as pool:
        while True:
            jobs=[(i,j) for i in CASES for j in range(todo[i],min(todo[i]+3-len(kept[i]),9))]
            if not jobs:break
            for t in pool.map(generate,jobs):
                history.append(t);todo[t['i']]+=1
                if t['accepted']:kept[t['i']].append(t)
    n=min(map(len,kept.values()))
    summary=dict(per_case=n,counts={str(i):len(l) for i,l in kept.items()},trials=history,
                 selected=[t for i in CASES for t in kept[i][:n]],source=sha(DEST/'starts.json'),code=V)
    frozen(DEST/'routes.json',summary)
    print('sealed',summary['counts'])
    assert n>=2

if __name__=='__main__':run()
