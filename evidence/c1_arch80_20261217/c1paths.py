"""Rebuild in the independent chart and audit the actual integrated path, CPU only."""
import multiprocessing, traceback
from concurrent.futures import ProcessPoolExecutor
from c1core import *
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and (R/'bound.json').exists()
sys.path[:0]=[str(P),str(P/'upstream')]
import binding as b
from bridge_path import baseline, chart, endpoint_velocity, original, state_error, masks_radii
from check_path import Safety, inter_residue_covalent_metrics
from run_joint import reject
sys.path.insert(0,str(P.parent/'endpoint_joint4_20261216'))
from jointcurve import summarize_local
sys.path.pop(0)
from evaluate import assess_one
from select100 import mapped, sig
from dataclasses import replace

SRC=R.parent/'endpoint_refine100_20261216'
targets={int(r['i']):r for r in rows('systems.csv')}
sources={(int(r['i']),int(r['seed'])):r for r in rows('paths.csv')}
assert len(sources)==18 and set(targets)==set(CASES)


def case(i,s):
    c=context(i,'cpu',{});c.q0=start(c,s);c.s=s
    c.tag=f'{i}_{s}';c.local=c.site[c.x['prot_atom_res_index']]
    c.goal,x,y,c.g,_=b.init(i)
    assert torch.equal(c.idx,b.links(x)) and torch.equal(c.idx,b.links(c.x))
    assert c.uid==targets[i]['uid']==b.archive_v1[i]['uid'] and c.build==targets[i]['build']
    c.goal_id=targets[i]['endpoint_sha'];assert c.goal_id==b.archive_v1[i]['validated']['hash']
    _,t=original(x,y,c.site,s,1.)
    c.masks=dict(frame=t.prot_frame_mask.bool(),chi=t.prot_chi_mask.bool(),tor=t.lig_torsion_mask.bool(),rot=t.lig_rotation_mask.bool())
    c.weights={k:y[k] for k in ('target_res_frame_loss_weight','target_chi_loss_weight')}
    c.safe=Safety(c.g);c.radii=masks_radii(c.g)[2];c.valid=y['target_prot_atom_valid'].bool()
    c.old=sources[i,s];c.base=baseline(c.q0,c.goal)
    f=read(SRC/f's{i}/{s}/final.json')
    assert sha(Path(f['packet']))==c.old['digest']==f['sha']
    hist=rt.load_st(Path(f['packet']))
    assert not hist['model_used'] and hist['meta']['uid']==c.uid and hist['meta']['goal']==c.old['goal']
    assert c.old['initial']==k20.state_hash(hist['states'][0],torch)==c.meta['starts'][str(s)]
    c.hist=hist['states'];c.raw=b.source(i)[0]
    assert state_error(c.hist[-1],c.raw)<.0005
    return c


def advance(c,q,v,h):return db.advance(c.x,q,v,h,c.idx)


def curve(c,scale=1.,protein=1.,shift=None):
    # Take only endpoint-zero excursions from the previous offline expert, never old velocities.
    q0=chart(c.q0);raw=endpoint_velocity(c.q0,c.raw);target=endpoint_velocity(c.q0,c.goal)
    z=[]
    for k,q in enumerate(c.hist):
        if k in (0,20):z.append(chart(c.q0 if k==0 else c.goal));continue
        row=[];t=k/20
        for j,(origin,x,v,w) in enumerate(zip(q0,chart(q),raw,target,strict=True)):
            factor=scale if j<3 else protein
            if j in (1,4):
                r=sm.so3_exp(v.double()*t)@origin.double()
                offset=sm.so3_log(x.double()@r.transpose(-1,-2))
                y=sm.so3_exp(offset*factor)@sm.so3_exp(w.double()*t)@origin.double()
            else:
                y=origin.double()+t*w.double()+factor*(x.double()-origin.double()-t*v.double())
                if j==0 and shift is not None:y=y+shift[k].double()
            row.append(y)
        z.append(row)
    vel=[]
    for j,blocks in enumerate(zip(*z,strict=True)):
        a=torch.stack([u.double() for u in blocks]);inc=sm.so3_log(a[1:]@a[:-1].transpose(-1,-2)) if j in [1,4] else a.diff(dim=0)
        v=(inc*20).float();base=c.base[j]
        equal=(base-v).abs().amax(0)<(2e-5 if j!=0 else 0.00015)
        if j in (1,3,4):equal=equal.all(-1,keepdim=True)
        v=torch.where(equal,base,v)
        if (j>=3 and protein==0) or (j<3 and scale==0 and shift is None):v=base
        if j>=2:
            valid=c.masks[('tor','frame','frame','chi')[j-2]]
            v[:,~valid]=base[:,~valid]
            mask=c.x[('lig_torsion_action_valid','prot_res_frame_action_valid','prot_res_frame_action_valid','prot_chi_action_valid')[j-2]].bool()
            assert not v[:,~mask].any()
        assert torch.isfinite(v).all();vel.append(v)
    return tuple(vel)


def dense(c,v,n=32):
    out=[c.q0]
    for vel in zip(*v,strict=True):
        q=out[-1]
        out.extend(advance(c,q,vel,.05*j/n) for j in range(1,n+1))
    assert len(out)==20*n+1
    return out


def inspect(c,f):
    p=torch.stack([q.prot_atom_pos for q in f]);l=torch.stack([q.lig_atom_pos for q in f]);ri=c.x['prot_atom_res_index']
    d=torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')
    a,h=torch.where((c.radii-.4-d.amin(0))>0)
    z=c.radii[a,h]-.4-d[:,a,h];del d
    ev=[c.safe.assess(q) for q in f]
    bond=max(inter_residue_covalent_metrics(q,c.x)['covalent_length_max_error_to_input_a'] for q in f)
    assert bond<.0005
    oc=b.deg(p[:,c.idx[:,[3,2,4]]]);ac=b.deg(p[:,c.idx[:,[1,2,4]]])
    out={}
    for n in (16,32):
        step=32//n;ix=slice(None,None,step);events=ev[ix]
        r=summarize_local(z[ix],p[ix],l[ix],n,ri[a],c.local,len(c.site))
        for kind in ('pp','ll','angle'):
            r[kind+'_mean']=sum(sum(x[kind].values()) for x in events[1:])/(len(events)-1)
        r.update(bond=bond,min_ocn=float(oc[ix].min()),max_acn=float(ac[ix].max()),
                 acute=torch.where(((oc[ix]<30)|(ac[ix]>150)).any(0))[0].tolist())
        out[n]=(r,events)
    return out,p


def compare(ref,trial):
    stats={};bad=[];delta=float((trial[1][::32]-ref[1][::32]).norm(dim=-1).max())
    for n in (16,32):
        a,e=ref[0][n];z,f=trial[0][n];z['max_delta_p_A']=delta
        reasons=reject(a,z,e,f,'strict')
        if set(z['res10'])-set(a['res10']):reasons.append('identity')
        if z['acute']:reasons.append('fold')
        if z['res_recur']>a['res_recur']:reasons.append('res_recur')
        if z['late']>a['late']+.001 or z['tail']>a['tail']+.001 or z['last']>a['last']:reasons.append('late')
        stats[str(n)]=dict(ref=a,actual=z,fail=reasons,added_long=sorted(set(z['res10'])-set(a['res10'])))
        bad.extend(reasons)
    return stats,sorted(set(bad))


def certify(i,tag,d,q):
    path=d/'candidate.pt'
    if not path.exists():commit(path,q)
    assert state_error(q,rt.load_st(path))==0
    res=assess_one(i,tag);official=d/'official';ref=b.ref(i)
    pb=b.assess.native('PB',official,ref);pl=b.assess.native('PLIF',official,ref)
    old=b.previous(i)/'official';a,missing=mapped(official);o,oldmissing=mapped(old)
    assert pb['status']==pl['status']=='MEASURED' and not pb.get('missing_check_columns')
    issues=[]
    if b.assess.pb_outcome(pb)!=True:issues.append('PB')
    if pl['f1']!=1 or (sig(old)&sig(ref))-sig(official) or o-a or len(missing)>len(oldmissing):issues.append('contact')
    if res['pose_A']>=2 or res['covalent_error_A']>=.0005:issues.append('pose/bond')
    for key in ('pp','ca'):
        if res[key]['new']:issues.append(key)
    return dict(pb=b.assess.pb_outcome(pb),plif=pl['f1'],rmsd=res['pose_A'],pp=res['pp']['new'],ca=res['ca']['new'],
                missing=len(missing),fail=issues,sha=sha(path))


def refine(c,direct,ref):
    # Search translation detours with zero endpoint displacement. Approximate
    # screening never replaces the integrator or the full internal checks.
    f=dense(c,curve(c));ri=c.x['prot_atom_res_index'];rng=torch.Generator().manual_seed(c.i*73+c.s)
    p0,l0,p1,l1=[torch.stack([getattr(q,k) for q in frames]) for frames in [direct,f] for k in ['prot_atom_pos','lig_atom_pos']]
    t=torch.arange(21)/20;waves=torch.sin(torch.pi*t[:,None]*torch.arange(1,4))/torch.arange(1,4).square()
    waves[[0,-1]]=0
    a,h=torch.where((c.radii-1.-torch.cdist(p0,l0,compute_mode='donot_use_mm_for_euclid_dist').amin(0))>-4.)
    def proposal(score):
        return (score['joint_arc_integral'],score['deep_per_20'])
    ranked=[]
    for scale,prot in [(1.,1.),(.85,.85),(.6,.6),(.4,.4),(.2,.2),(.1,.1),(.04,.04),(.02,.02),(.01,.01),(1.,0.),(.5,0.),(.2,0.)]:
        p=torch.lerp(p0,p1,prot);l=torch.lerp(l0,l1,scale)
        for j in range(38):
            delta=waves@torch.randn((3,3),generator=rng)*(.22*scale if j else 0.)
            y=l+torch.nn.functional.interpolate(delta.T[None],641,mode='linear',align_corners=True)[0].T[:,None]
            for n in (16,32):
                sl=slice(None,None,32//n);r=ref[0][n][0]
                dep=c.radii[a,h]-.4-(p[sl,a]-y[sl,h]).norm(dim=-1)
                z=summarize_local(dep,p[sl],y[sl],n,ri[a],c.local,len(c.site))
                if any(z[k]>r[k] for k in ('new_pairs','recurrent','res_recur','longest','last','residue_longest','long10','residue_long10')):break
                if any(z[k]>r[k]+.001 for k in ('tail','late')) or set(z['res10'])-set(r['res10']):break
                if z['peak']>r['peak']+.01 or z['ligand_roughness']>r['ligand_roughness']+1e-7:break
                if any(z[k]>=r[k]-.001 for k in ('pl_arc_integral','joint_arc_integral','deep_per_20')):break
            else:ranked.append((proposal(z),scale,prot,delta))
    print('screen',c.tag,len(ranked),flush=True)
    for _,scale,prot,delta in sorted(ranked,key=lambda z:z[0])[:10]:yield scale,prot,delta


def one(job):
    i,s,mode=job;c=case(i,s);tag=f'route_{s}_{mode}';d=b.folder(i)/tag;d.mkdir(exist_ok=True,parents=True)
    if (d/'pass.json').exists():return read(d/'pass.json')
    direct=dense(c,c.base);goal=direct[-1]
    delta=state_error(goal,c.goal);print(c.tag,'decode',delta,flush=True)
    ref=inspect(c,direct)
    options=[(1.,1.,None)] if mode=='full' else refine(c,direct,ref)
    for j,(scale,prot,shift) in enumerate(options):
        v=curve(c,scale,prot,shift);f=dense(c,v);err=state_error(f[-1],goal)
        raw=max(float((u-w).abs().max()) for u,w in zip(chart(f[-1]),chart(c.goal)) if u.numel())
        assert max(err,raw)<.0005,(c.tag,err,raw)
        tests,bad=compare(ref,inspect(c,f));r=tests['32']['actual']
        print(c.tag,mode,j,round(r['joint_arc_integral'],3),round(r['min_ocn'],1),round(r['max_acn'],1),bad,flush=True)
        detail=dict(stats=tests,fail=bad,err=err,raw=raw,decode=delta)
        if shift is not None:detail.update(scale=scale,prot=prot,shift=shift.tolist())
        frozen(d/f'candidate_{j}.json',detail)
        if bad:continue
        nodes=f[::32];off=0.;rng=random.Random(i*1000+s)
        for k,vel in enumerate(zip(*v,strict=True)):
            for part in (.5,rng.uniform(.01,.99)):
                q=advance(c,nodes[k],vel,.05*part)
                off=max(off,state_error(advance(c,q,vel,.05*(1-part)),nodes[k+1]))
        assert off<.0005
        official=certify(i,tag,d,nodes[-1]);frozen(d/'official_audit.json',official)
        assert not official['fail'],official
        packet=dict(i=i,seed=s,uid=c.uid,build=c.build,v=v,nodes=nodes,decoder=db.DEC,goal=c.goal_id,
                    masks=c.masks,weights=c.weights,source=c.old['initial'],old=c.old['digest'],topology=c.meta['topology'])
        path=D/'paths'/f'{c.tag}_{mode}.pt'
        if not path.exists():commit(path,packet)
        loaded=rt.load_st(path);assert rt.checksum(loaded['v'])==rt.checksum(v) and loaded['goal']==c.goal_id
        result=dict(i=i,s=s,path=str(path),sha=sha(path),goal=c.goal_id,q0=c.old['initial'],official=official,slot=j,
                    err=err,raw=raw,off=off,decode=delta,review=str(d/f'candidate_{j}.json'),source=sha(Path(__file__)))
        frozen(d/'pass.json',result);return result
    return None


def checked(job):
    try:return one(job)
    except Exception:print('ERROR',job,traceback.format_exc(),flush=True)


if __name__=='__main__':
    mode=sys.argv[1];items=sys.argv[2:]
    jobs=[(i,s,mode) for i,s in db.pairs() if not items or f'{i}_{s}' in items]
    assert jobs and mode in ('full','refine')
    with ProcessPoolExecutor(min(12,len(jobs)),mp_context=multiprocessing.get_context('fork')) as pool:
        done=list(pool.map(checked,jobs))
    print('NOT PASSED',[j for j,r in zip(jobs,done) if not r]);sys.exit(int(not all(done)))
