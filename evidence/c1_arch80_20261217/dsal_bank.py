"""Offline preparation ONLY. All decoded states are validated by the original integrator.
CPU work never executes a model. G and D share identical slot clocks and parent origins.
"""
import dsal_base as db
from basis import *
from check_path import inter_residue_covalent_metrics
from multiflowdock.dynamic_v2.loss import dynamic_v2_flow_loss
from dataclasses import replace
import random,math
ROOT=db.ROOT
require=db.require
rows=db.bindings()
assert db.digest(Path(dyn.__file__))==db.SOURCE
def load_g(c):
    r=rows[c.i,c.s]
    d=db.OLD/r['folder']
    f=d/'path.pt';assert sha(f)==r['digest']
    q=load(f)
    assert q['uid']==r['uid']==records[c.i]['uid'] and r['build']==entries[c.i]['PT']['sample_build_uid']
    assert q['decoder']==db.DEC and q['goal']==c.ref['goal'] and q['source']==k20.state_hash(c.start,torch)
    assert state_error(q['nodes'][0],c.start)==0 and state_error(q['nodes'][-1],c.goal)<.0005
    assert not read(d/'review.json')['reject'] and not read(d/'dense.json')['check32']['guard']
    assert set(r['strict_old'])<=set(['local_motion'])
    _,x,y,_=source(c.i)
    _,t=original(x,y,c.site,c.s,1.)
    q['masks']=dict(frame=t.prot_frame_mask.bool(),chi=t.prot_chi_mask.bool(),tor=t.lig_torsion_mask.bool(),rot=t.lig_rotation_mask.bool())
    q['weights']={k:y[k] for k in ('target_res_frame_loss_weight','target_chi_loss_weight')}
    q.update(idx=c.idx,site=c.site,extra={},build=r['build'],legacy=r['strict_old'],source_file=r['digest'])
    assert q['masks']['rot'].all() and torch.equal(q['masks']['tor'],c.tm)
    return q
def vee(p,q):
    a=chart(p);b=chart(q)
    return tuple(((dyn.so3_log(y.double()@x.double().transpose(-1,-2)) if j in [1,4] else y.double()-x.double())*20).float() for j,(x,y) in enumerate(zip(a,b)))
def chart_err(p,q):
    return max(float((a-b).abs().max()) for a,b in zip(chart(p),chart(q)) if a.numel())
def beta(j):
    x=j/4.
    return (1.-x)**2*(1.+2*x)
def motion(c,q,delta,weight):
    if not weight:return q
    # A local geometry displacement, not a denoising step or a new time.
    z=db.advance(c.x,q,tuple(a*weight for a in delta),1.,c.idx,decoder=False)
    return db.phys(c.x,replace(z,t=q.t),c.idx)
def direction(c,q,k,kind):
    # Choose an exposed atom pair and an axis that actually displaces either partner.
    # The axes are fixed in the raw independent chart across this window.
    p=q.prot_atom_pos;l=q.lig_atom_pos
    z=masks_radii(c.g)[2]-1.-distances(p[None],l[None])[0]
    gen=torch.Generator().manual_seed(30000*c.i+c.s*100+k+kind*11)
    d=[torch.zeros_like(t[0]) for t in c.u]
    x=c.x;ri=x['prot_atom_res_index']
    val,order=z.flatten().sort(descending=True)
    def axis(prefix,allowed,n):
        if prefix=='prot_chi':
            inds=x['prot_chi_group_index'];ptr=x['prot_chi_group_ptr']
        else:
            inds=x['lig_torsion_group_indices'];ptr=x['lig_torsion_group_ptr']
        if not len(inds):return torch.full((n,),-1,dtype=torch.long)
        ids=torch.repeat_interleave(torch.arange(len(allowed)),ptr.diff())
        take=allowed[ids]
        lookup=torch.full((n,),-1,dtype=torch.long)
        lookup[inds[take]]=ids[take]
        return lookup
    chi=axis('prot_chi',c.cm,len(p));tor=axis('lig_torsion',c.tm,len(l))
    valid=(chi[order//len(l)]>=0) if kind==0 else ((tor[order%len(l)]>=0) if kind==1 else c.fm[ri[order//len(l)]])
    filtered=order[valid][:10]
    if not len(filtered):filtered=order[:5]
    a,b=divmod(int(filtered[(k+c.s+kind)%min(3,len(filtered))]),len(l))
    step=unit3((p[a]-l[b])[None])[0]
    d[0][0]=step*(.15 if kind!=2 else .075)
    d[1][0]=unit3(torch.linalg.cross(l[b]-q.lig_translation[0],step)[None])[0]*math.radians(3 if kind==1 else 1.)
    if kind==1 and tor[b]>=0:d[2][tor[b]]=math.radians(5)
    if kind==0 and chi[a]>=0:d[5][chi[a]]=math.radians(5)
    rid=int(ri[a])
    if kind==2 and c.fm[rid]:
        d[3][rid]=-step*.05
        vec=unit3(torch.randn((1,3),generator=gen))[0]
        d[4][rid]=vec*math.radians(2)
        if chi[a]>=0:d[5][chi[a]]=math.radians(2)
    return tuple(d),(a,b)
def guard(c,safe,q):
    p=q.prot_atom_pos;l=q.lig_atom_pos
    z=(masks_radii(c.g)[2]-1.-distances(p[None],l[None])[0]).relu()
    ev=safe.assess(q)
    ang=deg(p[c.idx[:,[3,2,4]]]);tri=deg(p[c.idx[:,[1,2,4]]])
    return dict(pl=z,ev=ev,fold=(ang<30)|(tri>150),bond=inter_residue_covalent_metrics(q,c.x)['covalent_length_max_error_to_input_a'])
def measures(a):
    return [float(a['pl'].sum()),float(a['pl'].max())]+[sum(a['ev'][k].values()) for k in ('pp','ll','angle')]
def comparison(a,b):
    aa=measures(a);bb=measures(b)
    return [x-y for x,y in zip(aa,bb)]
def harmful(a,b):
    # No extra severe protein or ligand internal event relative to b.
    if a['bond']>=.0005 or (a['fold']&~b['fold']).any():return True
    for k in ('pp','ll','angle'):
        threshold=.6 if k!='angle' else 0.
        for u,t in a['ev'][k].items():
            if t>threshold and t>b['ev'][k].get(u,0)+(.10 if k=='angle' else .01):return True
    return False
def repeat(c,q,vel,n):
    a=[q]
    for v in vel:
        q=a[-1]
        a.extend(db.advance(c.x,q,v,.05*j/n,c.idx) for j in range(1,n+1))
    return a
def attempt(c,p,safe,k,kind,scale,sgn,ref,sub):
    delta,pair=direction(c,p['nodes'][k],k,kind)
    refnodes=p['nodes'][k:k+5]
    route=[motion(c,q,delta,beta(j)*scale*sgn) for j,q in enumerate(refnodes)]
    vel=[]
    for j in range(4):
        target=vee(route[j],route[j+1]);orig=db.field(p['v'],k+j)
        # Keep untouched independent axes bitwise identical to the original label.
        v=tuple(torch.where((dx!=0).any(dim=-1,keepdim=True) if dx.ndim>1 else (dx!=0),t,o) for dx,t,o in zip(delta,target,orig))
        vel.append(v)
    out=repeat(c,route[0],vel,sub)
    ctrl=repeat(c,route[0],[db.field(p['v'],k+j) for j in range(4)],sub)
    endpoint=state_error(out[-1],refnodes[-1])
    raw=chart_err(out[-1],refnodes[-1])
    assert endpoint<.0005 and raw<.0005
    a=[guard(c,safe,q) for q in out]
    b=[guard(c,safe,q) for q in ctrl]
    err=state_error(out[0],refnodes[0]);ret=state_error(ctrl[-1],refnodes[-1])
    diff=np.array([comparison(r,t) for r,t in zip(a[1:],b[1:])])
    seed= comparison(a[0],ref[0])
    peak=diff.max(axis=0);mean=diff.mean(axis=0)
    # Relative to following unchanged velocity from the same offset. Positive means extra cost.
    reasons=[]
    if err<.015 or ret<.015:reasons.append('too_small')
    if not any(float(x)>lim for x,lim in zip(seed,[.005,.002,.005,.003,.05])):reasons.append('no_damage')
    if not any(x<-lim for x,lim in zip(mean,[.005,.002,.005,.003,.05])):reasons.append('no_geometry_gain')
    if mean[0]>.01 or mean[1]>.003 or peak[1]>.025:reasons.append('PL')
    if any(harmful(x,y) for x,y in zip(a[1:],b[1:])):reasons.append('internal_event')
    if any(x>lim for x,lim in zip(mean[2:],[.01,.005,.1])):reasons.append('internal_total')
    # Original contacts not yet formed are not forced at intermediate times.
    if any((z['fold']&~r['fold']).any() for z,r in zip(a,ref)):reasons.append('fold')
    new=((torch.stack([g['pl'] for g in a]).amax(0)>.02)&(torch.stack([g['pl'] for g in b]).amax(0)==0)&(torch.stack([g['pl'] for g in ref]).amax(0)==0)).sum()
    if new:reasons.append('moved_clash')
    info=dict(k=k,kind=kind,scale=scale,sign=sgn,pair=pair,initial=err,control_end=ret,end=endpoint,raw=raw,damage=seed,delta=mean.tolist(),peak=peak.tolist(),bad=reasons)
    return info,out[::sub],vel
def build(job):
    i,s=job;c=prep(i,s);q=load_g(c);safe=Safety(c.g)
    path=db.ROOT/'bank'/db.tag(i,s);path.mkdir(exist_ok=True,parents=True)
    if (path/'ready.json').exists():return
    sub=2
    attempts=[];chosen=[];clock=db.times(i,s)
    for k in db.WINDOWS:
        ref=[guard(c,safe,y) for y in repeat(c,q['nodes'][k],[db.field(q['v'],k+j) for j in range(4)],sub)]
        for sign in (1,-1):
            picks=[]
            for kind in [(c.i+s+k+j)%3 for j in range(3)]:
                for scale in (1.,.5):
                    m,n,v=attempt(c,q,safe,k,kind,scale,sign,ref,sub);attempts.append(m)
                    if m['bad']:continue
                    picks.append((m,n,v));break
                if picks:break
            if not picks:continue
            m,n,v=picks[0]
            chosen.append(m)
            for slot in clock:
                if slot.get('window')==k and slot['sign']==sign:
                    a=slot['offset']
                    q['extra'][f"{slot['k']}_{slot['j']}"]=dict(state=n[a],velocity=v[a],next=n[a+1],ref=k,sign=sign,kind=m['kind'],scale=m['scale'])
    # Validate the entire teacher readout and each used perturbed label.
    err=0.;rawerr=0.
    for z in clock:
        for arm in ['G','D']:
            if arm=='D' and f"{z['k']}_{z['j']}" not in q['extra']:continue
            st,t,active=db.sample(c.x,q,z,arm)
            assert abs(float(st.t)-z['t'])<1.e-6
            vv=db.elt(t)
            for j,mask in [(2,c.tm),(3,c.fm),(4,c.fm),(5,c.cm)]:assert not (vv[j]-q['v'][j][z['k']])[~mask].any()
            actual=db.advance(c.x,st,vv,(z['k']+1)/20-z['t'],c.idx)
            expected=q['extra'][f"{z['k']}_{z['j']}"]['next'] if active else q['nodes'][z['k']+1]
            err=max(err,state_error(actual,expected));rawerr=max(rawerr,chart_err(actual,expected))
    assert err<.0005 and rawerr<.0005
    torch.save(q,path/'slots.pt')
    out=dict(i=i,s=s,source=q['source'],uid=q['uid'],build=q['build'],moved=len(q['extra']),checked=100+len(q['extra']),err=err,raw=rawerr,chosen=chosen,
        reasons=Counter(k for m in attempts for k in m['bad']),weights=[int(c.tm.sum()),int(c.fm.sum()),int(c.cm.sum())],nprot=len(c.start.prot_atom_pos),slots=sha(path/'slots.pt'))
    db.write(path/'proposals.json',attempts);db.write(path/'ready.json',out)
    print('BANK',i,s,out['moved'],out['err'],out['reasons'],flush=True)
def worker(job):
    try:build(job)
    except Exception:print('ERROR',job,traceback.format_exc(),flush=True);raise
if __name__=='__main__':
    with ProcessPoolExecutor(12) as pool:list(pool.map(worker,db.pairs()))
