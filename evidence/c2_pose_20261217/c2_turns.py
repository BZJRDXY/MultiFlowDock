"""Short initial orientation labels only. Never advertise as full joint paths."""
from c2_common import *
from c2_starts import draw
import c1bank as bank
from concurrent.futures import ProcessPoolExecutor
import multiprocessing, math

def turn_candidates(c,q):
    goal=c.goal.lig_rotation
    # Space-frame SO(3) tangent. Do not use absolute atom xyz as direction labels.
    v=bank.endpoint_velocity(q,c.goal)
    straight=v[1].double().reshape(3)
    if not .02<float(straight.norm())<math.pi-.015:return None,'ambiguous'
    n=straight/straight.norm()
    U=q.lig_rotation[0].double()
    trial=[straight]
    for axis in U.T:
        perp=torch.linalg.cross(n,axis)
        if perp.norm()<1.e-6:continue
        perp=perp/perp.norm()
        for strength in (.6,1.4):
            for sign in (-1,1):
                d=n+sign*strength*perp
                trial.append(straight.norm()*d/d.norm())
    rays=torch.stack(trial)
    rays=torch.cat([rays,rays*.5,rays*.25]).to(v[1])
    stay=list(v);stay[1]=torch.zeros_like(v[1])
    # Score only the marginal turn; other movements are identical for all proposals.
    row=torch.ones(len(rays),dtype=torch.bool)
    costs=torch.zeros(len(rays))
    checks=[];nonturn=[]
    for h in (.025,.05):
        base=bank.advance(c,q,stay,h);nonturn.append(base)
        center=base.lig_translation;L0=base.lig_atom_pos
        x=(L0-center).unsqueeze(0)@sm.so3_exp(h*rays).transpose(1,2)+center
        def deep(lig):
            return (c.radii-1.-torch.cdist(base.prot_atom_pos,lig,compute_mode='donot_use_mm_for_euclid_dist')).relu()
        z0=deep(L0);z=deep(x)
        total=z.sum((1,2))-z0.sum();peak=z.amax((1,2))-z0.max()
        transfer=torch.where(z0==0.,z,0.).amax((1,2))
        checks.append((total,peak,transfer))
        row &= (total<=.01)&(peak<=.01)&(transfer<=.01)
        costs+=peak.relu()+.25*total.relu()+transfer
    next_rot=sm.so3_exp(.05*rays.double())@U
    err=sm.so3_log(goal.double()@next_rot.transpose(1,2)).norm(dim=-1)
    gain=(straight.norm()-err)/(.05*straight.norm())
    row&=gain>.10
    for j in torch.argsort(gain-costs,descending=True).tolist():
        if not row[j]:continue
        u=list(v);u[1]=rays[j:j+1]
        ok=True;summary=[]
        for h,b in zip((.025,.05),nonturn):
            step=bank.advance(c,q,u,h)
            x=bank.measure(c,step);ctrl=bank.measure(c,b)
            # Relative only to the exact same step with angular velocity zero.
            diff=[e-f for e,f in zip(x.quality,ctrl.quality)]
            transfer=float(torch.where(ctrl.deep==0,x.deep,0.).max())
            summary.append(dict(delta=diff,transfer=transfer))
            if max(diff+[transfer])>.010001 or x.bond>=.0005 or x.fold.any():ok=False
        if ok:
            return rays[j:j+1],dict(proxy=summary,turn_deg=float(.05*rays[j].norm()*180/math.pi),fraction=float(gain[j]))
    return None,'guard'

def prepare(i):
    starts=read(DEST/'starts.json')
    assert starts['code']==sha(HERE/'c2_starts.py') and starts['input_sha']==sha(L.D/'inputs.json')
    c=bank.case(i,101);_,d=bank.route(i,101);c.contacts,_=bank.contacts(c,d)
    label=[];info=[]
    for r in starts['rows']:
        if r['i']!=i:continue
        q=draw(c,r['seed'])
        assert c.uid==r['uid'] and c.build==r['build'] and k20.state_hash(q,torch)==r['q0']
        angle,reason=turn_candidates(c,q)
        info.append(dict(seed=r['seed'],accepted=angle is not None,result=reason))
        if angle is not None:label.append(dict(q=q,velocity=angle,seed=r['seed'],q0=r['q0']))
    assert len(info)==9
    path=DEST/f'first_{i}.pt'
    digest=commit(path,label)
    print(CASES[i],len(label),'of',len(info))
    return dict(i=i,count=len(label),records=info,sha=digest,goal=c.goal_id)

if __name__=='__main__':
    plan()
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('fork')) as pool:
        items=list(pool.map(prepare,CASES))
    frozen(DEST/'turns.json',dict(source=sha(DEST/'starts.json'),code=sha(Path(__file__)),items=items,admitted=sum(r['count'] for r in items)))
