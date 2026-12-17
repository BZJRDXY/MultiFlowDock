"""Offline Ed binding from the frozen physical endpoints. No training or saved generated-state input."""
from dsal_bank import *
from oxygen import oxygen_select
from check_path import inter_residue_covalent_metrics
from dsal_io import hashfile
PRIOR=ROOT.parent/'dsal_fit4_20261216'
def prepare(job):
    i,s=job;c=prep(i,s)
    src=ROOT/'bank'/db.tag(i,s)/'screened.pt';q=load(src)
    row=read(ROOT/'screened.json')['rows'][db.tag(i,s)]
    assert row['sha']==sha(src)==sha(PRIOR/'bank'/db.tag(i,s)/'screened.pt')
    assert q['source']==row['q0']==k20.state_hash(c.start,torch)
    assert q['uid']==row['uid'] and q['build']==row['build'] and torch.equal(q['site'],c.site) and torch.equal(q['idx'],c.idx)
    assert q['goal']==sha(db.OLD.parent/'endpoint_backbone4_20261216'/f's{i}/end100/candidate.pt')
    old=read(db.OLD/rows[i,s]['folder']/'results.json')
    assert old['target_hash']==q['goal'] and old['input_hash']==q['source']
    assert old['decoder']==q['decoder']==db.DEC and old['state_module']==db.SOURCE
    v=c.v
    for j,m in [(2,c.tm),(3,c.fm),(4,c.fm),(5,c.cm)]:
        assert not (v[j]-q['v'][j])[:,~m].any()
    u=repeat(c,c.start,[db.field(v,j) for j in range(20)],16)
    f=u[::16];o=q['nodes'][-1]
    err=state_error(f[-1],o);ce=chart_err(f[-1],o)
    fixed=state_error(f[-1],c.goal)
    assert max(err,ce,fixed)<.0005
    p=torch.stack([r.prot_atom_pos for r in u]);l=torch.stack([r.lig_atom_pos for r in u])
    j=c.idx[c.h];ang=deg(p[:,j[[3,2,4]]]);bend=deg(p[:,j[[1,2,4]]])
    delta=max(inter_residue_covalent_metrics(z,c.x)['covalent_length_max_error_to_input_a']for z in u)
    assert delta<.0005
    a=old['metrics']['Ed'];assert abs(float(ang.min())-a['angles']['ocn'][0])<.005
    deep=(masks_radii(c.g)[2]-1.-distances(p,l)).relu().sum((1,2))
    ds=(.5*(p[:,c.local].diff(dim=0).square().sum(-1).mean(-1)+l.diff(dim=0).square().sum(-1).mean(-1))).sqrt()
    arc=float(((deep[1:]+deep[:-1])*.5*ds).sum())
    assert abs(arc-a['joint_arc_integral'])<.005
    # Original historical slots. Recompute each sampled state and round-trip to the next node.
    b=dict(q,nodes=f,v=v,extra={},schema='Ed_frozen',approved=False)
    maxerr=0.;changed=0;h={}
    for slot in db.times(i,s):
        t=slot['k'];z,target,on=db.sample(c.x,b,slot,'G')
        assert not on and abs(float(z.t)-slot['t'])<.000001
        v0=db.elt(target)
        loss,_=dynamic_v2_flow_loss(dyn.DynamicV2Output(*v0),target,q['weights'],inputs=c.x,state=z)
        assert loss.item()==0
        end=db.advance(c.x,z,v0,(t+1)/20-slot['t'],c.idx)
        maxerr=max(maxerr,state_error(end,f[t+1]),chart_err(end,f[t+1]))
        changed+=int(any(not torch.equal(a,w) for a,w in zip(v0,db.field(q['v'],t))))
        h[f"{t}_{slot['j']}"]=k20.state_hash(z,torch)
    assert maxerr<.0005 and len(h)==100
    out=ROOT/'Ed';out.mkdir(exist_ok=True);file=out/(db.tag(i,s)+'.pt')
    if not file.exists():
        with file.open('xb')as fp:torch.save(b,fp)
    r=load(file)
    assert all(torch.equal(j,w) for j,w in zip(v,r['v'])) and all(state_error(a,z)==0 for a,z in zip(f,r['nodes']))
    val=dict(i=i,s=s,pdb=TEST[i][0],start=q['source'],goal=q['goal'],uid=q['uid'],build=q['build'],sha=sha(file),original=row['sha'],end_error=err,
        raw=ce,original_goal_error=fixed,inter=delta,ocn_min=float(ang.min()),acn_max=float(bend.max()),arc=arc,G_arc=old['metrics']['G']['joint_arc_integral'],error=maxerr,different=changed,h=h)
    print('READY',i,s,err,maxerr,val['ocn_min'],flush=True)
    return db.tag(i,s),val
if __name__=='__main__':
    assert sha(ROOT/'screened.json')==sha(PRIOR/'screened.json')=='51dd6cdd3ae1ec4d68165c993feb4d7e4dddcb2ea1d0c54a4f8610bd321461a6'
    with ProcessPoolExecutor(12) as pool:d=dict(pool.map(prepare,db.pairs()))
    assert len(set(t['start'] for t in d.values()))==12 and len(set(t['goal'] for t in d.values()))==4
    db.write(ROOT/'direct.json',dict(rows=d,samples=1200,base=db.CKHASH,plan=sha(ROOT/'screened.json'),dec=db.DEC,source=db.SOURCE,builder=sha(Path(__file__))))
    print('READY ALL',sha(ROOT/'direct.json'),flush=True)
