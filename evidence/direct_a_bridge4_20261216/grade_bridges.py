"""Compare a common real state with 0, 1, or n program steps. Teacher suffix is not used."""
from basis import *
import a_bridge as ab
import a_io as io
import dsal_base as db
from check_path import inter_residue_covalent_metrics
from run_joint import extra
import fcntl
io.patch()
R=db.ROOT;folder0=R/'runs/bridges/B'
def one(item):
    name=item['key'];i=item['i'];s=item['s'];k=item['k'];n=item['n']
    out=R/'bridge_scores'/(name+'.json')
    if out.exists():return read(out)
    header=read(folder0/(name+'.json'))
    f=folder0/(name+'.pt');assert sha(f)==header['file']
    packet=load(f);assert packet['task']==item
    bridge,src,prior=ab.get(item)
    assert packet['source']==bridge['source'] and header['model']==bridge['source']['model']
    _,x,y=k20.model_input(entries[i],'cpu',cache,BuildProfile.INPUT_ONLY);assert y is None
    idx=links(x);g=read(inp(i)/'geometry.json');assert sha(inp(i)/'geometry.json')==archive['files'][f's{i}/geometry.json']
    q=load(R/'bank'/db.tag(i,s)/'screened.pt')
    assert q['source']==packet['source']['q0']
    fixed=q['nodes'];ini=src['states'][k];dec=header['model']
    recorded=next(t for t in read(ab.M/'admitted.json')if t['key']==name)
    ids=read(inp(i)/'ref/ready.json')['atom_keys']
    pocket=q['site'][x['prot_atom_res_index']]
    allx={'auto':dict(controlled=0,autonomous=20-k,nodes=src['states'][k:],v=tuple(t[k:]for t in src['v'])),**packet['conditions']}
    z={};sub=16;safety=Safety(g)
    for label,state in allx.items():
        nodes=state['nodes'];v=state['v'];p=state['controlled'];a=state['autonomous']
        assert len(nodes)==21-k and k+p+a==20 and p=={'first':1,'full':n,'auto':0}[label]
        assert k20.state_hash(nodes[0],torch)==k20.state_hash(ini,torch)
        if label=='full':assert state_error(nodes[n],fixed[k+n])<.0005
        gap=0.;frames=[ini]
        for j,vel in enumerate(zip(*v,strict=True)):
            for m in range(1,sub+1):
                t=db.advance(x,nodes[j],vel,.05*m/sub,idx)
                frames.append(t if m<sub else nodes[j+1])
            gap=max(gap,state_error(t,nodes[j+1]))
        assert gap<.0005
        # Score the common interval k..20 only. Identical prefix cancels in the burden integral.
        prot=torch.stack([w.prot_atom_pos for w in frames]);lig=torch.stack([w.lig_atom_pos for w in frames])
        pl=(masks_radii(g)[2]-.4-distances(prot,lig)).relu()
        h=(pl-.6).relu().sum((1,2))
        ds=(.5*(prot[:,pocket].diff(dim=0).square().sum(-1).mean(-1)+lig.diff(dim=0).square().sum(-1).mean(-1))).sqrt()
        mid=n*sub
        def integral(start,stop):
            return float((.5*(h[start:stop]+h[start+1:stop+1])*ds[start:stop]).sum())
        metrics=dict(integral=integral(0,len(ds)),bridge_arc=integral(0,mid),after_arc=integral(mid,len(ds)),peak=float(pl.max()),deep=float(h[1:].sum()/sub),
            peak_after=float(pl[mid:].max()),min_ratio=float((distances(prot[-1:],lig[-1:])[0]/masks_radii(g)[2]).min()),max_err=gap)
        occ=deg(prot[:,idx[:,[3,2,4]]])
        metrics['terminal_folds']=[idx[h].tolist()for h in torch.where(occ[-1]<30)[0].tolist()]
        metrics['path_folds']=[idx[h].tolist()for h in torch.where((occ<30).any(0))[0].tolist()]
        if label in ['auto','first']:
            key0='before' if label=='auto' else 'after'
            original=recorded[key0]
            loc=ab.M/f's{i}'/original['files']
            # Require an exact node match before reusing a formal endpoint.
            if state_error(load(loc/'candidate.pt'),nodes[-1])!=0.:
                loc=None
        else:loc=None
        if loc is None:
            dest=folder(i)/f'{name}_{label}'
            dest.mkdir(exist_ok=True,parents=True)
            path=dest/'candidate.pt'
            if not path.exists():torch.save(nodes[-1],path)
            assert state_error(load(path),nodes[-1])==0.
            official=assess_one(i,dest.name);assert official['source']==sha(path)
            loc=dest
            pb=assess.native('PB',dest/'official',ref(i));plif=assess.native('PLIF',dest/'official',ref(i))
            assert pb['status']==plif['status']=='MEASURED' and not pb['missing_check_columns']
            pose=official['pose_A']
        else:
            pb=read(loc/'official/PB.json');plif=read(loc/'official/PLIF.json')
            pose=original['pose']
        assert type(assess.pb_outcome(pb))==bool and plif['status']=='MEASURED'
        native0=native(loc)
        events={k:{u:t['absolute'] for u,t in e.items() if t['new']} for k,e in native0.items()}
        hits=sig(loc/'official')&sig(ref(i))
        assert sum(hits.values())==plif['true_positive']
        if label!='full':assert abs(pose-original['pose'])<.0005 and assess.pb_outcome(pb)==original['pb']
        z[label]=dict(pose=pose,pb=assess.pb_outcome(pb),joint=pose<2 and assess.pb_outcome(pb),
            recall=plif['count_recall'],n=plif['native_count'],tp=plif['true_positive'],f1=plif['f1'],hits={str(a):v for a,v in hits.items()},
            failures=[j for j,b in pb['checks'].items()if b is False],events=events,folder=str(loc),prot_err_at_join=state_error(nodes[n],fixed[k+n]),controlled=p,remaining=a,**metrics)
    for label in ['first','full']:
        for key in ['pp','ca']:
            a=z['auto']['events'][key];b=z[label]['events'][key]
            z[label][key+'_new']=sorted(set(b)-set(a));z[label][key+'_removed']=sorted(set(a)-set(b))
    entry=dict(**item,pdb=TEST[i][0],left=k20.state_hash(ini,torch),model=dec,rerun_error=header['prior_err'],out=z,source=header['file'])
    io.publish(out,entry)
    print('SCORED',name,n,20-k-n,[(z[l]['joint'],z[l]['tp']) for l in ['auto','first','full']],flush=True)
    return entry
def main():
    t=ab.bind()
    lock=(R/'bridge_grade.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=list(t);start=time.monotonic();jobs0=[]
    with ProcessPoolExecutor(12) as pool:
        while pending:
            for r in list(pending):
                if (folder0/(r['key']+'.json')).is_file():
                    jobs0.append(pool.submit(one,r));pending.remove(r)
            if not pending:break
            if (R/'bridges_exit.json').exists() or (R/'error.json').exists() or time.monotonic()-start>1800:raise RuntimeError(pending)
            time.sleep(3)
        z=list(r.result() for r in jobs0)
    z.sort(key=lambda x:x['key']);assert len(z)==20
    io.publish(R/'bridge_done.json',dict(n=len(z),files={x['key']:sha(R/'bridge_scores'/(x['key']+'.json')) for x in z},time=time.time()))
    print('BRIDGE_COMPLETE',flush=True)
if __name__=='__main__':main()
