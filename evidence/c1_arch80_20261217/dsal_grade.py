"""CPU scoring. Training-start diagnostics and locked evaluation use disjoint manifests."""
import dsal_base as db
from basis import *
from check_path import inter_residue_covalent_metrics
from run_joint import extra
from concurrent.futures import ProcessPoolExecutor,as_completed
def get_result(i,s,decoder,source,sub=16,full=False):
    name=db.tag(i,s)+'_'+decoder
    d=ROOT/'testing'/source
    m=read(d/(name+'.json'));f=d/m['path']
    dest=folder(i)/source/name
    dest.mkdir(exist_ok=True,parents=True)
    out=dest/f'check{sub}.json'
    if out.exists():
        assert read(out)['pathhash']==m['digest']==sha(f)
        return read(out)
    assert sha(f)==m['digest']
    packet=load(f);states=packet['states'];v=packet['v']
    locked=read(ROOT/'locked.json')
    if full:q0=next(t['q0'] for t in locked['evaluation'] if t['i']==i and t['seed']==s)
    else:q0=locked['rows'][db.tag(i,s)]['q0']
    assert packet['source']==q0==k20.state_hash(states[0],torch) and len(states)==21 and len(v)==6
    assert packet['decoder']==(db.DEC if decoder=='oxygen' else 'original')
    assert packet['uid']==entries[i]['sample_uid'] and packet['build']==entries[i]['PT']['sample_build_uid']
    assert db.tape(i,(s-1976000-100*i) if full else s,not full)[1]==packet['tape']
    _,x,y=k20.model_input(entries[i],'cpu',cache,BuildProfile.INPUT_ONLY);assert y is None
    site=torch.tensor(read(inp(i)/'site.json')['mask'],dtype=torch.bool)
    idx=links(x);g=read(inp(i)/'geometry.json')
    assert sha(inp(i)/'geometry.json')==archive['files'][f's{i}/geometry.json']
    assert k20.state_hash(dyn.build_inference_state(x,site,generator=torch.Generator().manual_seed(s)),torch)==q0
    # Anchored replay from every measured left state. Avoid compounding cross-device roundoff.
    pts=[states[0]];diff=[]
    for j,vel in enumerate(zip(*v,strict=True)):
        for k in range(1,sub+1):
            st=db.advance(x,states[j],vel,k/(20*sub),idx,decoder=='oxygen')
            pts.append(st if k<sub else states[j+1])
        diff.append(state_error(st,states[j+1]))
    if max(diff)>.0005:raise ValueError(('replay mismatch',max(diff)))
    path=dest/'candidate.pt'
    if not path.exists():torch.save(states[-1],path)
    assert state_error(load(path),states[-1])==0
    z=assess_one(i,str(dest.relative_to(folder(i))))
    assert z['source']==sha(path)
    pb=assess.native('PB',dest/'official',ref(i));pl=assess.native('PLIF',dest/'official',ref(i))
    assert pb['status']==pl['status']=='MEASURED' and not pb['missing_check_columns']
    passed=assess.pb_outcome(pb)
    assert type(passed)==bool and pl['f1']!=None
    metrics,_=summarize(x,g,pts,states[-1],Safety(g),sub)
    context=SimpleNamespace(ri=x['prot_atom_res_index'],local=site[x['prot_atom_res_index']],p=torch.stack([a.prot_atom_pos for a in pts[::sub//2]]))
    metrics.update(extra(context,g,pts,x,sub))
    pos=torch.stack([a.prot_atom_pos for a in pts])
    h=target(i,[key(row) for row in read(inp(i)/'ref/ready.json')['atom_keys']],idx)
    occ=deg(pos[:,idx[:,[3,2,4]]]);acn=deg(pos[:,idx[:,[1,2,4]]])
    def min_info(t):
        return [float(t[:,h].min()),float(t[-1,h]),float(t[:,h].max())]
    native_hits=sig(dest/'official')&sig(ref(i))
    bound=read(dest/'official/PB.json')
    result=dict(i=i,s=s,decoder=decoder,pdb=TEST[i][0],uid=packet['uid'],q0=q0,pathhash=m['digest'],sub=sub,replay=max(diff),pose=z['pose_A'],pb=passed,S2=z['pose_A']<2,joint=bool(passed and z['pose_A']<2),f1=pl['f1'],hits={str(k):v for k,v in native_hits.items()},
        pp=z['pp']['new'],angle=z['ca']['new'],ppSeverity=z['pp']['total'],angleSeverity=z['ca']['total'],R5=z['BB_R5_A'],side=z['SC_R5_resmacro_A'],ocn=min_info(occ),acn=min_info(acn),folds_end=int((occ[-1]<30).sum()),folds_path=int((occ<30).any(0).sum()),linear_path=int((acn>150).any(0).sum()),
        failed_pb=[k for k,v in bound['checks'].items() if v is False],summary=metrics)
    db.write(out,result)
    print('SCORE',i,s,decoder,result['joint'],round(z['pose_A'],3),result['pp'],result['angle'],max(diff),flush=True)
    return result
def one(x):
    try:return get_result(*x)
    except Exception:
        print('ERROR',x,traceback.format_exc(),flush=True);raise
def collect(name='father01',full=False):
    if full:
        tasks=[(o['i'],o['seed'],'oxygen',name,16,True) for o in read(ROOT/'locked.json')['evaluation']]
    else:tasks=[(i,s,t,name) for i,s in db.pairs() for t in ['original','oxygen']]
    source=ROOT/'testing'/name
    remaining=set(tasks)
    started=time.monotonic();assigned=[]
    with ProcessPoolExecutor(10) as pool:
        while remaining:
            for x in sorted(remaining):
                i,s,tag=x[:3]
                if (source/(db.tag(i,s)+'_'+tag+'.json')).exists():
                    assigned.append(pool.submit(one,x));remaining.remove(x)
            if not remaining:break
            if (source/'exit.json').exists() or time.monotonic()-started>2600:raise RuntimeError(('missing',remaining))
            time.sleep(3)
        result=[v.result() for v in assigned]
    assert len(result)==len(tasks)
    db.write(ROOT/(name+'_scores.json'),sorted(result,key=lambda t:(t['i'],t['s'],t['decoder'])))
if __name__=='__main__':collect(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='full')
