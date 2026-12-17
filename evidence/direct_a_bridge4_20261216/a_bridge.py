"""Bound 20-state intervention comparison. Original checkpoint predicts suffix with matched tape."""
import dsal_runtime as rt
from dsal_runtime import db,torch
import dsal_io as io
from pathlib import Path
import sys,os,math
import numpy as np
R=db.ROOT
FIT=R.parent/'dsal_fit4_20261216'
RAW=R.parent/'dsal_frozen_response_20261216'
M=R.parent/'real_recovery_m4_20261216'
PLAN='9b816575050acc71c0e1a6a5edabca3f40fa4f7a6efca15fd7de17aefadaafe2'
LEDGER='18aae1dd3f4c6d7a830c94f4697c1d42b0579ba56745116036e365c373e5aadc'
def bind():
    assert db.digest(M/'admitted.json')==LEDGER and db.digest(M/'suffix2/plan.json')==PLAN
    allrows={r['key']:r for r in db.read(M/'admitted.json')}
    tasks=db.read(M/'suffix2/plan.json')['tasks']
    assert len(allrows)==len(tasks)==len(set(t['key']for t in tasks))==20
    out=[]
    for z in tasks:
        r=allrows[z['key']]
        assert (z['i'],z['s'])in db.pairs() and z['prefix']==r['prefix'] and z['arm']==r['arm']
        h=M/r['prefix']/r['key'];q=db.read(h/'audit.json')['selection']
        assert db.digest(h/'bridge.pt')==q['sha']==z['digest'] and q['k']==r['k'] and not q['bad']
        out.append(dict(**z,k=q['k'],n=q['n'],before=r['before']['pb'],accepted=not r['bad']))
    assert sum(not r['before']for r in out)==5 and sum(r['accepted']for r in out)==13
    assert sum(r['k']+r['n']==20 for r in out)==1
    return out
def get(r):
    key=r['key'];f=M/r['prefix']/key/'bridge.pt'
    assert db.digest(f)==r['digest']
    with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,type(np.dtype(np.float64))]):
        bridge=rt.load_st(f)
    src=RAW/r['arm']/db.tag(r['i'],r['s'])
    assert bridge['source']==db.read(src.with_suffix('.json')) and db.digest(src.with_suffix('.pt'))==bridge['source']['sha']
    source=rt.load_st(src.with_suffix('.pt'))
    old=M/'suffix2'/key
    assert db.digest(old.with_suffix('.pt'))==db.read(old.with_suffix('.json'))['sha']
    one=rt.load_st(old.with_suffix('.pt'))
    assert bridge['source']['decoder']==db.DEC and rt.k20.state_hash(source['states'][r['k']],torch)==rt.k20.state_hash(bridge['nodes'][0],torch)
    return bridge,source,one
def err(x,y):return max(float((getattr(x,w)-getattr(y,w)).norm(dim=-1).max()) for w in ('prot_atom_pos','lig_atom_pos'))
@torch.no_grad()
def execute():
    rank=int(os.environ['DSAL_RANK'])
    assert sys.argv[1:] == ['bridge','B','bridges'] and torch.cuda.device_count()==1
    assert rt.CARDS[[6,7][rank]]==os.environ['CUDA_VISIBLE_DEVICES']
    dev=torch.device('cuda:0');cache={}
    model,opt=rt.create(dev,optimizer=False);assert opt is None
    model.eval().requires_grad_(False)
    calls=0;summary=[];roster=bind()
    folder=R/'runs/bridges/B'
    # Interleave per original model so every job remains bound to its own policy.
    for arm in ('parent','G','D'):
        expected=io.PARENT_MODEL
        if arm!='parent':
            path=FIT/'runs/fit50'/arm
            assert io.hashfile(path/'step200.pt')==db.read(path/'epoch50.json')['digest']
            model.load_state_dict(rt.load_st(path/'step200.pt')['model'],strict=True)
            expected=db.read(path/'complete.json')['model']
        assert rt.checksum(model.state_dict())==expected
        local=sorted([z for z in roster if z['arm']==arm],key=lambda t:(t['k'],t['key']))[rank::2]
        for row in local:
            b,src,old=get(row);k=row['k'];n=row['n'];meta=b['source']
            c=rt.init_inference(row['i'],row['s'],dev,cache,True)
            assert meta['model']==expected and meta['q0']==c.q0 and meta['tape']==c.tape and meta['uid']==c.uid and meta['build']==c.build
            assert torch.equal(c.idx.cpu(),b['idx']) and torch.equal(c.site.cpu(),b['site'])
            out=dict(task=row,source=meta,conditions={})
            for condition,m in [('first',1),('full',n)]:
                state=db.map_state(src['states'][k],dev)
                nodes=[db.map_state(state,'cpu')];vs=[];prescribed=[]
                for j in range(k,20):
                    if j<k+m:
                        v=tuple(t[j-k].to(dev) for t in b['v'])
                    else:
                        rt.seed(c.tape[j])
                        v=db.elt(rt.forward(model,c,state));calls+=1
                    state=db.advance(c.x,state,v,.05,c.idx)
                    z=db.map_state(state,'cpu')
                    nodes.append(z);vs.append(tuple(t.cpu() for t in v))
                    if j<k+m:prescribed.append(err(z,b['nodes'][j-k+1]))
                assert len(nodes)==21-k and max(prescribed)<.0005
                prior=max(err(a,q) for a,q in zip(nodes[1:],old['states'],strict=True)) if condition=='first' else None
                out['conditions'][condition]=dict(v=tuple(torch.stack(z)for z in zip(*vs,strict=True)),nodes=nodes,
                    controlled=m,autonomous=20-k-m,ref_error=max(prescribed),rerun_error=prior)
            f=folder/(row['key']+'.pt')
            with f.open('xb')as fp:torch.save(out,fp)
            r=dict(**row,autonomous=20-k-n,model=expected,uid=c.uid,build=c.build,prior_err=out['conditions']['first']['rerun_error'],file=db.digest(f))
            io.publish(f.with_suffix('.json'),r)
            print('BRIDGE',rank,row['key'],r['autonomous'],r['prior_err'],flush=True)
            summary.append(r)
        assert rt.checksum(model.state_dict())==expected
    io.publish(folder/f'worker_{rank}.json',dict(updates=0,calls=calls,summary=summary))
if __name__=='__main__':execute()
