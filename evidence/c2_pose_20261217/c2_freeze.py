"""Bind a single 50-pass schedule to the subset with complete teacher evidence."""
from c2_training import *
from c2_starts import draw
import json
from collections import defaultdict

def freeze_evaluation():
    # Separate new split for parent and post-training. No labels, no ranking on quality.
    assert not torch.cuda.is_initialized()
    old=read(DEST/'starts.json')
    used={r['q0'] for r in old['rows']}
    examples=[]
    for i in CASES:
        c=context(i,'cpu',{})
        used.update(c.meta['starts'].values())
        for k in range(10):
            seed=45000000+i*100+k
            q=draw(c,seed);qid=k20.state_hash(q,torch)
            assert qid not in used and float(q.t)==0
            used.add(qid)
            rng=random.Random(62419+seed)
            examples.append(dict(i=i,number=k,seed=seed,q0=qid,uid=c.uid,build=c.build,
                          tape=[rng.getrandbits(31) for _ in range(20)]))
    assert len(examples)==60
    frozen(DEST/'k10.json',examples)

def select():
    inputs=read(DEST/'starts.json')
    assert inputs['code']==sha(HERE/'c2_starts.py')
    assert inputs['input_sha']==sha(L.D/'inputs.json')
    old=plan()
    out=[];extra={};used=set()
    for i in CASES:
        j=db.pairs().index((i,101))
        for p in range(j,j+3):
            prior=old['bank'][p]
            assert sha(Path(prior['file']))==prior['sha']
            b=rt.load_st(Path(prior['file']))['path']
            assert (b['i'],b['seed'])==db.pairs()[p] and b['decoder']==db.DEC
            assert b['source']==k20.state_hash(b['nodes'][0],torch)
            if p==j:goal=b['goal']
            assert b['source'] not in used and b['goal']==goal
            used.add(b['source'])
            out.append(dict(i=i,uid=b['uid'],build=b['build'],seed=b['seed'],q0=b['source'],
                goal=goal,base=p,record=None,digest=prior['sha']))
        extra[i]=[]
        for index,r in enumerate(t for t in inputs['rows'] if t['i']==i):
            f=OUT/f"s{i}"/f"c2_{r['seed']}"/'route.json'
            if not f.exists():break
            z=read(f)
            assert z['code']==sha(HERE/'c2_paths.py')
            if not z['accepted'] and index<3:
                f=OUT/f"s{i}"/f"alt_{r['seed']}"/'route.json'
                if not f.exists():break
                z=read(f);assert z['code']==sha(HERE/'c2_alt.py')
            if not z['accepted']:continue
            assert z['index']==index and z['goal']==goal and all(z[k]==r[k] for k in ['uid','build','i','seed','q0'])
            assert sha(Path(z['path']))==z['sha'] and z['q0'] not in used
            assert max(z['raw'],z['off'],z['end_error'])<.0005
            o=z['official']
            assert o['pb'] and o['plif']==1 and not o['fail'] and o['rmsd']<2 and o['ca']==o['pp']==0
            assert sha(f.parent/'candidate.pt')==o['sha']
            dense=read(f.parent/f"dense{len(z['trials'])-1}.json")
            assert all(not dense[str(n)]['fail'] for n in (16,32))
            used.add(z['q0'])
            extra[i].append(dict(i=i,uid=z['uid'],build=z['build'],seed=z['seed'],q0=z['q0'],
                    goal=goal,base=j,record=z,digest=z['sha'],audit=sha(f)))
            if len(extra[i])==3:break
    return out,extra

def seal():
    prior,new=select()
    print('accepted', {i:len(q) for i,q in new.items()})
    n=min(map(len,new.values()))
    require(n>=2,'not enough qualified starts, do not train')
    paths=prior+sum([new[i][:n] for i in CASES],[])
    ids={x['q0'] for x in read(DEST/'k10.json')}
    assert len(ids)==60 and not ids.intersection(x['q0'] for x in paths)
    batch=schedule(len(paths))
    manifest=dict(sources=paths,prior=L.PLAN,inputs=sha(L.D/'inputs.json'),evaluation=sha(DEST/'k10.json'),
      origin=sha(DEST/'starts.json'),parent=db.CKHASH,epochs=50,batches=batch,coef=COEFF,
      signature={k:sha(HERE/k) for k in ['c2_common.py','c2_training.py','c2_freeze.py','c2_paths.py','c2_alt.py','c2_starts.py']},
      lr=.00001,decoder=db.DEC,step0=385675,architecture='A',kind='complete_paths_only')
    print('checking exact endpoints')
    cache={};goals={}
    for p,row in enumerate(paths):
        c=load(manifest,p,'cpu',cache)
        assert k20.state_hash(c.nodes[0],torch)==row['q0']
        f=c.nodes[-1];target=goals.setdefault(c.i,f)
        assert max(float((getattr(f,k)-getattr(target,k)).norm(dim=-1).max()) for k in ['prot_atom_pos','lig_atom_pos'])<.0005
    frozen(DEST/'full50.json',manifest)
    summary=dict(samples=len(paths),counts=dict(Counter(CASES[u['i']] for u in paths)),updates=len(batch),states=6*len(batch),
        initial=sum(u['k']==0 for b in batch for u in b),end=sum(u['k']==19 for b in batch for u in b),
        parent=db.CKHASH,sha=sha(DEST/'full50.json'),evaluation=manifest['evaluation'],
        start_orders={CASES[i]:[x['seed'] for x in paths if x['i']==i] for i in CASES})
    frozen(OUT/'sealed50.json',summary)
    print(summary)

@lru_cache(None)
def contract():
    record=read(OUT/'sealed50.json');assert sha(DEST/'full50.json')==record['sha']
    a=read(DEST/'full50.json')
    assert a['coef']==COEFF and a['prior']==L.PLAN and a['parent']==db.CKHASH and a['decoder']==db.DEC
    assert a['batches']==schedule(len(a['sources'])) and a['epochs']==50
    assert a['inputs']==sha(L.D/'inputs.json') and a['evaluation']==sha(DEST/'k10.json')
    assert all(sha(HERE/k)==h for k,h in a['signature'].items())
    return a

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['eval']:freeze_evaluation()
    elif sys.argv[1:]==['seal']:seal()
    else:raise SystemExit('eval | seal')
