"""Independent dense validation of each selected window vs same perturbed initial state."""
from dsal_bank import *
def second(task):
    i,s,k=task
    c=prep(i,s);path=ROOT/'bank'/db.tag(i,s)
    if (path/f'dense{k}.json').exists():return
    safe=Safety(c.g);early=read(path/'ready.json')
    assert sha(path/'slots.pt')==early['slots']
    q=load(path/'slots.pt')
    chosen=[m for m in early['chosen'] if m['k']==k]
    rows=[]
    if chosen:
        sub=32
        refpath=repeat(c,q['nodes'][k],[db.field(q['v'],k+j) for j in range(4)],sub)
        ref=[guard(c,safe,y) for y in refpath]
        for old in chosen:
            rec,n,v=attempt(c,q,safe,k,old['kind'],old['scale'],old['sign'],ref,sub)
            # Validate that the saved training states are those from the replay, not another path.
            items=[t for t in db.times(i,s) if t.get('window')==k and t['sign']==old['sign']]
            assert len(items)==2
            joined=n[-1]
            for j in range(k+4,20):joined=db.advance(c.x,joined,db.field(q['v'],j),.05,c.idx)
            rec['suffix']=state_error(joined,q['nodes'][-1])
            rec['next_raw']=chart_err(joined,q['nodes'][-1])
            assert max(rec['suffix'],rec['next_raw'])<.0005
            touched=[]
            for t in items:
                key=f"{t['k']}_{t['j']}";w=q['extra'][key]
                assert state_error(w['state'],n[t['offset']])==0 and all(torch.equal(x,y) for x,y in zip(w['velocity'],v[t['offset']]))
                touched.append(key)
            rec['keys']=touched
            rows.append(rec)
    db.write(path/f'dense{k}.json',rows)
    print('DENSE',i,s,k,[r['bad'] for r in rows],flush=True)
def freeze():
    rows={};ids=set();seeds=[];hits=0
    for i,s in db.pairs():
        p=ROOT/'bank'/db.tag(i,s);d=read(p/'ready.json')
        allr=sum([read(p/f'dense{k}.json') for k in db.WINDOWS],[])
        valid=[m for m in allr if not m['bad']]
        box=load(p/'slots.pt')
        assert d['slots']==sha(p/'slots.pt')
        assert sorted(k for m in allr for k in m['keys'])==sorted(box['extra'])
        box['extra']={k:box['extra'][k] for m in valid for k in m['keys']}
        n=len(box['extra'])
        f=p/'validated.pt'
        if not f.exists():torch.save(box,f)
        assert sorted(load(f)['extra'])==sorted(box['extra'])
        rows[db.tag(i,s)]=dict(i=i,s=s,uid=d['uid'],build=d['build'],q0=d['source'],sha=sha(f),n=n,raw=d['moved'],ids=sorted(box['extra']),nprot=d['nprot'],
            windows=valid,counts=Counter(m['kind'] for m in valid))
        hits+=n
        assert d['source'] not in ids
        ids.add(d['source'])
        if s==101:
            c=prep(i,s)
            for b in range(10):
                seed,tape=db.tape(i,b)
                q=dyn.build_inference_state(c.x,c.site,generator=torch.Generator().manual_seed(seed))
                h=k20.state_hash(q,torch)
                assert h not in ids;ids.add(h)
                seeds.append(dict(i=i,number=b,seed=seed,q0=h,tape=tape))
    assert len(ids)==52 and len(set(n for t in seeds for n in t['tape']))==800
    schedule=list(db.schedule());assert len(schedule)==200
    assert sum(1 for e,j,group in schedule for a in group if f"{a['k']}_{a['j']}" in rows[db.tag(a['i'],a['s'])]['ids'])==hits
    active=[r for r in rows.values() if r['n']>0]
    result=dict(total=hits,planned=240,active_paths=len(active),active_systems=len(set(a['i'] for a in active)),rows=rows,
        schedule=schedule,evaluation=seeds,original=db.PACKHASH,decoder=db.DEC,partial=False,updates=0,approved=False,
        preparation={f:sha(HERE/f) for f in ['dsal_bank.py','dsal_base.py','dsal_dense.py','oxygen.py']})
    result['coverage_pass']=hits>=120 and len(active)>=8 and result['active_systems']>=3
    db.write(ROOT/'locked.json',result)
    print('LOCKED',hits,len(active),result['coverage_pass'],flush=True)
if __name__=='__main__':
    tasks=[(i,s,k) for i,s in db.pairs() for k in db.WINDOWS]
    with ProcessPoolExecutor(30) as pool:list(pool.map(second,tasks))
    freeze()
