"""Bind the final G/D samples without mutating the original dense trial records."""
from dsal_bank import *
def make():
    contacts=db.read(ROOT/'contacts.json')
    plan=db.read(ROOT/'locked.json')
    assert contacts['plan']==db.digest(ROOT/'locked.json') and len(contacts['rows'])*2==plan['total']
    n=0;active=Counter();changes=[];reports=[]
    for i,s in db.pairs():
        d=ROOT/'bank'/db.tag(i,s);row=plan['rows'][db.tag(i,s)]
        assert row['sha']==sha(d/'validated.pt')
        q=load(d/'validated.pt')
        cts=sum((read(d/f'contact{w}.json') for w in db.WINDOWS),[])
        assert sorted(k for t in cts for k in t['keys'])==sorted(q['extra'])
        bad=[t for t in cts if t['alert']]
        for t in bad:
            for k in t['keys']:q['extra'].pop(k)
            changes.append(dict(i=i,s=s,**t))
        for t in cts:reports.append(dict(i=i,s=s,**t))
        keep=[m for m in row['windows'] if all(a in q['extra'] for a in m['keys'])]
        assert len(keep)*2==len(q['extra'])
        f=d/'screened.pt'
        if not f.exists():torch.save(q,f)
        assert sorted(load(f)['extra'])==sorted(q['extra'])
        row.update(ids=sorted(q['extra']),n=len(q['extra']),windows=keep,counts=Counter(t['kind'] for t in keep),sha=sha(f))
        n+=row['n']
        if row['n']:active[i]+=1
    plan.update(total=n,coverage_pass=n>=120 and sum(active.values())>=8 and len(active)>=3,active_paths=sum(active.values()),active_systems=len(active),
        contact_reject=changes,proposals=reports)
    assert len(changes)==contacts['alerts']
    assert n==sum(f"{slot['k']}_{slot['j']}" in plan['rows'][db.tag(slot['i'],slot['s'])]['ids'] for e,j,b in plan['schedule'] for slot in b)
    db.write(ROOT/'screened.json',plan)
    print('FINAL',n,active,len(changes),sha(ROOT/'screened.json'))
if __name__=='__main__':make()
