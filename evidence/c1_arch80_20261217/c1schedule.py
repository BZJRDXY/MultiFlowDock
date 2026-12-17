"""Fixed 100-pass, six-state batches; never split a T between ranks."""
from collections import Counter
import random


def schedule():
    rng=random.Random(2026121701)
    groups=[]
    for epoch in range(100):
        c,e=divmod(epoch,50);b,r=divmod(e,5)
        t,s,pairs=[],[],[]
        for p in range(18):
            def item(kind,m,offset,frac):
                k=(11*p+9*c+7*(2*b+m)+offset)%20
                return dict(p=p,k=k,c=c,kind=kind,f=(.5 if k==0 else 0.) if kind=='T' else
                            (0. if kind=='S' and c==k==0 else frac),rng=rng.getrandbits(31))
            if r==4:pairs.append([item('P',m,9,(3+4*c)/8) for m in [0,1]])
            elif (p+b+c+r)%2==0:t.append([item('T',r//2,0,None)])
            else:s.append(item('S',r//2,3,(1+4*c)/8))
        for a in [t,s,pairs]:rng.shuffle(a)
        if r==4:
            batches=[]
            for j in range(6):
                bag=pairs[3*j:3*j+3]
                for n,pair in enumerate(bag):
                    if (n+j+b+c)%2:pair.reverse()
                batches.append([list(x) for x in zip(*bag)])
        else:
            batches=[[t[2*j],t[2*j+1]] for j in range(3)]
            for j in range(3):
                ab=[t[6+j],s[3*j:3*j+3]]
                if (j+b+c+r)%2:ab.reverse()
                batches.append(ab)
        assert len(batches)==6
        assert all(sum(3 if u['kind']=='T' else 1 for u in a)==3 for batch in batches for a in batch)
        assert set(u['p'] for batch in batches for a in batch for u in a)==set(range(18))
        groups.extend(batches)
    slots=[u for batch in groups for a in batch for u in a]
    assert Counter((u['p'],u['c'],u['k'],u['kind']) for u in slots)==Counter(
        (p,c,k,kind) for p in range(18) for c in (0,1) for k in range(20) for kind in 'TSP')
    assert sum(u['k']==0 and u['f']==0 for u in slots)==18
    assert sum(any(u['kind']=='T' and u['k']==19 for a in batch for u in a) for batch in groups)==36
    return groups


def counts(batch,accepted):
    d=dict(clean=0,common=0,response=0,step=0,end=0)
    for rank in batch:
        for u in rank:
            if u['kind']!='T':d['clean']+=1;continue
            hit=int(f"{u['p']}_{u['c']}_{u['k']}" in accepted)
            d['common']+=hit;d['response']+=hit;d['clean']+=3-2*hit
            d['step']+=hit*int(0<u['k']<19)
            d['end']+=int(u['k']==19)*(1+2*hit)
    assert d['clean']+2*d['response']==6
    return d


def types(p,c):
    seq=['chi']*6+['frame']*5+['torsion']*3+['rigid']*2+['joint']*4
    rng=random.Random(2026121702+2*p+c);rng.shuffle(seq)
    order=Counter();result=[]
    for name in seq:
        h=order[name];order[name]+=1
        result.append((name,(p+h+c)%2,h))
    return result


if __name__=='__main__':
    g=schedule()
    for a in [set(),{f'{p}_{c}_{k}' for p in range(18) for c in [0,1] for k in range(20)}]:
        print(sum((Counter(counts(b,a)) for b in g),Counter()))
