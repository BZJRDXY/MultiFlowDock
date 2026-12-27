"""Single pass over a frozen mixed library. All indices are relative to this version."""
from __future__ import annotations
import hashlib, math
from collections import Counter
import numpy as np

ROLES=('fm','main','local','receptor','rescue','protect')
BUDGET={'fm':.40,'main':.25,'repair':.25,'protect':.10}
# One example cannot acquire arbitrary weight when its role becomes rare.
MAX_ROW=3.
MAX_EVENT=5.
# One compact record per training slot, no graph, path or model on this heap.
FORMAT=np.dtype([('unit','i8'),('role','i1'),('event','i8'),('first','?'),('mass','f8')])

def require(b,reason):
    if not b: raise ValueError(reason)

def seed(*key):
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8],'big')

def allocate(raw,capacity,total):
    """Proportional allocation with saturation; never inflate an untrusted singleton."""
    raw=np.asarray(raw,dtype=float)
    cap=np.asarray(capacity,dtype=float)
    require(len(raw)>0 and np.all(np.isfinite(raw)) and np.all(raw>0) and
            cap.shape==raw.shape and np.all(np.isfinite(cap)) and np.all(cap>0) and
            0<total<=cap.sum()+1e-7,'invalid budget')
    out=np.zeros_like(raw)
    free=np.arange(len(raw))
    while len(free):
        x=raw[free]
        proposal=x*(total/x.sum())
        clips=proposal>cap[free]
        if not clips.any():
            out[free]=proposal
            break
        ix=free[clips]
        out[ix]=cap[ix]
        total-=float(out[ix].sum())
        free=free[~clips]
    return out

def weights(a,budget=None):
    """Normalize over the frozen population, independent of minibatch and world size.

    Each distinct repair event is a unit of evidence. Its propensity is only a
    within-event tie breaker with a 50% uniform floor, never an absolute confidence.
    """
    budget=dict(BUDGET if budget is None else budget)
    require(set(budget)==set(BUDGET) and all(math.isfinite(x) and x>0 for x in budget.values()),
            'expected four positive role budgets')
    n=len(a)
    require(n and np.all((a['role']>=0)&(a['role']<len(ROLES))) and np.all(np.isfinite(a['mass'])) and
            np.all((a['mass']>0)&(a['mass']<=1)),'invalid role or search mass')
    strata=np.array([0,1,2,2,2,3])[a['role']]
    parts={i:np.flatnonzero(strata==i) for i in range(4)}
    parts={i:p for i,p in parts.items() if len(p)}
    caps={i:MAX_ROW*len(p) for i,p in parts.items()}
    if 2 in parts:
        b=a[parts[2]]
        _,event,n_evt=np.unique(b['event'],return_inverse=True,return_counts=True)
        require(np.min(b['event'])>=0,'missing event')
        ecap=np.minimum(MAX_EVENT,MAX_ROW*n_evt)
        caps[2]=float(ecap.sum())
    # An extremely redundant, one-event population may have less than n units
    # of safe supervision. Keep the cap even when no other role can absorb it.
    targets=allocate([list(budget[k] for k in BUDGET)[i] for i in parts],
                     list(caps.values()),min(float(n),sum(caps.values())))
    out=np.zeros(n)
    for (i,p),goal in zip(parts.items(),targets,strict=True):
        b=a[p]
        if i!=2:
            _,which,count=np.unique(b['unit'],return_inverse=True,return_counts=True)
            # Equal-weight FM when one observation per system; soften long-path dominance.
            out[p]=allocate(1/np.sqrt(count[which]),np.full(len(b),MAX_ROW),goal)
            continue
        reps=np.unique(event,return_index=True)[1]
        unit=b['unit'][reps]
        require(np.all(unit[event]==b['unit']),'event spans systems')
        _,which,count=np.unique(unit,return_inverse=True,return_counts=True)
        quality=np.array([0.,0.,1.,2.,3.,0.])[b['role']]
        importance=np.zeros_like(ecap)
        np.maximum.at(importance,event,quality)
        pool=allocate(importance/np.sqrt(count[which]),ecap,goal)
        # First unedited left gets twice the prior; changed continuations remain usable.
        prop=b['mass']/np.bincount(event,weights=b['mass'])[event]
        raw=(.5/n_evt[event]+.5*prop)*np.where(b['first'],2.,1.)*quality
        leaf=raw/np.bincount(event,weights=raw)[event]*pool[event]
        if np.any(leaf>MAX_ROW):
            order=np.argsort(event,kind='stable')
            boundaries=np.r_[0,np.cumsum(n_evt)]
            for j in np.unique(event[leaf>MAX_ROW]):
                ix=order[boundaries[j]:boundaries[j+1]]
                leaf[ix]=allocate(raw[ix],np.full(len(ix),MAX_ROW),pool[j])
        require(np.bincount(event,weights=leaf).max()<=MAX_EVENT+1e-7,'event overflow')
        out[p]=leaf
    require(np.isfinite(out).all() and np.all(out>0) and out.max()<MAX_ROW+1e-7 and
            abs(out.sum()-targets.sum())<1e-6*max(1,n),'weight balance')
    return out

def batches(a,version,epoch,batch_size,world=1):
    """Deterministically mix every role once. Never pad a tail or repeat an ID.

    Sort roles by randomized fractional progress; handle same-system collisions
    by postponing rows until the next distinct system. A rare single-system tail
    runs as a smaller effective batch. Cursor is the committed batch number.
    """
    require(batch_size>=1 and world>=1 and epoch>=0 and len(a)>0,'batch config')
    rng=np.random.default_rng(seed(version,epoch))
    priority=np.empty(len(a))
    for k in range(len(ROLES)):
        ids=np.flatnonzero(a['role']==k)
        if len(ids):
            rng.shuffle(ids)
            priority[ids]=(np.arange(len(ids))+rng.random(len(ids)))/len(ids)
    # Compact first ordering, then one live head per UID (avoids quadratic rescans).
    import heapq
    unit=a['unit']
    order=np.lexsort((priority,unit))
    starts=np.r_[0,np.flatnonzero(np.diff(unit[order]))+1]
    ends=np.r_[starts[1:],len(order)]
    heap=[(priority[order[i]],i,end) for i,end in zip(starts,ends)]
    heapq.heapify(heap)
    step=0
    while heap:
        indices=[];pending=[]
        while heap and len(indices)<batch_size:
            _,j,until=heapq.heappop(heap)
            indices.append(int(order[j]))
            if j+1<until:pending.append((priority[order[j+1]],j+1,until))
        for x in pending:heapq.heappush(heap,x)
        yield [(i,(step+lane)%world) for lane,i in enumerate(indices)]
        step+=1

def summary(a,w):
    result={}
    for i,role in enumerate(ROLES):
        b=a['role']==i
        result[role]=dict(rows=int(b.sum()),systems=len(np.unique(a['unit'][b])),
            current_left=int(a['first'][b].sum()),search_sum=float(a['mass'][b].sum()),
            effective=float(w[b].sum()),share=float(w[b].sum()/w.sum()),
            max=float(w[b].max(initial=0)))
    return result
