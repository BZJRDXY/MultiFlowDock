"""Architecture-preserving teacher loader and deterministic trial schedules."""
from pathlib import Path
import os,sys,time,hashlib,random,json,math,tarfile,io,dataclasses
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
ROOT=Path('/data/exp/users/wuzheyu/outputs/evaluations')/HERE.name
ORIG=ROOT.parent/'endpoint_teacher100_20261216'
OLD=ROOT.parent/'endpoint_joint4_20261216'
PRIOR=HERE.parent/OLD.name
CKPT=ROOT.parents[1]/'ckpt/denoiser/a100_release302020_20261215/training_state_step000302020.pt'
CKHASH='dad33cdb4de5ce4faf2a2dd718448604a1517678ab8cb896ec95773a515cac3f'
DEC='99e783ad30f298ec59d6291825b2fb33518de20be7cbeb9c5c8681f9021cf3f8'
SOURCE='871fa7423622ec1e9c77840ab458151cbd85f26d3db8c98cb1d91cee71046eb3'
PACKHASH='d9d4cc479f83bc457b4f96ae8f7e422b8f308e3c8feea92f032bcc4634c9f2af'
PANEL=(1003,1087,1054,1015)
SEEDS=(101,102,103)
WINDOWS=(2,5,8,11,15)
TERMS=('lig_translation','lig_rotation','lig_torsion','prot_frame_translation','prot_frame_rotation','prot_chi')
def require(ok,reason):
    if not ok:raise ValueError(reason)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def write(path,x):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:json.dump(x,f,indent=1,allow_nan=False)
def tag(i,s):return f'{i}_{s}'
def pairs():return [(i,s) for i in PANEL for s in SEEDS]
def times(i,s):
    rnd=random.Random(i*302020+s)
    schedule=[dict(k=k,j=j,t=(k+((j-1+.06+.88*rnd.random())/4 if j else 0))/20) for k in range(20) for j in range(5)]
    # Each segment contains one exact knot and four different fractional times.
    slots=set()
    for n,k in enumerate(WINDOWS):
        for offset in range(4):
            # Adjacent windows overlap one segment. Choose different positions in it.
            j=1+(offset+2*n)%4
            a=schedule[(k+offset)*5+j]
            require('window' not in a,'overlap')
            a.update(window=k,offset=offset,sign=1 if offset in (0,3) else -1)
            slots.add((k+offset,j))
    require(len(slots)==20,'invalid window budget')
    order=[]
    for block in range(5):
        # one visit per interval in each block of ten epochs
        row=[schedule[k*5+(block+k+s)%5] for k in range(20)]
        rnd.shuffle(row);order+=row
    return order
def schedule():
    queue={pair:times(*pair) for pair in pairs()}
    for e in range(50):
        rnd=random.Random(20260912+e)
        group=pairs();rnd.shuffle(group)
        for b in range(4):
            batch=[]
            for i,s in group[3*b:3*b+3]:
                for j in range(2):
                    batch.append(dict(i=i,s=s,**queue[i,s][2*e+j],rng=rnd.getrandbits(31)))
            yield e+1,b,batch
def tape(i,index,train=False):
    require(i in PANEL,'panel')
    if train:require(index in SEEDS,'source seed')
    else:require(0<=index<10,'K10')
    seed=index if train else 1976000+100*i+index
    rand=random.Random(39010777+seed*101+i)
    return seed,[rand.getrandbits(31) for _ in range(20)]
def bindings():
    require(digest(HERE/'oxygen.py')==DEC,'wrong decoder')
    require(digest(PRIOR/'paths_final.tar.gz')==PACKHASH,'disturbed source')
    with tarfile.open(PRIOR/'paths_final.tar.gz') as a:rows=json.load(a.extractfile('final_selection.json'))
    require([(r['i'],r['seed']) for r in rows]==pairs(),'population order mismatch')
    return {(r['i'],r['seed']):r for r in rows}
def map_state(q,device):
    return dataclasses.replace(q,**{f.name:getattr(q,f.name).to(device) for f in dataclasses.fields(q) if hasattr(getattr(q,f.name),'to')})
def phys(x,q,idx):
    from oxygen import oxygen_select
    return dataclasses.replace(q,prot_atom_pos=oxygen_select(q.prot_atom_pos,x['prot_atom_pos_apo'],idx,q.t))
def field(v,k):return tuple(x[k] for x in v)
def elt(e):return tuple(getattr(e,k+'_velocity') for k in TERMS)
def advance(x,q,v,h,idx,decoder=True):
    from multiflowdock.dynamic_v2.contracts import DynamicV2Output
    from multiflowdock.dynamic_v2.state import integrate_state
    if h==0:return q
    z=integrate_state(x,q,DynamicV2Output(*v),h)
    return phys(x,z,idx) if decoder else z
def row_at(bank,slot,arm):
    require(arm in ('G','D'),'arm')
    k,j=slot['k'],slot['j']
    key=f'{k}_{j}'
    replacement=bank['extra'].get(key) if arm=='D' else None
    if replacement is None:return bank['nodes'][k],field(bank['v'],k),False
    return replacement['state'],replacement['velocity'],True
def sample(x,b,slot,arm):
    from multiflowdock.dynamic_v2.contracts import DynamicV2Targets
    q,v,active=row_at(b,slot,arm)
    dt=slot['t']-slot['k']/20
    require(0<=dt<.05 and abs(float(q.t)-slot['k']/20)<1.e-6,'time mismatch')
    q=advance(x,q,v,dt,b['idx'])
    m=b['masks'];end=b['nodes'][-1]
    target=DynamicV2Targets(*v,m['tor'],m['rot'],m['frame'],m['chi'],end.lig_atom_pos,end.prot_atom_pos)
    return q,target,active
def versions():
    return {p.name:digest(p) for p in HERE.glob('*.py') if p.name.startswith('dsal_') or p.name=='oxygen.py'}
