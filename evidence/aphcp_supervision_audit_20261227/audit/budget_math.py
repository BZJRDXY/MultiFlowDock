import os,sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from qs_base import *
os.environ.update(TMPDIR=str(Q/'scratch'),PYTHONDONTWRITEBYTECODE='1')
assert sys.dont_write_bytecode and not os.environ['CUDA_VISIBLE_DEVICES']
from collections import Counter,defaultdict
from itertools import groupby
import struct,itertools,functools
s1=E/'datasets/APHCP/runs/similarity-stage1-20261223-zapi'
c=db(s1/'identity.sqlite'); d=db(Q/'direct01/scope.db')
d.row_factory=sqlite3.Row;d.execute('pragma query_only=on');c.execute('pragma query_only=on')
ref=read(Q/'direct01/verified.json')
assert ref['rows']==349632 and ref['summary']==sha(Q/'direct01/summary.json')=='46abfc21dbf345d807a0bbe8c8bd07b74716522ac24a8fc68fd7b1526ab62b23'
@functools.lru_cache(maxsize=8192)
def bits(z):
 v=0
 for a, in struct.iter_unpack('<I',z):v|=1<<a
 return v
import numpy as np
p=M/'epoch1/library';s=read(checked(p/'sealed.json',MJ['data']['library']))
k,=[k for k in MJ['files']if k.endswith('/scale_budget.py')]
assert MJ['files'][k]==s['budget_code']
a=stage('weight_math',checked(Path(k),s['budget_code']))
slots=np.load(checked(p/'slots.npy',s['files']['slots.npy']),allow_pickle=False)
y=np.load(checked(p/'weights.npy',s['files']['weights.npy']),allow_pickle=False)
assert np.array_equal(a.weights(slots,a.BUDGET),y)
path=slots[slots['role']!=0]
cohort={int(r['i'])for r in csv.DictReader(gzip.open(Q/'options01/priority_membership.csv.gz','rt'))if r['fm_priority']=='1'}
skip=[r['i'] for r in d.execute("select i from eligibility where schedule is not null and schedule<>'fm'")if r['i']in cohort]
assert len(skip)==786
top=int(max(slots['unit']))+1
def simulate(n):
 temp=np.array([(i+top,0,-1,False,1.)for i in range(n)],dtype=a.FORMAT)
 arr=np.concatenate((path,temp))
 w=a.weights(arr,a.BUDGET)
 ids=arr['role']
 _,ne=np.unique(arr['event'][np.isin(ids,[2,3,4])],return_counts=True)
 caps=[n*3,int((ids==1).sum()*3),int(np.minimum(5,ne*3).sum()),int((ids==5).sum()*3)]
 metrics=[]
 for j,b in enumerate([ids==0,ids==1,np.isin(ids,[2,3,4]),ids==5]):
  metrics.append([int(b.sum()),caps[j],float(w[b].sum()),float(w[b].sum()/w.sum())])
 return dict(n=len(arr),mass=float(w.sum()),roles=metrics)
print(json.dumps(dict(at=now(),actual_equal=True,source=s['budget_code'],slots=s['files']['slots.npy'],weights=s['files']['weights.npy'],unit_cap=a.MAX_ROW,event_cap=a.MAX_EVENT,ordinary_also_on_path=len(skip),roles=['ordinary','main','repair','protect'],fields=['slots','capacity','nominal_weight','share'],prior=simulate(37761),all_distinct_slots=simulate(335365),prefer_path_overlap=simulate(335365-len(skip)),training=False),separators=(',',':')))
