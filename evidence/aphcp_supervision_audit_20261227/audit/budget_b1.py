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
# Read-only capacity comparison, no epoch, sampler, split, or optimizer created.
def role(r):
 return np.array([0,1,2,2,2,3])[r]
def stats(r,w):
 out=[]
 for i in range(4):
  select=role(r['role'])==i
  b=r[select]; z=w[select]
  _,idx=np.unique(b['unit'],return_inverse=True)
  unit=np.bincount(idx,weights=z)
  row=dict(rows=len(z),unique_units=len(unit),mass=z.sum().item(),share=float(z.sum()/w.sum()),
           max_row=z.max().item(),capped_rows=int((z>=a.MAX_ROW-1e-10).sum()),max_unit=unit.max().item())
  if i==2:
   _,e=np.unique(b['event'],return_inverse=True)
   em=np.bincount(e,weights=z)
   row.update(events=len(em),capped_events=int((em>=a.MAX_EVENT-1e-10).sum()),max_event=em.max().item())
  out.append(row)
 return out
cohort_n=len(cohort);assert cohort_n==335365
# Artificial IDs only for counting FM rows. New joint sampler still required.
more=np.array([(i+top,0,-1,False,1.) for i in range(cohort_n)],dtype=a.FORMAT)
both=np.concatenate((path,more)); n=len(both)
assert n==383563
prev=stats(slots,y)
orig_mass=[p['mass']for p in prev]
raw=a.weights(both,a.BUDGET)
targets=np.array([n-sum(orig_mass[1:])]+orig_mass[1:])
budget=dict(zip(['fm','main','repair','protect'],(targets/n).tolist()))
w=a.weights(both,budget)
post=stats(both,w)
assert np.allclose(targets,[s['mass'] for s in post],atol=1e-7,rtol=0)
delta=abs(w[:len(path)]-y[slots['role']!=0])
delta2=abs(raw[:len(path)]-y[slots['role']!=0])
assert delta.max()<1e-9
checked(p/'index.db',s['files']['index.db'])
idx=sqlite3.connect('file:'+str(p/'index.db')+'?mode=ro&immutable=1',uri=True)
idx.execute('pragma query_only=on')
rmap={r['UID']:r for r in d.execute("select UID,i,build_uid,sample_manifest_sha256,root,input_index,fm_state,fm_rep,fm_reason,tr_state,outside from eligibility where schedule in ('20261223-k10','extend01')")}
assert len(rmap)==807
rows=defaultdict(list)
for u,v in zip(path['unit'],path['role']):rows[int(u)].append(int(v))
detail=[];by=Counter();by_main=Counter();other=Counter();seen=set()
for unit,uid,meta in idx.execute('select unit,uid,meta from units order by unit'):
 if unit not in rows:continue
 x=rmap[uid];r=json.loads(meta)['row']
 assert r['UID']==uid and all(r[f]==x[f]for f in ['build_uid','sample_manifest_sha256','root','input_index'])
 assert uid not in seen
 seen.add(uid);has_main=1 in rows[unit];on=x['i'] in cohort
 by[str(on)+':'+x['fm_state']]+=1
 by_main[('with_main' if has_main else 'no_main')+('_priority'if on else '_other')]+=1
 other['outside']+=bool(x['outside']);other['trunk_alternate']+=x['tr_state']=='needs_adapter'
 if not on:detail.append(dict(i=x['i'],fm_state=x['fm_state'],fm_reason=x['fm_reason'],rep=x['fm_rep'],rep_priority=x['fm_rep'] in cohort,main=has_main,slots=len(rows[unit])))
assert len(seen)==807 and len(detail)==21
print(json.dumps(dict(index_sha=s['files']['index.db'],path_overlap=dict(state=by,by_main=by_main,other=other,nonpriority=detail),at=now(),source=s['budget_code'],slots=s['files']['slots.npy'],weights=s['files']['weights.npy'],old_weight_array_reproduced=True,old_n=len(slots),n=n,ordinary_uid_also_path=len(skip),role_order=list(budget),prior=prev,uncorrected=stats(both,raw),frozen_path_budget=post,unchanged_path_max_abs_error=delta.max().item(),unadjusted_changed_path_weights=int((delta2>1e-9).sum()),unadjusted_max_abs_error=delta2.max().item(),scale=n/len(slots),max_n_if_main25=int((len(path[path['role']==1])*a.MAX_ROW)/0.25),new_fm_ids='synthetic; cardinality only',per_role_nominal_only=True,batch_simulated=False,training=False),separators=(',',':')))
