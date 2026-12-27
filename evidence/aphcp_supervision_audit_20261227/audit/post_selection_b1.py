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
# Read the frozen membership, not the run cursor or predictions.
vpath=M/'post/selection.json'
v=read(checked(vpath,'c0f7e520ad0b0860a63843ac0072c5790380a2ecb628a4ec9a914018c7558b3e'))
sel=read(checked(O/'research/fm302020_k10_stream_20261222/order.json',v['prior']))['rows']
assert v['training_only'] and len(set(v['chosen']))==len(v['ids'])==1024 and v['target']==1000
a=D/'aphcp_pt_evidence_b1_20261227_01'
b1=read(checked(a/'release/b1.json','05aa74caf49e88858c61760696ef64d5239a0d27d07a7068a4c8ddc1e01ff985'))
checked(a/'contacts02.jsonl.gz',read(checked(a/'contacts02.json',b1['source_inputs']['contacts02.json']))['table']['sha'])
contacts={r['i']:r for r in map(json.loads,gzip.open(a/'contacts02.jsonl.gz','rt'))}
old={x['UID']:x for x in d.execute("select i,UID,id,build_uid,sample_manifest_sha256,root,input_index,schedule,fm_rep,inp,payload,site,missing,outside,tr_state,fm_state,fm_reason,warningS from eligibility where corpus='old'")}
def matches(k):
  return {r[k] for r in old.values()if r['schedule'] in ('20261223-k10','extend01')}
pk=matches('payload');st=matches('inp');ctx={(r['payload'],r['site'])for r in old.values()if r['schedule'] in ('20261223-k10','extend01')}
assert len(contacts)==4055
counts=defaultdict(Counter);flags=[];posmap={}; members=defaultdict(list)
path_rep={r['fm_rep'] for r in old.values() if r['schedule'] in ('20261223-k10','extend01') and r['fm_rep'] is not None}
for pos,(j,raw)in enumerate(zip(v['chosen'],v['ids'],strict=True)):
 r=sel[j];x=old[r['UID']]
 assert all(r[f]==x[f]for f in ['UID','id','build_uid','sample_manifest_sha256','root','input_index'])and r['id']==raw and x['schedule']=='fm'
 case='planned'if pos<1000 else 'spare'
 z=counts[case];z['rows']+=1
 z['mapped_missing_atoms']+=bool(x['missing']);z['outside']+=bool(x['outside'])
 z['same_static_as_path']+=x['inp'] in st;z['same_payload_as_path']+=x['payload'] in pk
 z['same_payload_and_mask_as_path']+=(x['payload'],x['site']) in ctx
 z['trunk_alternate']+=x['tr_state']=='needs_adapter'
 z['ordinary_review']+=x['fm_state']=='review'
 z['ordinary_duplicate']+=x['fm_state']=='equivalent'
 z['ordinary_projection_failure']+=x['fm_state']=='entry_error'
 assert x['i'] not in posmap
 posmap[x['i']]=pos
 assert x['fm_rep'] is not None and x['fm_state'] in ('direct','equivalent')
 z['rep_in_path']+=x['fm_rep'] in path_rep
 tags=[k for k,ok in [('outside',bool(x['outside'])),('trunk_alternate',x['tr_state']=='needs_adapter'),('ordinary_duplicate',x['fm_state']=='equivalent')]if ok]
 members[case].append((pos,j,x['i'],x['fm_rep'],tags))
 if x['i']in contacts:
  s=contacts[x['i']]['slots']
  short=min(r['dist']for r in s)
  z['contact_rows']+=1;z['inner_5A']+=short<=5;z['core_missing']+='FM_8A_CONTEXT_MISSING'in x['fm_reason'];z['edge']+='8A_EDGE_REVIEW'in x['fm_reason']
  flags.append(dict(selection=case,position0=pos,j=j,i=x['i'],id=raw,reason=x['fm_reason'],N=len(s),min_A=short,source=[r['disposition']for r in s]))
current={x['i'] for x in old.values() if x['schedule']in ('20261223-k10','extend01')}
assert len(current)==807
details=[];rep_groups=defaultdict(list)
for case,rr in members.items():
 z=counts[case]
 cc=Counter(r[3] for r in rr)
 z['unique_representatives']=len(cc)
 z['within_extra']=len(rr)-len(cc)
 z['rows_with_any_flag']=sum(bool(r[-1])for r in rr)
 for pos,j,i,rep,tags in rr:
  rep_groups[rep].append(i)
  if tags:
   details.append(dict(selection=case,position0=pos,j=j,i=i,rep=rep,rep_position0=posmap.get(rep),flags=tags))
  if 'ordinary_duplicate' in tags:
   typ='outside_selection' if rep not in posmap else ('in_planned'if posmap[rep]<1000 else 'in_spare')
   z['representative_'+typ]+=1
result=dict(details=details,within_groups={k:v for k,v in rep_groups.items()if len(v)>1},when=now(),selection=sha(vpath),prior=v['prior'],b1=sha(a/'release/b1.json'),audit=ref['summary'],counts=counts,source_flags=flags,training_only=True,observed_results=False,changes=0)
print(json.dumps(result,separators=(',',':')))
