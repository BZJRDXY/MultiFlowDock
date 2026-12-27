import os,sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from qs_base import *
os.environ.update(TMPDIR=str(D/'aphcp_pt_evidence_b1_20261227_01'/'scratch'),PYTHONDONTWRITEBYTECODE='1')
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

os.umask(0o077)
V=D/'aphcp_pt_evidence_b1_20261227_01';C=Path(__file__).resolve().parent
assert V.resolve()==V and C.resolve()==C and Path(__file__).resolve().parent==C and V.stat().st_dev==E.stat().st_dev
# This edition takes the host roots from environment variables.
assert sha(Q/'direct01/verified.json')=='9858a433f1e2c1da041a79ac5fd9c9aaa7bdfc4b0666fc82c6d9d1bae025d86c'
def safe():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (Q/'STOP').exists() and not (V/'STOP').exists()
 assert shutil.disk_usage(V).free>220*2**30
 assert int(Path('/proc/meminfo').read_text().splitlines()[2].split()[1])>140*1024**2
safe()
def emit(name,obj):
 p=V/name
 assert p.resolve()==p and p.is_relative_to(V)
 with p.open('x')as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def sign():
 return dict(base=sha(C/'basis.py'),script=sha(Path(sys.argv[0])),qualification=ref['summary'],when=now(),updates=0,training=False,split=None)
def encode(obj):
 return json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def pack(name,rows):
 p=V/name
 with gzip.open(p,'xt',encoding='utf8',compresslevel=3)as out:
  for r in rows:out.write(encode(r)+'\n')
 n=sum(1 for _ in stream(name))
 assert n==len(rows)
 return dict(n=n,sha=sha(p),file=name)
def stream(name):
 with gzip.open(V/name,'rt',encoding='utf8')as f:
  yield from map(json.loads,f)
def priority():
 v=read(V/'input.json')if(V/'input.json').is_file()else read(Q/'options01/priority.json')
 assert v['source']==ref['summary']
 with gzip.open(checked(Q/'options01/priority_membership.csv.gz',v['sha']),'rt')as f:
  return {int(z['i']):(int(z['trunk_priority']),int(z['fm_priority']))for z in csv.DictReader(f)}
