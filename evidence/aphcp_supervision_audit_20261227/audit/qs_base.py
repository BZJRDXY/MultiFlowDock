from pathlib import Path
import os,sys,hashlib,time,json,sqlite3,shutil,collections,subprocess
os.environ.update(TZ='Asia/Shanghai',CUDA_VISIBLE_DEVICES='',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');time.tzset()
E = Path(os.environ['MFD_AUDIT_EXP_ROOT']).resolve(strict=True)
F = Path(os.environ['MFD_AUDIT_FAST_ROOT']).resolve(strict=True)
D=E/'datasets/cache';K=F/'datasets/cache'
H=D/'aphcp_pt_review_20261226_01'; U=K/H.name
A=D/'aphcp_pt_quality_similarity_20261227_01';Q=D/'aphcp_pt_training_eligibility_20261227_01';B=F/'projects'/Q.name
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def db(p):
 c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
 c.execute('pragma temp_store=MEMORY');return c
V=D/'aphcp_vs_pretrain38598_20261224_v1';O=D/'pretrain_38598_pending_v1';M=K/'fm_fullmix5655_015_20261227'


import fcntl,gzip,csv,importlib.util,math
from contextlib import contextmanager
def checked(p,pin):
 assert sha(p)==pin,p
 return p
def put(p,b):
 if type(b) is not bytes:b=(json.dumps(b,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
 if not p.exists():
  t=Q/'scratch'/(p.name+'.'+str(time.time_ns()))
  with t.open('xb') as out:
   out.write(b);out.flush();os.fsync(out.fileno())
  os.link(t,p);t.unlink()
 assert p.read_bytes()==b,p
def now():return time.strftime('%FT%T%z')
def log(*a):print(now(),*a,flush=True)
def guard():
 assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert Q.resolve()==Q and B.resolve()==B and Q.stat().st_dev==E.stat().st_dev
 if (Q/'STOP').exists():raise InterruptedError('STOP')
 assert shutil.disk_usage(Q).free>300*2**30,'exp storage'
 assert int(Path('/proc/meminfo').read_text().splitlines()[2].split()[1])>132*1024**2,'memory'
@contextmanager
def lock(tag):
 guard()
 with (Q/(tag+'.lock')).open('a')as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  yield
def stage(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 return mod
def init():
 os.environ['TMPDIR']=str(Q/'scratch')
 os.nice(10)
 guard()
def pins():
 return {p.name:sha(p)for p in (Path(__file__),Path(sys.argv[0]))}
T='trunk_joint_fullpt38598_gpu057_extend170_20261224'
TC=E/'outputs'/T/'contract.json'
J=read(TC)
TS=Path(next(k for k in J['engine_sha256'] if k.endswith('train/static_retained_instance.py'))).parents[2]
FS=F/'projects'/M.name
FC=M/'run/contract.json'
MJ=read(FC)
def contracts():
 checked(TC,'bd0b4f96f41ad6a2c3f8c36560affb7a5fe8d39d875d57758a9ddd0a78de24fc')
 checked(FC,'00afe8ae80c11eb44de5f052255b106563d8023232673e37858b12815527921f')
 for k,v in J['engine_sha256'].items():checked(Path(k),v)
 for k in ['data_v2/collate.py','data_v2/loader.py','data_v2/contracts.py','dynamic_v2/state.py','dynamic_v2/loss.py','dynamic_v2/model.py','dynamic_v2/contracts.py']:
  goal,=[v for p,v in MJ['files'].items() if p.endswith('/multiflowdock/'+k)]
  checked(TS/'multiflowdock'/k,goal)
 checked(Path(J['recipe']['parent']),'c4a12725c062349c13b70c5aebaf00c3e0165b56a2d51341a157d9ffee871daf')
def engine():
 sys.path[:0]=[str(TS),str(TS/'scripts'),str(TS/'tools')]
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
 from static_trunk_v5_audit_utils import checkpoint_static_state
 parent,sd=checkpoint_static_state(Path(J['recipe']['parent']))
 return checkpoint_cfg_ns(parent)
def reader():
 c=db(Q/'catalog.db');c.row_factory=sqlite3.Row;c.execute("pragma query_only=on")
 return c
