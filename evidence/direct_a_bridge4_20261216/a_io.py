"""Isolated, write-once receipts and hash checks for the approved two-arm experiment."""
import os, json, time, hashlib
from pathlib import Path
import dsal_base as db
def publish(path, obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(f'.{p.name}.{os.getpid()}.{time.time_ns()}.tmp')
    with tmp.open('x') as h:
        json.dump(obj,h,indent=1,allow_nan=False)
        h.flush()
    os.link(tmp,p)
    tmp.unlink()
def patch():
    db.write=publish
    db.versions=versions
def versions():
    return {p.name:db.digest(p) for p in db.HERE.glob('*.py') if p.name.startswith(('dsal_','a_')) or p.name=='oxygen.py'}
def hashfile(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as fp:
        for a in iter(lambda:fp.read(4194304),b''):h.update(a)
    return h.hexdigest()
PARENT_MODEL='484e564657262d7e9f6b50fe7a19f252cfe5f0954f99cba3ef684a7071233fe0'
ADAM='fb3afd3bfb29ba5aac14272f116d805efee1ae2038a15b77351935c9ece9d722'
PARENT=dict(model=PARENT_MODEL,optimizer=ADAM,steps=[385675])
def weights(name,arm):
    run=db.ROOT/'runs'/name
    spec=db.read(run/'launch.json')
    db.require(spec['mode']=='evaluate' and spec['plan']=='51dd6cdd3ae1ec4d68165c993feb4d7e4dddcb2ea1d0c54a4f8610bd321461a6','eval spec')
    if arm=='parent':return PARENT_MODEL,0,db.CKHASH
    db.require(arm=='A','arm')
    fit=db.ROOT/'runs'/spec['source']/arm
    x=db.read(fit/'epoch50.json');y=db.read(fit/'complete.json')
    db.require(y['arm']==arm and y['updates']==x['step']==200 and y['model']==x['model'],'training receipt')
    return x['model'],200,x['digest']
def validate_packet(m,packet,name):
    run,arm=name.rsplit('_',1)
    h,step,stored=weights(run,arm)
    db.require(m['checkpoint']==packet['checkpoint']==h and m['arm']==packet['arm']==arm and
        packet['training_step']==step and m['checkpoint_file']==packet['checkpoint_file']==stored,'checkpoint mismatch')
    db.require(m['key']==f"{packet['i']}_{packet['seed']}_oxygen" and m['path']==m['key']+'.pt','key mismatch')
    db.require(m['seed']==packet['seed'] and m['uid']==packet['uid'] and m['build']==packet['build'] and
        m['input_hash']==packet['source'] and m['tape']==packet['tape'] and m['decoder']==packet['decoder']==db.DEC,'input mismatch')
    return arm
