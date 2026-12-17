"""Shared single-step training, evaluation and zero-update model adapter. No entry point here."""
import dsal_base as db
from cross import PATHS
from common import setup,CARDS
k20,torch=setup()
import sys,math,os,numpy as np,random,hashlib
from dataclasses import replace
from pathlib import Path
from multiflowdock.dynamic_v2 import state as sm
from multiflowdock.dynamic_v2.contracts import DynamicV2State,DynamicV2Config
from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
from multiflowdock.dynamic_v2.loss import dynamic_v2_flow_loss,DynamicV2LossConfig
from multiflowdock.data_v2.contracts import BuildProfile
from train_dynamic_v2 import _activate_upstream
from infer_raw_complex import PINNED_EQUIFORMER_V3_COMMIT
sys.path.insert(0,str(db.HERE))
from oxygen import oxygen_select
from types import SimpleNamespace
def runtime():
    db.require(db.digest(sm.__file__)==db.SOURCE and db.digest(db.HERE/'oxygen.py')==db.DEC,'runtime changed')
    db.require(_activate_upstream(k20.UPSTREAM)==PINNED_EQUIFORMER_V3_COMMIT,'upstream')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
def seed(n):
    random.seed(n);np.random.seed(n%2**32);torch.manual_seed(n)
    if torch.cuda.is_initialized():torch.cuda.manual_seed(n)
def checksum(state):
    h=hashlib.sha256()
    def proc(x):
        if torch.is_tensor(x):
            h.update(str((str(x.dtype),list(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif type(x) in (list,tuple):
            for y in x:proc(y)
        elif isinstance(x,dict):
            for k,v in x.items():h.update(str(k).encode());proc(v)
        else:h.update(repr(x).encode())
    proc(state);return h.hexdigest()
def load_st(p):
    with torch.serialization.safe_globals([DynamicV2State]):return torch.load(p,weights_only=True,map_location='cpu')
def create(device,optimizer=True):
    runtime();seed(20260912)
    ck=db.CKPT
    db.require(ck.stat().st_size==882625534 and db.digest(ck)==db.CKHASH,'wrong parent')
    a=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    ct=a['training_contract'];params=a['model'];opt=a['optimizer']
    db.require(a['global_step']==302020 and len(params)==1055 and len(opt['state'])==794,'incomplete recovery')
    db.require(ct['equiformer_v3_upstream_commit']==PINNED_EQUIFORMER_V3_COMMIT and ct['lr']==1e-4 and ct['grad_clip']==1,'parent contract')
    db.require(ct['loss_config']==db.dataclasses.asdict(DynamicV2LossConfig()),'six-term loss')
    cfg=DynamicV2Config(**ct['dynamic_config']);cfg.validate()
    db.require(not cfg.use_static_context and cfg.architecture_id==ct['architecture_id'],'architecture')
    model=DynamicV2Denoiser(cfg).to(device)
    model.load_state_dict(params,strict=True)
    db.require(all(torch.equal(z.detach().cpu(),params[n]) and z.shape==params[n].shape and z.dtype==params[n].dtype for n,z in model.state_dict().items()),'partial load')
    if not optimizer:return model.eval(),None
    adam=torch.optim.AdamW(model.parameters(),lr=ct['lr'],weight_decay=ct['weight_decay'])
    db.require(len(opt['param_groups'])==1,'optimizer groups')
    key=opt['param_groups'][0]
    # This runtime explicitly serializes the AdamW-only flag; the original AdamW did not.
    current={k:v for k,v in adam.state_dict()['param_groups'][0].items() if k!='params'}
    saved={k:v for k,v in key.items() if k!='params'}
    if current.get('decoupled_weight_decay') is True:saved.setdefault('decoupled_weight_decay',True)
    db.require(saved==current,'AdamW hyperparameter change')
    order=list(model.named_parameters())
    db.require([n for n in params if n in dict(order)]==[n for n,p in order],'noncanonical parameter order')
    db.require(key['params']==list(range(len(order))),'noncanonical IDs')
    for j,s in opt['state'].items():
        db.require(all(s[k].shape==order[j][1].shape and torch.isfinite(s[k]).all() for k in ['exp_avg','exp_avg_sq']) and int(s['step'])==385675,'invalid AdamW moment')
    adam.load_state_dict(opt)
    db.require({k:v for k,v in adam.param_groups[0].items() if k!='params'}==current,'restore drift')
    db.require(len(adam.state)==794,'optimizer mismatch')
    for j,m in opt['state'].items():
        for key0,z in m.items():db.require(torch.equal(z.cpu(),adam.state[order[j][1]][key0].cpu()),'AdamW readback')
    return model,adam
def inputs(i,device,cache,entry=None):
    if entry is None:entry=db.read(db.ORIG/'entries.json')[str(i)]
    s,x,y=k20.model_input(entry,device,cache,BuildProfile.INPUT_ONLY)
    db.require(y is None and s.targets is None and s.meta['sample_uid']==entry['sample_uid'] and s.meta['build_uid']==entry['PT']['sample_build_uid'],'input-only binding')
    return x
def case(i,s,device,cache,stage='validated'):
    p=db.ROOT/'bank'/db.tag(i,s)
    if stage=='validated':
        l=db.read(db.ROOT/'locked.json')
        addr=l['rows'][db.tag(i,s)];f=p/'validated.pt'
        db.require(db.digest(f)==addr['sha'] and l['decoder']==db.DEC and all(db.digest(db.HERE/k)==v for k,v in l['preparation'].items()),'bank changed')
    else:
        db.require(stage=='qa_preliminary','unknown bank')
        f=p/'slots.pt';addr=db.read(p/'ready.json');db.require(db.digest(f)==addr['slots'],'changed')
    b=load_st(f)
    entry=db.read(db.ORIG/'entries.json')[str(i)]
    db.require(entry['sample_uid']==addr['uid']==b['uid'] and entry['PT']['sample_build_uid']==b['build']==addr['build'] and b['decoder']==db.DEC,'bank PT mismatch')
    xx=inputs(i,'cpu',cache,entry)
    q0=sm.build_inference_state(xx,b['site'],generator=torch.Generator().manual_seed(s))
    db.require(k20.state_hash(q0,torch)==b['source']==k20.state_hash(b['nodes'][0],torch),'wrong start')
    x={n:a.to(device) if torch.is_tensor(a) else a for n,a in xx.items()}
    return SimpleNamespace(i=i,s=s,x=x,xcpu=xx,b=b,site=b['site'].to(device),idx=b['idx'].to(device),device=device)
def data(c,slot,arm):
    q,t,enabled=db.sample(c.xcpu,c.b,slot,arm)
    return db.map_state(q,c.device),db.map_state(t,c.device),enabled
def forward(model,c,q):
    with torch.autocast(device_type=q.t.device.type,dtype=torch.bfloat16,enabled=q.t.is_cuda):
        return model(c.x,q,c.site)
def objective(model,c,slot,arm):
    seed(slot['rng'])
    q,t,active=data(c,slot,arm)
    v=forward(model,c,q)
    loss,log=dynamic_v2_flow_loss(v,t,c.b['weights'],inputs=c.x,state=q)
    db.require(torch.isfinite(loss).item(),'non-finite')
    return loss,dict(i=c.i,s=c.s,arm=arm,active=active,k=slot['k'],j=slot['j'],t=slot['t'],loss=float(loss.detach()),heads={k:float(log[k].detach()) for k in db.TERMS},inputs=k20.state_hash(q,torch),labels=checksum(db.elt(t)))
def init_inference(i,n,device,cache,train=False):
    # No bank, labels, geometry references or training cache are opened in the inference reader.
    x=inputs(i,'cpu',cache)
    site=db.read(db.ORIG/f's{i}/site.json')
    ent=db.read(db.ORIG/'entries.json')[str(i)]
    db.require(ent['sample_uid']==site['uid'],'site UID')
    mask=torch.tensor(site['mask'],dtype=torch.bool)
    seed0,tape=db.tape(i,n,train)
    z=sm.build_inference_state(x,mask,generator=torch.Generator().manual_seed(seed0))
    idx=links(x)
    return SimpleNamespace(i=i,s=seed0,device=device,initial=db.map_state(z,device),q0=k20.state_hash(z,torch),site=mask.to(device),idx=idx.to(device),
        x={n:a.to(device) if torch.is_tensor(a) else a for n,a in x.items()},tape=tape,uid=ent['sample_uid'],build=ent['PT']['sample_build_uid'])
def links(x):
    ri=x['prot_atom_res_index'].tolist();names=[v.strip() for v in x['prot_atom_name']]
    lut={(r,n):j for j,(r,n) in enumerate(zip(ri,names))}
    bonds={tuple(sorted(q)) for q in x['prot_atom_bond_index'].T.tolist()}
    ids=[]
    for c,n in x['prot_peptide_atom_pair_index'].T.tolist():
        if names[c]=='N':c,n=n,c
        if (names[c],names[n])!=('C','N') or ri[c]==ri[n]:continue
        a=ri[c];row=[lut.get((a,k),-1) for k in ('N','CA','C','O')]+[n]
        if min(row)<0 or row[2]!=c or (a,'OXT') in lut:continue
        if all(tuple(sorted(k)) in bonds for k in [(row[1],row[2]),(row[2],row[3])]):ids.append(row)
    db.require(len(set(v[3] for v in ids))==len(ids),'ambiguous O')
    return torch.tensor(ids,dtype=torch.long).view(-1,5)
@torch.no_grad()
def generate(model,c,decoder=True):
    model.eval();q=c.initial;states=[db.map_state(q,'cpu')];velocity=[]
    for j,n in enumerate(c.tape):
        seed(n)
        v=db.elt(forward(model,c,q))
        q=db.advance(c.x,q,v,.05,c.idx,decoder)
        db.require(all(torch.isfinite(getattr(q,k)).all() for k in ('prot_atom_pos','lig_atom_pos','prot_chi','prot_frame_rotation_raw')),'rollout nonfinite')
        velocity.append(tuple(a.cpu() for a in v));states.append(db.map_state(q,'cpu'))
    db.require(len(states)==21 and abs(float(q.t)-1.)<1.e-5,'rollout lengths')
    return dict(i=c.i,seed=c.s,uid=c.uid,build=c.build,source=c.q0,tape=c.tape,states=states,v=tuple(torch.stack(w) for w in zip(*velocity)),decoder=db.DEC if decoder else 'original')
