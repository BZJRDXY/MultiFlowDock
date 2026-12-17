"""Input-only bindings. No endpoint or training bank is opened by the inference reader."""
import csv, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
import dsal_runtime as rt
from dsal_runtime import db, torch, k20, sm
from dsal_io import publish, hashfile as sha

P, R = db.HERE, db.ROOT
V = R.parents[2]/'datasets/cache/pretrain_38598_pending_v1'
D = V/'research'/P.name
CASES = {1014:'4TU4',1118:'7RWO',1039:'2FLH',1074:'2P7G',1083:'5AKW',1108:'8D0E'}
db.PANEL = tuple(CASES)
read, require = db.read, db.require
assert sys.flags.optimize == 0 and Path(os.environ['TMPDIR']).parent == R
assert sha(P/'oxygen.py') == db.DEC and sha(sm.__file__) == db.SOURCE
torch.set_num_threads(1)


def commit(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}')
    with tmp.open('xb') as f:
        torch.save(value, f)
    os.link(tmp,path)
    tmp.unlink()
    return sha(path)


def frozen(path, data):
    if path.exists():
        require(read(path)==data, f'conflict: {path}')
    else:
        publish(path,data)


def rows(name):
    with (P/name).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if int(r['i']) in CASES]


def context(i,device,cache):
    row=read(D/'inputs.json')[str(i)]
    ent=row['entry']
    require(sha(Path(row['manifest']))==row['manifest_sha'],'sample manifest')
    x=rt.inputs(i,'cpu',cache,ent)
    require(rt.checksum(x)==row['topology'],'changed input tensors')
    x={k:v.to(device) if torch.is_tensor(v) else v for k,v in x.items()}
    return NS(i=i,x=x,site=torch.tensor(row['site'],dtype=torch.bool,device=device),idx=rt.links(x).to(device),
              uid=ent['sample_uid'],build=ent['PT']['sample_build_uid'],device=device,meta=row)


def start(c,s):
    assert c.site.device.type=='cpu'
    z=sm.build_inference_state(c.x,c.site,generator=torch.Generator().manual_seed(s))
    require(k20.state_hash(z,torch)==c.meta['starts'][str(s)],'wrong q0')
    return z


def bind():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    assert sha(V/'population.jsonl')=='d5dbf5c1ed736f053f5b05fbc32a03c69f9a7ced1f530eca64cb8a57ce53489a'
    assert sha(D/'excluded.jsonl')=='f513e939c66902cf617f3af224115dbd941d4f6be7e9187882e313927a6ac7ee'
    excluded={json.loads(r)['uid'] for r in (D/'excluded.jsonl').read_bytes().splitlines()}
    authority=[json.loads(r) for r in (V/'population.jsonl').read_bytes().splitlines()]
    bound=read(V/'bound_rows.json')
    assert len(bound)==38598 and len(excluded)==190
    assert all(all(r[k]==v for k,v in a.items()) for r,a in zip(bound,authority,strict=True))
    source={r['UID']:r for r in bound}
    inputs, evaluation, cache = {}, [], {}
    for i,pdb in CASES.items():
        raw=read(db.ORIG/'entries.json')[str(i)]
        ent={k:raw[k] for k in ('id','sample_uid','PT','panel16_index','family')}
        uid=ent['sample_uid'];pt=ent['PT'];b=source[uid]
        assert uid not in excluded and b['id']==ent['id'] and ent['id'][:4].upper()==pdb
        assert (pt['root'],pt['index'],pt['sample_build_uid'])==(b['root'],b['input_index'],b['build_uid'])
        manifest=Path(pt['root'])/'samples'/ent['id']/'artifact_manifest.json'
        assert sha(manifest)==b['sample_manifest_sha256']
        x=rt.inputs(i,'cpu',cache,ent)
        site=read(db.ORIG/f's{i}/site.json');assert site['uid']==uid and any(site['mask'])
        mask=torch.tensor(site['mask'],dtype=torch.bool)
        starts={}
        for training,seq in [(True,db.SEEDS),(False,range(10))]:
            for n in seq:
                s,tape=db.tape(i,n,training)
                q=sm.build_inference_state(x,mask,generator=torch.Generator().manual_seed(s))
                key=k20.state_hash(q,torch)
                apo=float((q.prot_atom_pos-x['prot_atom_pos_apo']).norm(dim=-1).max())
                assert key not in starts.values() and apo<.0005,(i,s,key,apo)
                assert not any(z.any() for z in [q.prot_frame_translation_raw,q.prot_frame_rotation_raw,q.prot_chi,q.lig_torsion])
                starts[str(s)]=key
                if not training:evaluation.append(dict(i=i,seed=s,number=n,tape=tape,q0=key,uid=uid,build=b['build_uid']))
        inputs[str(i)]=dict(entry=ent,starts=starts,topology=rt.checksum(x),manifest=str(manifest),manifest_sha=sha(manifest),site=mask.tolist(),apo_err=apo)
        print(i,pdb,'atoms',len(q.prot_atom_pos),len(q.lig_atom_pos),'site',int(mask.sum()),'q0',len(starts),'apo',apo)
    assert len({r['uid'] for r in evaluation})==6 and len(evaluation)==60
    expected=read(db.ORIG/'starts.json')
    assert all(inputs[str(i)]['starts'][str(s)]==expected[str(i)][str(s)] for i,s in db.pairs())
    frozen(D/'inputs.json',inputs);frozen(D/'evaluation.json',evaluation)
    frozen(R/'bound.json',dict(cases=list(CASES.values()),excluded=0,train=18,k10=60,
          digests={str(p):sha(p) for p in [V/'population.jsonl',D/'excluded.jsonl',D/'inputs.json',D/'evaluation.json',P/'oxygen.py',Path(sm.__file__)]}))
    print('BOUND',sha(D/'inputs.json'))


if __name__=='__main__':bind()
