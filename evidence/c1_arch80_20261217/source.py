"""Immutable receptor study, same 100 goal hashes. CPU only."""
from pathlib import Path
import os,sys,json,hashlib,time,subprocess,traceback,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
from functools import lru_cache
ROOT=Path(os.environ['TMPDIR']).parent
HERE=Path(__file__).resolve().parent
assert ROOT.name==HERE.name and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(HERE/'upstream'))
from cross import PATHS
from audit import setup,MANIFEST
k20,torch=setup()
import assess
assess.TORCH=torch;assess.CPU_OUT=ROOT
sys.path[:0]=[str(assess.RUN),str(assess.COMMUNITY/'source/scripts')]
from run_terminal_community_full import export_case
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.dynamic_v2 import state as dyn
from multiflowdock.dynamic_v2.contracts import DynamicV2State
from bridge_path import sha,baseline,replay,chart,state_error,advance,masks_radii
from check_path import dump
from path_metrics import state_metrics
from dataclasses import replace
import numpy as np
ORIG=ROOT.parent/'endpoint_teacher100_20261216'
def read(p):return json.loads(p.read_bytes())
assert sha(ORIG/'archive.json')=='3cb6b88ed2eac7cae4ee55d60f8b5fecc687966aab2c3e0080672bc375db359b'
archive=read(ORIG/'archive.json')
records={a['i']:a for a in archive['goals']}
assert len(records)==len(set(a['uid'] for a in records.values()))==100
entries={int(k):v for k,v in read(ORIG/'entries.json').items()}
cache={}
def folder(i):return ROOT/f's{i}'
def inp(i):return ORIG/f's{i}'
def base(i):return inp(i)/records[i]['method']
def ref(i):return inp(i)/'ref/reference/holo'
def orig(i):return records[i]['metrics'][records[i]['method']]
def load(p):
    with torch.serialization.safe_globals([DynamicV2State]):return torch.load(p,map_location='cpu',weights_only=True)
def source(i):
    r=records[i];h=inp(i)/('goal_'+r['method']+'.pt')
    assert sha(h)==orig(i)['state_sha']
    state=load(h)
    sample,x,y=k20.model_input(entries[i],'cpu',cache,BuildProfile.GENERATOR_TRAINING)
    assert sample.meta['sample_uid']==r['uid'] and sample.meta['build_uid']==r['metrics'][r['method']].get('build',entries[i]['PT']['sample_build_uid'])
    assert len(x['prot_atom_pos_apo'])==len(state.prot_atom_pos)
    assert sha(inp(i)/'geometry.json')==archive['files'][f's{i}/geometry.json']
    return state,x,y,read(inp(i)/'geometry.json')
def context(i):return assess.make_context(entries[i],Path(entries[i]['reference_directory']),k20.model_input,cache)
def native(folder):
    out={}
    for r in read(folder/'native_events_vs_apo_holo.json')['records']:
        if r['reference']!='holo':continue
        kind={'native/clashscore2':'pp','native/bond_angle/mp_angles':'ca'}.get(r['family'])
        if kind:
            assert r['status']=='MEASURED'
            out[kind]={t['event_id']:t for t in r['events'] if t['predicted'] and (kind=='pp' or t['connecting_backbone'])}
    assert len(out)==2
    return out
def cdl(i):
    try:
        d=folder(i);d.mkdir(exist_ok=True)
        if (d/'cdl.json').exists():return
        source(i)
        evt=native(base(i))
        assert sum(t['new'] for t in evt['pp'].values())==orig(i)['probe'] and sum(t['new'] for t in evt['ca'].values())==orig(i)['angles']
        svc=HERE.parent/'denoiser_newteacher_guard12_fit100_20261210/samedof_cdl_service_v2.py'
        r=subprocess.run([str(assess.PYTHONS['CCTBX']),'-B',str(svc),str(base(i)/'official/protein.pdb')],input='{}\n{"stop":true}\n',text=True,capture_output=True,timeout=180)
        (d/'cdl.log').write_text(r.stderr)
        r.check_returncode()
        packet=next(json.loads(t) for t in r.stdout.splitlines() if t.startswith('{'))
        assert packet['status']=='NATIVE_CDL_TARGETS' and packet['angles']
        dump(d/'cdl.json',packet)
        print(i,len(packet['angles']),flush=True)
    except Exception:print('ERROR',i,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(32) as t:list(t.map(cdl,records))
    print('DONE')
