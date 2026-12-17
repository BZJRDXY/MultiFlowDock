"""Frozen sources, identities and measured endpoints only. Heavy weights/trajectories remain on server."""
from pathlib import Path
import json,hashlib,tarfile,time
from dsal_io import hashfile
import dsal_base as db
import a_io
P=db.HERE;R=db.ROOT
M=R.parent/'real_recovery_m4_20261216'
OLD=R.parent/'dsal_fit4_20261216'
def archive():
    assert db.read(R/'preflight.json')['sha']==a_io.versions()
    q=db.read(R/'verified_resume.json');assert q['first']['update']==q['stop']['new_updates']+1 and q['first']['new_skips']==q['stop']['new_skips']
    assert db.read(R/'gpu_done.json')['count']==40
    assert db.read(R/'report.json')['summary']['A'][-1]['n']==40
    assert all(hashfile(P/f)==v for f,v in db.read(R/'scores_bound.json').items())
    assert db.read(R/'bridges_exit.json')['codes']==[0,0] and db.read(R/'bridge_done.json')['n']==20
    hardware={};files={}
    for name in ['pairedQA/G/qualification_0.json','pairedQA/G/qualification_1.json','fit50/G/parent_0.json','fit50/launch.json']:
        files['compare/'+name]=OLD/'runs'/name
    files['compare/previous_M.json']=M/'k10_M_scores.json'
    files['compare/admitted.json']=M/'admitted.json'
    for root,label in [(R,'run'),(P,'src')]:
        for f in root.rglob('*'):
            if not f.is_file():continue
            rel=f.relative_to(root)
            if 'tmp' in rel.parts or '__pycache__' in rel.parts:continue
            if label=='src' and f.suffix!='.py':continue
            if label=='run':
                if rel.parts[0]=='bank' or f.suffix not in ('.json','.log','.pt'):continue
                if f.suffix=='.pt' and (rel.parts[0]=='testing' or f.name.startswith('step')):
                    hardware[rel.as_posix()]=hashfile(f);continue
            files[label+'/'+rel.as_posix()]=f
    for f in (OLD/'runs/fit50/G').rglob('*.json'):
        files['compare/G/'+f.relative_to(OLD/'runs/fit50/G').as_posix()]=f
    for f in (R/'bridge_scores').glob('*.json'):
        x=db.read(f)
        for k,v in x['out'].items():
            old=Path(v['folder'])
            if old.is_relative_to(R):continue
            assert old.is_relative_to(M)
            for file in (old/'native_events_vs_apo_holo.json',old/'official/PB.json',old/'official/PLIF.json',old/'geometry.json'):
                files['compare/bridge/'+file.relative_to(M).as_posix()]=file
    for arm in ['G','parent','D','M']:
        src=M if arm=='M' else OLD
        for r in db.read(src/f'k10_{arm}_scores.json'):
            folder=f"s{r['i']}/k10_{arm}/{r['i']}_{r['s']}_oxygen"
            for name in ('official/PLIF.json','native_events_vs_apo_holo.json'):
                files[f'compare/{folder}/{name}']=src/folder/name
    meta=dict(time=time.time(),sha={n:hashfile(f)for n,f in files.items()},server_assets=hardware,root=str(R),project=str(P),
         checkpoint=db.CKHASH,trunk=db.read(R.parents[1]/'trunk_joint_fullpt38598_gpu457_extend70_20261213_2325/state.json'))
    file=P/'receipt_data.json';db.write(file,meta)
    out=P/'direct_and_bridge.tar.gz'
    with tarfile.open(out,'x:gz',compresslevel=3) as t:
        t.add(file,arcname='receipt_data.json')
        for name,f in files.items():t.add(f,arcname=name)
    print(len(files),len(hardware),out.stat().st_size,hashfile(out))
if __name__=='__main__':archive()
