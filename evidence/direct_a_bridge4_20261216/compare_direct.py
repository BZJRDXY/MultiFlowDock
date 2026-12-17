"""Only A runs on the held-out panel. Compare to identical immutable previous runs."""
from pathlib import Path
import os,time,sys,subprocess,fcntl,traceback,math
from statistics import mean
import dsal_base as db
import a_io as io
from metrics_final import pair,summary
io.patch()
R=db.ROOT;prior=R.parent/'dsal_fit4_20261216'
pins={'G':'3fe05e86715a94a9f8cd3a254bb92ebdc0824985d1f7e84ce691210017d5c064',
      'D':'cd58395d779799e2f121e932f9b835802c788c0cef7391f86bf581063b0c71e5',
      'parent':'88e97fd8f13b2e048d1119aeaa5ff03709862faf48b4dbfa1ccb56ce39414798'}
def checkold():
    assert db.digest(R/'screened.json')==db.digest(prior/'screened.json')
    base={}
    for arm,h in pins.items():
        f=prior/f'k10_{arm}_scores.json'
        assert db.digest(f)==h
        a=db.read(f)
        assert len(a)==40 and all(t['arm']==arm and t['decoder']=='oxygen' for t in a)
        for r in a:
            src=prior/'testing'/f'k10_{arm}'/f"{r['i']}_{r['s']}_oxygen.json"
            y=db.read(src)
            assert y['decoder']==db.DEC and y['checkpoint']==r['checkpoint'] and y['digest']==r['pathhash'] and y['tape']==r['tape']
        base[arm]=a
    return base
def grade():
    source=checkold()
    if not (R/'k10_A_scores.json').exists():
        subprocess.run([sys.executable,'-B','score_direct.py','k10_A'],check=True,timeout=2800)
    m=db.read(R/'k10_A_scores.json')
    assert len(m)==40
    hashes=io.weights('k10','A')
    assert all((a['checkpoint'],a['step'],a['file_sha'])==hashes and a['arm']=='A' for a in m)
    def summarize(z):
        a=summary(z)
        for t in a:
            current=[v for v in z if t['pdb'] in ('ALL',v['pdb'])]
            assert len(current)==(40 if t['pdb']=='ALL' else 10)
            for k in ['pp_severity_new','ca_severity_new','min_ratio_end','R5','side']:
                t[k]=mean(q[k] if k in q else q['summary'][k] for q in current)
        return a
    table={a:summarize(group) for a,group in {**source,'A':m}.items()}
    pairs={a:pair(group,m) for a,group in source.items()}
    a,b=table['A'][-1],table['G'][-1];g=pair(m,source['G'])
    pairs['A_to_G']=g
    gate=dict(net4=g['net']>=4,systems2=g['net_positive_systems']>=2,hold90=g['retained'] is None or g['retained']>=.9,
              pose=b['S2']>=a['S2'],arc=g['arc_drop_equal_systems'] is not None and g['arc_drop_equal_systems']>=.1,
              pp=b['pp_severity_new']<=a['pp_severity_new'],angle=b['ca_severity_new']<=a['ca_severity_new'],contact=b['f1']>=a['f1'])
    for k,z in table.items():print(k,[(t['pdb'],t['joint'],round(t['f1'],4))for t in z],flush=True)
    print('GATE',gate,flush=True)
    for k,x in source.items():
        out=R/(k+'_prior.json')
        if not out.exists():db.write(out,x)
        assert db.read(out)==x
    db.write(R/'report.json',dict(summary=table,pairs=pairs,pins=pins,predeclared=gate,pass_all=all(gate.values()),time=time.time()))
if __name__=='__main__':
    checkold()
    if sys.argv[1:]==['check']:print('baseline pinned');sys.exit(0)
    with (R/'score.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        db.require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
        watch=['compare_direct.py','score_direct.py','metrics_final.py','source.py','carbonyl_evaluation.py','upstream/check_path.py']
        hashes={k:db.digest(k) for k in watch}
        if not (R/'scores_bound.json').exists():db.write(R/'scores_bound.json',hashes)
        assert db.read(R/'scores_bound.json')==hashes
        deadline=time.time()+14000
        while not (R/'testing/k10_A/exit.json').exists():
            if time.time()>deadline or (R/'error.json').is_file():raise RuntimeError('stopped')
            time.sleep(5)
        assert all(db.digest(k)==v for k,v in hashes.items())
        grade()
