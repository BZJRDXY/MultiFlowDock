"""Post-generation CPU-only scoring, paired protocol, fixed official tools."""
from c2_common import *
from c2_starts import draw
import c1score as original
import c1turn as angles
import source
source.ROOT=OUT
source.assess.CPU_OUT=OUT
os.environ['TMPDIR']=str(OUT/'tmp')
assert not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES']
assert sha(L.P/'c1score.py')=='1ae7cb78095b4216ee306a4d6cff58584b3e26cd1414a35eaf4e1fcb90ffb6f0'

def score(folder,phase,j,model_hash,trial=1,full=True):
    assert phase in ['parent','tuned'] and 0<=j<60 and folder.resolve().is_relative_to(OUT.resolve())
    assert read(OUT/'sealed50.json')['evaluation']==sha(DEST/'k10.json')
    r=read(DEST/'k10.json')[j]
    meta=read(folder/'cases'/f'{j:02d}.json')
    f=folder/f'{j:02d}.pt';assert sha(f)==meta['sha']
    x=rt.load_st(f)
    assert x['model']==meta['model']==model_hash and x['decoder']==db.DEC
    assert all(x[k]==meta[k]==v for k,v in r.items()) and x['arm']==phase==meta['arm']
    i=r['i'];c=original.setup_case(i)
    assert k20.state_hash(draw(c,r['seed']),torch)==r['q0']==k20.state_hash(x['states'][0],torch)
    ctx=original.b.context(i);trace=[]
    for q in x['states']:
        a=original.b.state_metrics(ctx,q)
        trace.append(dict(pose=a['pose_A'],center=a['ligand_center_error_A'],shape=a['ligand_internal_shape_A']))
    assert len(trace)==21
    turn=angles.turns(ctx,x,dict(trace=trace,arm=phase))
    last=trace[-1]
    gap=last['pose']>=2 and last['center']**2+last['shape']**2<4
    record=dict(**r,index=j,arm=phase,model=model_hash,sha=meta['sha'],center=last['center'],trace=trace,
        turn=turn,orientation_gap=gap,pose=last['pose'],seconds=meta['wall'])
    if not full:return record
    output=OUT/f's{i}'/'terminal'/folder.relative_to(OUT)/f'{j:02d}_{trial}'
    assert output.resolve().is_relative_to(OUT.resolve())
    output.mkdir(exist_ok=False,parents=True)
    score=original.official(c,output,x['states'][-1])
    assert not score['problems'] and abs(score['pose']-record['pose'])<1e-4
    record.update(score)
    record.update(path=original.dense_stats(c,x['states'],x['v']),directory=str(output))
    event=original.b.native(output)
    for k in ('ca','pp'):
        record[k+'_inner']=sum(t['absolute'] for t in event[k].values() if t['new'] and t['region'] in ('R5','boundary'))
    frozen(output/'c2_grade.json',record)
    return record
