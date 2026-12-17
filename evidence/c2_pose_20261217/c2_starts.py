"""INPUT_ONLY stage. Choose wide coverage before opening any demonstration."""
from c2_common import *
import math

def draw(c,s):
    return sm.build_inference_state(c.x,c.site,generator=torch.Generator().manual_seed(s))

def freeze():
    out=[]
    for i in CASES:
        c=context(i,'cpu',{})
        original=[start(c,s) for s in db.SEEDS]
        # Match the production random stream (truncated Gaussian, Haar).
        # Subsample on initial rotations only. Never use a teacher, affinity or clash score.
        seeds=list(range(22000000+i*1000,22000000+i*1000+128))
        cube=[draw(c,s) for s in seeds]
        rotations=torch.cat([v.lig_rotation for v in original+cube]).double()
        sim=((rotations.flatten(1)@rotations.flatten(1).T-1)*.5).clamp(-1,1)
        taken=[0,1,2]
        for j in range(9):
            score=sim[3:,taken].max(1).values
            row=int(score.argmin());idx=row+3
            assert idx not in taken
            taken.append(idx)
            q=cube[row];sig=k20.state_hash(q,torch)
            assert sig not in c.meta['starts'].values() and float(q.t)==0
            assert not q.lig_torsion.any() and not q.prot_chi.any()
            out.append(dict(i=i,seed=seeds[row],uid=c.uid,build=c.build,q0=sig,
                            min_deg=math.degrees(math.acos(float(score[row])))))
    assert len(set(v['q0'] for v in out))==len(out)==54
    frozen(DEST/'starts.json',dict(input_sha=sha(L.D/'inputs.json'),code=sha(Path(__file__)),rows=out))
    print('sealed',len(out),'minimum additional separation',min(q['min_deg'] for q in out))

if __name__=='__main__':freeze()
