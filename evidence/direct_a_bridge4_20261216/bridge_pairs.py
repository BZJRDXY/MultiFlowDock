"""CPU identity tracking, solely the 5 failed originals and 1 loss. No model calls."""
from basis import *
import dsal_base as db
import a_bridge as ab
import csv,sys
out=csv.writer(sys.stdout)
out.writerow(['key','k','n','step','prot_chain','residue','atom','lig_pt','auto','first','full','teacher','min_auto','min_first','min_full','min_teacher','full_to_teacher_rms_lig','full_to_teacher_rms_prot'])
def rms(a,b):return float((a-b).square().sum(-1).mean().sqrt())
for t in ab.bind():
    d=read(ROOT/'bridge_scores'/(t['key']+'.json'))
    if d['out']['auto']['joint'] and d['out']['full']['joint']:continue
    i,s,k,n=t['i'],t['s'],t['k'],t['n']
    f=ROOT/'runs/bridges/B'/(t['key']+'.pt');assert sha(f)==d['source']
    pt=load(f)['conditions'];q=load(ROOT/'bank'/db.tag(i,s)/'screened.pt')
    b,a,_=ab.get(t)
    seq=[a['states'][k:],pt['first']['nodes'],pt['full']['nodes'],q['nodes'][k:]]
    assert state_error(seq[2][n],seq[3][n])<.0005
    r=masks_radii(read(inp(i)/'geometry.json'))[2]
    keys=read(inp(i)/'ref/ready.json')['atom_keys']
    ratios=[]
    for rows in seq:
        p=torch.stack([z.prot_atom_pos for z in rows]);l=torch.stack([z.lig_atom_pos for z in rows])
        ratios.append(distances(p,l)/r)
    u,v=divmod(int(ratios[2][-1].argmin()),r.shape[1])
    for j in range(21-k):
        x,y=seq[2][j],seq[3][j]
        out.writerow([t['key'],k,n,j+k,keys[u][0],keys[u][1],keys[u][-1],v,*[float(w[j,u,v]) for w in ratios],*[float(w[j].min())for w in ratios],
                    rms(x.lig_atom_pos,y.lig_atom_pos),rms(x.prot_atom_pos,y.prot_atom_pos)])
