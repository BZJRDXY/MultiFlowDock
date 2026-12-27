from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
import numpy as np, torch
from chains02 import rec,root
def fit(a,b):
 am=a.mean(0);bm=b.mean(0)
 l,s,r=np.linalg.svd((a-am).T@(b-bm));l[:,-1]*=np.linalg.det(l@r)
 h=l@r
 def transform(points):return (points-am)@h+bm
 return transform,float(np.mean(((transform(a)-b)**2).sum(-1))**.5)
def info(i):
 r=d.execute('select *from eligibility where i=?',(i,)).fetchone()
 v=rec(r);p=Path(r['root'])/'samples'/r['id'];m=read(p/'artifact_manifest.json')
 md={z['relative_path']:z['content_sha256']for z in m['artifacts']}
 def get(f):return torch.load(checked(p/f,md[f]),weights_only=True,map_location='cpu')
 aa=get('input/protein_atom_input.pt');y=get('target/protein_endpoint_target.pt');t=get('target/target_graph.pt')
 rid=aa['prot_atom_res_index'].long().tolist();valid=y['target_prot_atom_valid'].bool()
 ca={rid[k]:k for k,n in enumerate(aa['prot_atom_name'])if n=='CA'and valid[k]}
 v['targets']={s:y['target_prot_atom_pos_holo_aligned'][ca[ix]].double().numpy()for s,ix in v['slots'].items() if ix in ca}
 v['ligxyz']=t['target_lig_atom_pos_holo_apo'].double().numpy()
 v['atom_order']=m['ligand_atom_order_uid']
 return v
def check(z,q):
 a,b=info(q['i']),info(q['j']);km=sorted(set(a['targets'])&set(b['targets']))
 x,y=[np.array([r['targets'][s]for s in km])for r in [a,b]]
 h,err=fit(x,y)
 loc=[k for k,s in enumerate(km)if s in a['site']|b['site']]
 pa,pb=[np.array([r['xyz'][r['slots'][s]]for s in km])for r in [a,b]]
 af,aporms=fit(pa,pb)
 return dict(apo=z['apo'],holo=z['holo'],lig=z['chem'],pair=q,chain_a=a['out']['mapping'],chain_b=b['out']['mapping'],holo_common=len(km),holo_ca_rms=err,ligand_center_after_holo=float(np.linalg.norm(h(a['lig'])-b['lig'])),ligand_heavy_rms_after_holo=float(np.mean(((h(a['ligxyz'])-b['ligxyz'])**2).sum(-1))**.5)if a['atom_order']==b['atom_order']else None,apo_ca_rms=aporms,apo_site_ca_rms=float(np.mean(((af(pa[loc])-pb[loc])**2).sum(-1))**.5),site_common_slots=len(loc))
res=[]
for z in stream('chain.jsonl.gz'):
 for q in z['pairs']:
  if q['same_input'] and q['direct_fm']and q['slot_disjoint']and q['center_after_apo_fit']>1:
   safe();res.append(check(z,q))
assert len(res)==12
emit('chain12.json',dict(**sign(),source=sha(V/'chain.jsonl.gz'),samples=res))
log(max(v['holo_ca_rms']for v in res),max(v['ligand_center_after_holo']for v in res))
