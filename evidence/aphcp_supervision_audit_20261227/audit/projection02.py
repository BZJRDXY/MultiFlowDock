from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
import re,linecache,traceback
contracts()
cfg=engine()
import torch
from multiflowdock.dynamic_v2 import state as st
from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
assert sha(Path(st.__file__))=='871fa7423622ec1e9c77840ab458151cbd85f26d3db8c98cb1d91cee71046eb3'
def fail(e):
 assert 'PROJECTION_NOT_CONVERGED'in str(e)
 x=[f for f in traceback.extract_tb(e.__traceback__) if f.name=='build_fm_training_state']
 msg=str(e)
 return dict(phase='sample' if x and 'frame_tr_t,' in x[0].line else 'endpoint' if x and 'frame_tr_reachable' in x[0].line else 'call',edge=list(map(int,re.search('atoms=\\[(\\d+), (\\d+)\\]',msg).groups())),residual=float(msg.split('residual_a=')[1].split(':')[0]),desired=float(msg.split('desired_a=')[1].split(':')[0]),line=x[0].lineno if x else None)
@torch.no_grad()
def test(r,loader,k):
 safe()
 _,x,y=loader.loss_inputs(k)
 site=st.build_true_pocket_training_mask(x,y)
 mask=x['prot_res_frame_action_valid'].bool() & y['target_res_frame_valid'].bool()
 tr=torch.where(mask[:,None],y['target_res_frame_delta_trans'].to(x['lig_atom_pos_seed']),0)
 rot=torch.where(mask[:,None],y['target_res_frame_delta_rotvec'].to(x['lig_atom_pos_seed']),0)
 tr,rot=st._fill_unsupervised_frame_context(x,tr,rot,mask)
 zero=torch.zeros_like(tr)
 def probe(batch,a,b):
  try:
   ztr,zrot=st._constrain_independent_frames(batch,a,b)
   return dict(phase='ok',max_apo_error=float(st.protein_covalent_constraint_metrics(batch,translation=ztr,rotation=zrot)['absolute_error'].max()))
  except RuntimeError as e:return fail(e)
 x64={k:(v.double()if torch.is_tensor(v)and v.is_floating_point()else v) for k,v in x.items()}
 z=probe(x,zero,zero);z64=probe(x64,zero.double(),zero.double())
 ep64=probe(x64,tr.double(),rot.double())
 ref0=st._frame_constraint_points(x,zero,zero)[0];ref64=st._frame_constraint_points(x64,zero.double(),zero.double())[0]
 dd=float(((ref0[1]-ref0[0]).norm(dim=-1).double()-(ref64[1]-ref64[0]).norm(dim=-1)).abs().max())
 trials=[]
 parent=read(Q/'failure_evidence'/(str(r['i'])+'.json'))
 for prev in parent['checks']:
  t=prev['t_requested']
  try:
   st.build_fm_training_state(x,y,site,generator=torch.Generator(device='cpu').manual_seed(int(r['payload'][:15],16)),time=t,**MJ['policy'])
   trial=dict(phase='ok')
  except RuntimeError as e:
   trial=fail(e);trial['confirmed']=prev['error']==(type(e).__name__+':'+str(e)[:200])
  trial['t']=t;trials.append(trial)
 try:
  st._constrain_independent_frames(x,tr,rot)
  endpoint={'phase':'ok'}
 except RuntimeError as e:
  endpoint=fail(e);endpoint['phase']='endpoint'
 pi=st._frame_constraint_atom_pairs(x);pairset={tuple(v)for v in pi.T.tolist()}
 pep={tuple(sorted(v))for v in x['prot_peptide_atom_pair_index'].T.tolist()}
 atom=x['prot_atom_res_index'].long()
 mov=x['prot_res_frame_input_valid'].bool()
 f=Path(r['root'])/'samples'/r['id'];m=read(checked(f/'artifact_manifest.json',r['sample_manifest_sha256']))
 name='input/protein_atom_input.pt'
 aa=torch.load(checked(f/name,next(z['content_sha256']for z in m['artifacts']if z['relative_path']==name)),weights_only=True,map_location='cpu')
 ed={}
 for a in trials+[endpoint,z,z64,ep64]:
  if 'edge'not in a:continue
  i,j=a['edge'];assert (i,j)in pairset
  def dist(p):return float((p[i]-p[j]).double().norm())
  ia,ib=int(atom[i]),int(atom[j])
  out=dict(apo=dist(x['prot_atom_pos_apo']),holo=dist(y['target_prot_atom_pos_holo_aligned'])if bool(y['target_prot_atom_valid'][[i,j]].all())else None,peptide=(i,j)in pep,slots=[ia,ib],movable=mov[[ia,ib]].tolist(),site=site[[ia,ib]].tolist(),frame_mask=mask[[ia,ib]].tolist(),names=[aa['prot_atom_name'][i],aa['prot_atom_name'][j]])
  out['desired_agrees']=abs(out['apo']-a['desired'])<1e-5
  ed[str((i,j))]=out
 return dict(i=r['i'],uid=r['UID'],apo=r['apo'],holo=r['holo'],chains=len(set(aa['prot_res_chain'])),zero=z,zero64=z64,ep64=ep64,ref32_vs_64=dd,tests=trials,endpoint=endpoint,worst_edges=ed)
rows=[dict(r) for r in d.execute("select * from eligibility where fm_state='entry_error' order by i")]
assert len(rows)==19
loader=InstanceReferenceData(rows,torch.device('cpu'),cfg,workers=1,cache_entries=1,equivalent_samples={},instance_reference_policies={})
results=[]
try:
 for i,r in enumerate(rows):
  if len(loader.roots)>2:loader.roots.clear()
  results.append(test(r,loader,i));log(i,r['i'],[v['phase']for v in results[-1]['tests']],results[-1]['endpoint']['phase'])
finally:loader._executor.shutdown()
emit('projection.json',dict(**sign(),samples=results,phases=Counter(v['phase']for r in results for v in r['tests']),confirmed=sum(v.get('confirmed',False)for r in results for v in r['tests']),endpoint=Counter(v['endpoint']['phase']for v in results)))
