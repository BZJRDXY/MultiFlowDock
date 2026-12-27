from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
import types,torch
contracts();cfg=engine()
from multiflowdock.dynamic_v2 import state as st
from multiflowdock.dynamic_v2.loss import dynamic_v2_flow_loss
from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
pin=sha(Path(st.__file__))
assert pin=='871fa7423622ec1e9c77840ab458151cbd85f26d3db8c98cb1d91cee71046eb3'
# Copy selected functions into a private globals dict in this separate CPU process.
# Only the reference-distance computation changes. Model, source files and dtypes of all returned tensors are untouched.
def with_ref64(batch, translation, rotation):
 translation,rotation=st._complete_dependent_frame_context(batch,translation,rotation)
 zero=torch.zeros_like(translation,dtype=torch.float64)
 points,_,_=st._frame_constraint_points(batch,zero,zero)
 return st._project_frames(batch,translation,rotation,(points[1]-points[0]).norm(dim=-1),batch["prot_res_frame_input_valid"].bool())
def clone(fn):
 return types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__,fn.__closure__)
env=dict(vars(st),_constrain_independent_frames=with_ref64)
def isolated(fn):
 f=clone(fn);f.__kwdefaults__=fn.__kwdefaults__;return f
build=isolated(st.build_fm_training_state)
step=isolated(st.integrate_state)
def test(r,x,y,s,t,patched):
 g=torch.Generator(device='cpu').manual_seed(int(r['payload'][:15],16))
 phase='training_state'
 try:
  q,u=(build if patched else st.build_fm_training_state)(x,y,s,generator=g,time=t,**MJ['policy'])
  phase='loss'
  loss,terms=dynamic_v2_flow_loss(u,u,y,inputs=x,state=q)
  assert float(loss)==0. and all(float(v)==0 for v in terms.values())
  phase='extra'
  z=(step if patched else st.integrate_state)(x,q,u,1-q.t)
  assert all(torch.isfinite(k).all() for k in (q.lig_atom_pos,q.prot_atom_pos,z.lig_atom_pos,z.prot_atom_pos))
  def err(q):
   pairs=st._frame_constraint_atom_pairs(x);a,b=pairs
   p=x['prot_atom_pos_apo'].double()
   # Check the exact reference-distance definition on constrained frames, and physical atom residual separately.
   loc=st._frame_constraint_points(x,q.prot_frame_translation.double(),q.prot_frame_rotation.double())[0]
   xatom=q.prot_atom_pos.double();base=(p[a]-p[b]).norm(dim=1)
   return float(((loc[1]-loc[0]).norm(dim=-1)-base).abs().max()),float(((xatom[b]-xatom[a]).norm(dim=1)-base).abs().max())
  return dict(phase='ok',t=float(q.t),errors=[err(q),err(z)],dtype=str(q.prot_atom_pos.dtype)),(q,u,z)
 except Exception as e:return dict(phase=phase,msg=str(e)[:220]),None
@torch.no_grad()
def main():
 fails=[dict(r)for r in d.execute("select *from eligibility where fm_state='entry_error'order by i")]
 controls=[];taken=set()
 for a in fails:
  r=next(z for z in d.execute("select *from eligibility where root=? and fm_state='direct'and payload<>? order by abs(nr-?),i limit 40",(a['root'],a['payload'],a['nr'])) if z['i'] not in taken)
  controls.append(dict(r));taken.add(r['i'])
 rows=fails+controls;out=[];stats=Counter();maxerr=defaultdict(float)
 loader=InstanceReferenceData(rows,torch.device('cpu'),cfg,workers=1,cache_entries=1,equivalent_samples={},instance_reference_policies={})
 try:
  for n,r in enumerate(rows):
   safe()
   if len(loader.roots)>2:loader.roots.clear()
   _,x,y=loader.loss_inputs(n);s=st.build_true_pocket_training_mask(x,y)
   kind='issue' if n<len(fails) else 'neighbor'
   result=dict(i=r['i'],kind=kind,tests=[])
   for t in ([None,0.,.025,.5,.9,.95]if n<len(fails)else [None,0.]):
    v,new=test(r,x,y,s,t,True)
    if n>=len(fails):
     old,baseline=test(r,x,y,s,t,False)
     if baseline and new:
      diff={}
      for k,(q1,q2)in enumerate(zip(new,baseline)):
       for name,f in vars(q1).items():
        if torch.is_tensor(f):
         refv=getattr(q2,name);assert refv.dtype==f.dtype
         if not f.numel():continue
         de=float((f.double()-refv.double()).abs().max())
         if de:diff[str(k)+'_'+name]=de
      for key,val in diff.items():maxerr[key]=max(maxerr[key],val)
      v['max_delta']=diff
     v['previous']=old
     stats['old_'+old['phase']]+=1
    v['request']=t;result['tests'].append(v);stats[kind+'_'+v['phase']]+=1
   out.append(result);log(n,r['i'],stats)
 finally:loader._executor.shutdown()
 assert sha(Path(st.__file__))==pin and not torch.cuda.is_initialized()
 emit('ref64.json',dict(**sign(),source=pin,cases=out,stats=stats,control_max_delta=maxerr,protocol='diagnostic only; reference lengths fp64; tolerance unchanged'))
if __name__=='__main__':main()
