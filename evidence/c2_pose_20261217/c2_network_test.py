"""Single real CPU backward through A with full parent and moments. No update."""
import c2_training as t
import time
torch=t.torch
assert not t.os.environ['CUDA_VISIBLE_DEVICES']
begin=time.time()
model,opt=t.parent()
torch.set_num_threads(6)
init=t.signature(model,opt)
def forbidden(*a,**kwargs):raise RuntimeError('updates disabled')
opt.step=forbidden
print('loaded',init)
c=t.row_case(0,None,'cpu',{})
slot=dict(p=0,k=19,f=0.,rng=20261217)
opt.zero_grad(set_to_none=True)
r=t.backward(model,c,slot)
heads=t.rt.gradients(model);rot=t.rotation_stats(model)
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
assert all(g>0 for g in heads.values()) and all(g>0 for g in rot.values())
assert not torch.cuda.is_initialized() and t.signature(model,opt)==init
a=dict(initial=init,final=init,updates=0,result=r,heads=heads,rotation=rot,code=t.sha(t.HERE/'c2_training.py'),seconds=time.time()-begin)
t.frozen(t.OUT/'cpu_backprop.json',a);print('PASSED',a)
