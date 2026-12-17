import copy
import importlib.util
from pathlib import Path
import sys
import pytest
import torch
from multiflowdock.models.static_sc53 import SC53Trunk
from tests.test_static_sc53 import parent_fixture


def test_frozen_B_core_reuse_preserves_outputs_and_center_gradients():
    path=Path('/data/fast2/users/wuzheyu/projects/MultiFlowDock_sc53_run_speed_20261112_gpu2/multiflowdock/models/static_sc53.py')
    if not path.exists():pytest.skip('Pre-repair source is on Pro')
    name='multiflowdock.models._sc53_B_reference'
    spec=importlib.util.spec_from_file_location(name,path)
    old=importlib.util.module_from_spec(spec);sys.modules[name]=old;spec.loader.exec_module(old)
    parent,kwargs=parent_fixture()
    before=old.SC53Trunk.from_parent(parent);after=SC53Trunk.from_parent(parent)
    after.load_state_dict(before.state_dict(),strict=True)
    before.set_phase('B');after.set_phase('B')
    kwargs.update(sc53_chain_index=torch.zeros(12,dtype=torch.long),sc53_peptide_edge_index=kwargs['prot_res_edge_index'])
    a,b=before(**kwargs),after(**kwargs)
    assert len(a.candidates)==len(b.candidates)
    for x,y in zip(a.candidates,b.candidates):
        assert torch.allclose(x.center,y.center,atol=1e-6,rtol=1e-6)
        assert torch.allclose(x.membership_logits,y.membership_logits,atol=1e-6,rtol=1e-6)
    def loss(result):
        return sum(p.score+p.role_probability.mean()+p.center.square().mean() for p in result.candidates)
    loss(a).backward();loss(b).backward()
    for (name,x),(_,y) in zip(before.named_parameters(),after.named_parameters()):
        if x.grad is None:assert y.grad is None,name
        else:assert torch.allclose(x.grad,y.grad,atol=1e-4,rtol=2e-5),name
    assert after.center_head.global_pool.value.weight.grad is not None
