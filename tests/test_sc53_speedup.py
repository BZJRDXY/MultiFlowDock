import importlib.util
from pathlib import Path
import sys
import torch
import pytest
from multiflowdock.models.static_sc53 import propose_sites,rank_sites,SitePrediction
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk


def reference_module():
    path=Path('/data/fast2/users/wuzheyu/projects/MultiFlowDock_sc53_run_20261112_gpu2/multiflowdock/models/static_sc53.py')
    if not path.exists():pytest.skip('Frozen pre-speedup source is on Pro')
    name='multiflowdock.models._sc53_speed_reference'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def test_proposal_hashgrid_preserves_order_centers_masks_sources():
    old=reference_module()
    torch.manual_seed(4)
    pos=torch.randn(120,3)*20
    pos[3]=pos[0];pos[4]=pos[0]+torch.tensor([.5e-6,0,0])
    route=torch.randn(120);center=torch.randn(120);seed=torch.randn(9,3)
    broad=torch.arange(120)<30
    a=old.propose_sites(pos,route,center,seed,broad)
    b=propose_sites(pos,route,center,seed,broad)
    assert len(a)==len(b)
    for x,y in zip(a,b):
        assert torch.equal(x.center,y.center) and torch.equal(x.initial_support,y.initial_support)
        assert x.sources==y.sources and x.scale==y.scale


def test_batched_ranking_preserves_scores_ties_and_deduplication():
    from types import SimpleNamespace
    old=reference_module();torch.manual_seed(7)
    predictions=[]
    for i in range(50):
        role=torch.rand(90)>.5;context=role|(torch.rand(90)>.5)
        predictions.append(SimpleNamespace(valid=bool(role.any()),role_mask=role,context_mask=context,
            center=torch.randn(3),score=torch.randn(())))
    predictions[1].role_mask=predictions[0].role_mask.clone()
    predictions[1].context_mask=predictions[0].context_mask.clone()
    predictions[1].center=predictions[0].center+torch.tensor([2.,0,0])
    assert old.rank_sites(predictions)==rank_sites(predictions)


@pytest.mark.parametrize('mode',['max','topk_mean','normalized_logsumexp','normalized_noisy_or'])
def test_batched_pool_values_and_gradients_match_legacy(mode):
    m=object.__new__(StaticApoLigandPriorTrunk);torch.nn.Module.__init__(m)
    m.pocket_pooling=mode;m.pocket_pool_topm=4
    torch.manual_seed(12)
    x=torch.rand(7*29,requires_grad=True);y=x.detach().clone().requires_grad_()
    ids=torch.randperm(37)[:29];ri=ids.repeat(7);route=torch.randn(37)
    a=m._pool_pair_proximity_to_residues(x,ri,route)
    b=m._pool_pair_proximity_to_residues(y,ri,route,groups=[(7,ids)])
    assert torch.equal(a[2],b[2])
    assert torch.allclose(a[0],b[0],atol=3e-6,rtol=1e-6)
    a[0].sum().backward();b[0].sum().backward()
    assert torch.allclose(x.grad,y.grad,atol=3e-5,rtol=3e-6)
