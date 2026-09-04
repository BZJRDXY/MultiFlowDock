from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem

import multiflowdock.chemistry.torsion_v2.conformer as conformer_module
from multiflowdock.chemistry.torsion_v2.conformer import (
    CanonicalConformerProtocol,
    build_canonical_conformer_candidate,
)


def test_nonconverged_finite_refinement_is_accepted_and_recorded(monkeypatch) -> None:
    def finite_nonconverged(work, protocol):
        return "MMFF94s", [(1, 7.5) for _ in work.GetConformers()]

    monkeypatch.setattr(conformer_module, "_optimize_conformers", finite_nonconverged)
    mol = Chem.MolFromSmiles("CCCC")
    result = build_canonical_conformer_candidate(
        mol,
        protocol=CanonicalConformerProtocol(num_confs=2, random_seed=17),
    )
    assert result.success is True
    assert result.optimizer_converged is False
    assert result.selected_optimizer_status == 1
    assert result.energy == pytest.approx(7.5)
    assert np.isfinite(result.xyz).all()


def test_historical_embedding_runs_first_then_no_symmetry_fallback(monkeypatch) -> None:
    original = AllChem.EmbedMultipleConfs
    seen: list[tuple[bool, bool]] = []

    def first_path_fails(mol, numConfs, params):
        seen.append((bool(params.useSymmetryForPruning), bool(params.useRandomCoords)))
        if len(seen) == 1:
            raise RuntimeError("synthetic query-molecule symmetry failure")
        return original(mol, numConfs=numConfs, params=params)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", first_path_fails)
    result = build_canonical_conformer_candidate(
        Chem.MolFromSmiles("CCCO"),
        protocol=CanonicalConformerProtocol(num_confs=2, random_seed=19),
    )
    assert result.success is True
    assert seen[:2] == [(True, False), (False, False)]
    assert result.embedding_strategy == "ETKDGv3_NO_SYMMETRY_PRUNING"


def test_strict_convergence_remains_available_as_explicit_policy(monkeypatch) -> None:
    def finite_nonconverged(work, protocol):
        return "MMFF94s", [(1, 4.0) for _ in work.GetConformers()]

    monkeypatch.setattr(conformer_module, "_optimize_conformers", finite_nonconverged)
    result = build_canonical_conformer_candidate(
        Chem.MolFromSmiles("CCCC"),
        protocol=CanonicalConformerProtocol(
            num_confs=2,
            random_seed=23,
            require_optimizer_convergence=True,
        ),
    )
    assert result.success is False
    assert result.failure_code == "NO_CONVERGED_FORCE_FIELD_CONFORMER"

