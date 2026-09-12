from __future__ import annotations

from typing import Mapping

import torch

from .contracts import DynamicV2State, StaticDynamicContext
from .state import build_inference_state, integrate_state


@torch.no_grad()
def rollout_dynamic_v2(model, batch: Mapping[str, object],
                       pocket_res_mask: torch.Tensor, *, steps: int = 16,
                       static_context: StaticDynamicContext | None = None,
                       generator: torch.Generator | None = None) -> DynamicV2State:
    """Lie-Euler inference from the fixed seed/apo state; no pocket search."""

    if steps <= 0:
        raise ValueError("DYNAMIC_V2_ROLLOUT_STEPS_MUST_BE_POSITIVE")
    state = build_inference_state(batch, pocket_res_mask, generator=generator)
    dt = 1.0 / float(steps)
    was_training = model.training
    model.eval()
    try:
        for _ in range(steps):
            velocity = model(
                batch, state, pocket_res_mask, static_context=static_context
            )
            state = integrate_state(batch, state, velocity, dt)
    finally:
        model.train(was_training)
    return state
