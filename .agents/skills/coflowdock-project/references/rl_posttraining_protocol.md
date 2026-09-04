# RL Post-Training Protocol

RL has not replaced current supervised training unless current code proves
otherwise. The active base training is supervised FM / CoFlow /
ColdBridge/full-DOF flow training. RL is a post-training recognition-controller
plan.

## Paper And Engineering Boundary

It is acceptable to describe RL-guided recognition-path learning as the planned
method stage. Do not claim completed RL experimental results before they exist.

Do not disguise reranking, filtering, heuristic refinement, or supervised
fine-tuning as RL.

## Minimum RL Definition

A real RL implementation must define:

```text
state
action
policy
rollout
reward
credit assignment
validation
```

## Preferred First Implementation

First version:

```text
freeze base CoFlowDock generator
train lightweight recognition controller
control branch scales / modes / stop-refine decisions
do not directly output molecular coordinates
preserve current_geom targets
preserve FM-CoFlow conflict guard
preserve stable-core safety
preserve OOM blacklist / graph-budget safety
```

This makes RL a controller over a pretrained multi-DOF flow, not a replacement
for the molecular generator.

## Reward Directions

Rewards should serve:

- low steric conflict;
- structural continuity;
- gradual interaction formation;
- final docking quality;
- protein-ligand co-evolution consistency;
- ColdBridge path consistency when useful.

Separate:

```text
path-level reward
final-state reward
local physical penalty
interaction formation reward
budget/stop reward
```

## Minimal Implementable Route

1. Build a trajectory bank from frozen supervised checkpoints.
2. Record state summaries, actions/scales, rewards, safety flags, graph sizes,
   OOM/exclusion metadata, and final pose metrics.
3. Train value/advantage estimates offline.
4. Train a KL-regularized lightweight recognition policy/controller.
5. Evaluate closed-loop against no-op/reference controller.
6. Only after stability consider adapter-only fine-tuning.

## Safety Checks

Reject or heavily penalize policies that:

- move ligand away from pocket only to reduce clash;
- create fake contacts by drifting protein globally;
- violate `current_geom`;
- worsen FM-CoFlow conflict metrics;
- destabilize stable-core residues;
- increase OOM/sample exclusion rate.
