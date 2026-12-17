"""Explicit Pro GPU3 all-multichain FP32 run; no auto-launch on import."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    source=Path(__file__).resolve().parents[1]
    base=Path('/data/exp/users/wuzheyu')
    if args.run.parent!=base/'outputs' or not args.run.name.startswith('trunk_all_multichain20_'):
        raise ValueError('FORMAL_MULTICHAIN_RUN_SCOPE')
    population=base/'datasets/cache/trunk_all_multichain_20261117'
    panel=json.loads((population/'population.json').read_text())
    rows=panel['training']
    if len(rows)!=4246 or len({r['UID'] for r in rows})!=4246:
        raise ValueError('EXPECTED_ALL_4246_MULTICHAIN_UIDS')
    policies=json.loads((population/'policies.json').read_text())
    args.run.mkdir(exist_ok=False)
    recipe=dict(parent=str(base/'outputs/ckpt/trunk/real_dynamic_quality_20261013_150552/trunk_final_stop.pt'),
        panel=str(population/'population.json'),output=str(args.run/'training'),
        epochs=20,warmup_epochs=0,seconds=None,seed=20261117,evaluate_every=5,
        optimizer=dict(membership_lr=1e-4,center_lr=1e-4,shared_lr=1e-4,weight_decay=.01),
        loss=dict(initial_pocket=1,final_pocket=1,center=1,auxiliary=1),
        batch_size=1,grad_accum_steps=1,save_every_updates=None,capacity_profile=False,
        instance_conditioned=True,retained_instance=True,without_center=True,
        instance_reference_policies=policies,equivalent_samples={},
        global_curriculum=dict(min_epochs=2,max_epochs=10,recall=.8,max_fraction=.75,
            required_passes=math.ceil(.8*len(rows))),
        lr_schedule=dict(warmup_updates=2*len(rows),decay_start_updates=10*len(rows)),
        precision='fp32',oom_retry_skip=True,recompute_global_messages=True,
        evaluate_initial=False,data_workers=8,cache_entries=512,cpu_threads=4,
        component_checkpoint_root=str(base/'outputs/ckpt/trunk'/args.run.name))
    recipe_path=args.run/'recipe.json'
    recipe_path.write_text(json.dumps(recipe,indent=2))
    command=[sys.executable,'-u',str(source/'scripts/train_static_dp53.py'),
        '--recipe',str(recipe_path),'--device','gpu3']
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    with (args.run/'launcher.log').open('x') as log:
        child=subprocess.Popen(command,cwd=source,env=env,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True)
    job=dict(pid=child.pid,command=command,run=str(args.run),source=str(source),
        approved_population=4246,natural_epochs=20,precision='fp32',GPU=3,
        oom_policy='fast_then_offload_retry_then_skip_this_exposure_no_permanent_exclusion',
        save_policy='completed_epoch_components_latest_full_state_at_epoch_or_graceful_stop')
    (args.run/'job.json').write_text(json.dumps(job,indent=2))
    print(json.dumps(job),flush=True)


if __name__=='__main__':main()
