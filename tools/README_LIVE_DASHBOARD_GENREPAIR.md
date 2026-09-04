# CoFlowDock Live Dashboard

The current dashboard entry is:

```text
tools/live_metrics_mega_dashboard.py
```

Canonical monitoring documentation is:

```text
../05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md
```

The dashboard writes active-window outputs:

```text
metrics_timeseries.csv
torsion_active_timeseries.csv
rdkit_active_timeseries.csv
coflow_active_timeseries.csv
summary.txt
health.json
alerts.txt
runtime_events.json
oom_events.csv
sample_exclude_events.csv
dataset_events.csv
dashboard_00_overview.png
dashboard_01_fm_pose.png
dashboard_02_torsion_alive.png
dashboard_03_rdkit_targets.png
dashboard_04_coflow.png
dashboard_05_protein_flex.png
dashboard_06_runtime_health.png
dashboard_07_epoch_summary.png
```

Use active-window plots for sparse objectives. Raw zero-heavy logs are not enough
to judge torsion, weak interaction supervision, or later CoFlow-enabled stages.

Current live command template:

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
OUTDIR=/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stage1_noCoFlow_noCB_interloss_10ep_4gpu0123

"$PYTHON" "$PROJECT/tools/live_metrics_mega_dashboard.py" \
  --outdirs "$OUTDIR" \
  --save-dir "$OUTDIR/dashboard_v2_live" \
  --stage joint \
  --headless \
  --refresh 60 \
  --dpi 150 \
  --smooth-window 7 \
  --health-window 120 \
  --vram-limit-mb 80000 \
  --vram-warn-frac 0.90
```

`dashboard_06_runtime_health.png` is the crash/debug page. It shows skip
counters, VRAM threshold lines, local graph sizes, OOM sample ids, explicit
sample exclusions, health messages, and recent meta logs.

For unattended OOM discovery and resume, use:

```text
../scripts/train_auto_oom_resume.py
```

It writes a continuous `run.log`, appends OOM `batch_ids` to
`auto_oom_blacklist.txt`, and restarts from the newest checkpoint with
`--resume_exact_within_epoch 1`.
