# 06 PT/Cache Production, Repair, And Validation Commands

Last updated: 2026-09-07

## 2026-09-07 selected full PT V2 accepted

The user-reported final server summaries establish completion of both durable
production roots:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2
  10,339 / 10,339; scientific audit PASS

/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902/pt_v2
  24,486 / 24,486; scientific audit PASS
```

Both acceptance summaries record complete training-view and INPUT_ONLY loads,
zero INPUT_ONLY target opens, and strict collate under
`strict-collate-scientific-fused-v1`. Total accepted rows are 34,825. The build
processes exited normally from the perspective of the final status check. Keep
each root's `production_manifest.jsonl`, `pt_v2/` and `execution/` together in
its durable dataset workspace. Do not move formal dependencies to `outputs/`
and do not rerun publication/acceptance without a proven contract defect.

This is server-output evidence supplied by the user, not a desktop re-open of
the payloads. PT construction is no longer the current project milestone.

Accounting caveat: earlier planning recorded 34,881 frozen candidates, 56 more
than the accepted 34,825. Resolve this only by comparing the durable production
manifests and exclusion/provenance ledgers; do not rebuild, mutate or republish
either PASS root merely to explain the difference. Formal Dynamic training must
record the exact 34,825-row roots it actually consumes unless reconciliation
shows a concrete selection error.

## Data V2 executable boundary

### 2026-09-04 accelerated selected full production (current command)

This is execution-only: the existing `build_pt_v2_sample`, strict loaders,
scientific audit, frozen manifests and semantic protocols remain authoritative.
`--workers` alone historically controlled AIDocking, NOT PT parallelism.
The PT path now accepts repeated `--pt-worker-device`,
`--pt-workers-per-device`, `--pt-sample-timeout-sec`,
`--pt-max-tasks-per-worker`, and `--pt-verify-workers`.
Omitting PT worker devices retains serial sample execution.

Server launcher: `scripts/run_pt_v2_full_parallel.py`. APObind uses physical
GPUs 0,1; Apo2Mol uses 2,3. Default two persistent workers per GPU means eight
sample workers and eight ESM copies, not 48 GPU model replicas. BLAS/OpenMP/
Torch CPU threads per worker are one; combined final acceptance uses 12 workers
per dataset (24 total when overlapping). It checks four GPUs
with >=60,000 MiB free each, the recorded ESM hash and both frozen manifest
hashes/counts. ESM defaults, precision, per-sequence chunking, conformer search,
reachability optimization, target masks and atom order do not change.

Before a root's first full build, the launcher executes eight fixed spread-out rows
serially and in parallel and strictly verifies both roots. The execution gate
independently verifies raw sample/artifact hashes, then compares exact views.
The only normalized payload values are
`torsion_v2_reachability.symmetry.{rigid,target_theta_replay,optimized}.elapsed_ms`
inside `target/target_graph.pt`. They must exist and be finite nonnegative
numbers; only the comparison copy sets them to zero. Every tensor, label,
index, RMSD, protocol, other metadata field and other artifact remains exact.
Derived target-artifact/sample/root digest differences are represented by
comparison-only identities, never written back to PT. Both raw root manifests
and hashes remain in durable evidence. No epsilon/allclose or generic key filter.
Mismatch stops, preserving `comparison.json`; it must not be waived as drift.
This fixes the 2026-09-04 APObind gate's proven timing-only false failure.
This is an execution-equivalence gate, not a new scientific mixed-smoke study.
Its selection and result are embedded in the durable execution evidence.
Gate payloads alone go under disposable `outputs/pt_v2_parallel_equivalence_*`.

Execution deduplication (2026-09-04): `--pt-scientific-output` makes the normal
builder/verify entry perform one combined acceptance, instead of a strict pass
followed by a second scientific command. One training-view load supplies the
unchanged strict validator, batch-of-four collate checks and scientific replay;
one independent INPUT_ONLY load still checks target isolation. This reduces
the former four loader calls per sample to two. Work is bounded to at most
four loaded training samples per active audit worker; original sample order,
scientific metrics and failure conditions are retained. Audit result metadata
records `strict-collate-scientific-fused-v1`. Ordinary callers that omit the new
option retain standalone strict verification. No skip-verification switch.

Interrupted unpublished roots reuse a completed `parallel_equivalence.json`
only when its sealed hash, PASS status, paired comparison hashes, raw-root
hash records, sample count,
source-root hash, production selection, executable code-tree hash, installed
package/runtime/GPU fingerprint, numerical environment and worker settings
match. Evidence is copied into the new durable attempt; incomplete, altered,
old-format or mismatched evidence triggers a fresh small gate. PT payloads and
final acceptance are never trusted solely because an old log said PASS.

After synchronization, run in a persistent server terminal:

```bash
bash <<'BASH'
set -euo pipefail
trap 'rc=$?; echo "[FAILED] line=$LINENO rc=$rc"; exit "$rc"' ERR
BASE=/home/dataset-local/data_local/wuzheyu
PYTHON=$BASE/envs/docking/bin/python
cd /home
cd "$BASE/projects/MultiFlowDock"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
echo "[START] PT V2 selected full build: 4 GPUs, 8 persistent workers"
"$PYTHON" scripts/run_pt_v2_full_parallel.py --workers-per-device 2 --gate-samples 8
BASH
```

Full outputs stay in the two existing
`datasets/cache/CoFlowDock_{APObind_v3,Apo2Mol}_PT_V2_manifest5_fullflex_20260902`
workspaces: payloads under `pt_v2/`, timestamped logs/provenance/equivalence and
scientific audits under `execution/parallel_<timestamp>/`. Nothing full-data
depends on outputs. Final success is
`[BOTH_FULL_PT_BUILD_VERIFY_SCIENTIFIC_PASS] expected_total=34881`.
Full command logs are `build_and_combined_verify.log` (or
`combined_verify_existing.log`); scientific reports remain in `scientific_audit/`.
Progress prints every 20 seconds in the launcher / 30 seconds in the supervisor.

Ctrl+C/SIGTERM stops child process groups; completed sample publications are
preserved. Relaunching uses the same fixed manifests and `--recover-incomplete`;
matching completed samples may be reused, prior failure reports are archived,
and published roots are verified instead of overwritten. Unknown full-data
failures stop completion/promotion, never silently remove rows from selection.
Resource rollback: `--workers-per-device 1` uses four resident ESM workers;
the original serial builder remains available. Do not delete a failed root to
retry. Checkpoint, optimizer/scaler and PT schema compatibility are unchanged;
no rebuild is required solely for this execution change.

Validation: local changed-file compile and stdlib spawn/process contracts PASS.
Deduplication orchestration tests also PASS: exactly one training + one input
load, target-leak and all collate-pointer failures rejected, tail-batch/order/
evidence hashes preserved, and stale/tampered equivalence evidence rejected.
These local tests execute the actual orchestration AST with mocked scientific
dependencies, not real Torch geometry. The launcher runs the same tests through
real module imports with `--require-runtime`; existing scientific regressions
also compare old `_audit_one` and loaded-sample replay results.
The available local Python lacks Torch/pytest, so builder/strict-loader/CUDA
runtime verification is required automatically on the server. Prior 203-test
semantic results below predate this execution patch. No measured speedup or
completion-time guarantee is claimed before the server gate/full throughput.

### 2026-09-02 pre-production semantic repair (current gate)

The FM and TPFlowGRPO readiness reviews confirmed that the existing PT base
assets should be hardened, not replaced. The owner approved three producer
repairs before full publication. Current executable semantics:

| Item | Authority and persisted contract |
|---|---|
| Protein bonds | `chemistry/protein_bonds.py`: shared standard residue templates, sequence/TER-aware C-N <=1.95 A, retained-atom identity-symmetry CONECT/LINK/SSBOND, CYS SG/no-HG nearest unpaired <3 A disulfide inference. No generic proximity fallback. |
| Bond representation | `prot_atom_bond_index` [2,E] contains unique undirected, sorted atom-index pairs. New `prot_atom_bond_protocol` and `prot_atom_bond_source` [E] bind their provenance. Order/aromatic hints are retained only on admitted edges; they are not force-field parameterization. |
| Frame/chi safety | Action masks are built after corrected connectivity. Genuine disulfides/crosslinks still disable the established unsafe actions. Apo atom/residue order, coordinates and target mapping stay unchanged. |
| ARG chi4 | Canonical CG-CD-NE-CZ period is 2*pi. Terminal NH1/NH2 exchange is not pi-periodicity of this quad. ASP2, GLU3, PHE2, TYR2 remain pi-periodic. Endpoint deltas and validators use the same table. |
| Ligand target validity | `target_lig_torsion_valid = torsion_v2_action_valid_mask & seed_geometry_valid_mask & target_geometry_valid_mask`. Both geometric masks are recomputed from stored coordinates and checked against reachability. Invalid angular targets are zero with mask=0, not fabricated valid zeros. |
| Ligand endpoint meaning | `target_lig_torsion_semantics=MEASURED_HOLO_MINUS_SEED_NOT_OPTIMIZED_PROJECTION`; raw measured delta is not the optimized reachability delta. Original nested reachability/projection diagnostics remain available. New Dynamic must explicitly choose a consistent endpoint; it must not mix the two silently. |

Protocol identities now written into payloads/build provenance:

```text
prot_atom_bond_protocol:
  coflowdock-protein-bonds-v1-template-explicit-apo
protein_geometry_input:
  coflowdock-protein-geometry-input-v5-covalent-authority-arg-chi4
protein_endpoint_target:
  coflowdock-protein-endpoint-target-v3-arg-chi4-period
ligand_torsion_target:
  coflowdock-ligand-torsion-target-v2-geometry-valid
```

The last three are in both sample/root protocol bundles and therefore change
build UIDs. Outer manifest-5 schema stays unchanged. Loader INPUT_ONLY remains
target-isolated; training views validate target masks/semantics before merging.
Old-semantic V2 payloads fail the new validator/reuse check and cannot be
relabelled by only editing metadata. Existing roots remain immutable: inspect
any already-built server PT before deciding a derived rebuild/migration; never
silently overwrite or relax validation. Selection manifests do not depend on
these geometry conventions and remain frozen (34,881 candidates, not yet a
verified publication count). No PT V1 behavior, seed protocol, ESM, Trunk weights,
model state dict, optimizer/scaler, Dynamic or RL architecture was changed.

Local verification uses isolated Python 3.12, RDKit 2025.09.4, torch 2.6 CPU:
the maintained executable schema contract passes covalent-authority checks,
ARG pi-motion coordinate replay, ligand masks, native packed-collate and
small-Trunk forward/loss/backward (no update). Focused semantic regressions:
26 passed. Final full `tests/data_v2`: **203 passed, 3 skipped** (15.26 s).
Skips: missing optional gemmi, Windows symlink privilege, Linux-only fork test.
Changed-file compilation and the standalone contract both PASS. During local
verification there was a Windows torch DLL access violation in collection and
one queued subprocess exit 3221225477; the latter preflight test passed on
the final unchanged-code rerun. Torch was preloaded before pytest; intermittent
Windows worker-start instability is recorded, not silently counted as a pass.
These results are not server/CUDA evidence and no server installation changed.

After syncing, the minimal executable check does not require pytest:

```bash
bash <<'BASH'
set -euo pipefail
trap 'rc=$?; echo "[FAILED] line=$LINENO rc=$rc"; exit "$rc"' ERR
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
echo "[CHECK_PROJECT] $PROJECT"
[[ -d "$PROJECT" ]] || { echo "[MISSING_PROJECT]"; exit 1; }
[[ -x "$PYTHON" ]] || { echo "[MISSING_PYTHON] $PYTHON"; exit 1; }
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
"$PYTHON" -m py_compile multiflowdock/chemistry/protein_bonds.py multiflowdock/data_v2/pt_schema_v2.py multiflowdock/data_v2/pt_builder.py multiflowdock/data_v2/loader.py
"$PYTHON" scripts/check_pt_v2_schema_v5_contract.py
echo "[PT_SEMANTIC_REPAIR_CONTRACT_PASS]"
BASH
```

Server status on 2026-09-04: **SERVER_CONTRACT_PASS**. The uploaded log was
opened locally and has SHA256
`e7f3a2768710827fa4c267ecbb954c423d87b0c5c86cc9de1130cda265db3b9d`;
compile and all nine checks passed, ending in
`PT_SEMANTIC_REPAIR_CONTRACT_PASS`. Server path:
`/home/dataset-local/data_local/wuzheyu/outputs/pt_v2_semantic_contract_20260904_093956_309912.log`.
This remains a maintained CPU fixture/small-Trunk check without optimizer
updates.

The subsequent real-data gate is **SERVER_REAL16_PASS**. Archive
`pt_v2_semantic_real16_20260904_094551_309926_evidence.tar.gz`, SHA256
`66bbac4303907d68d31f49f690ff48f3c8fa3d914e96a29d976eefd9a6aea2b1`,
passed its sidecar hash; both internal scientific evidence hash trees are clean;
and all seven recorded source hashes equal the current project files. APObind
and Apo2Mol each selected, published, strictly loaded and scientifically
replayed 8/8 samples with no contract failures. Both root manifests bind:

```text
ligand_torsion_target = coflowdock-ligand-torsion-target-v2-geometry-valid
protein_endpoint_target = coflowdock-protein-endpoint-target-v3-arg-chi4-period
protein_geometry_input = coflowdock-protein-geometry-input-v5-covalent-authority-arg-chi4
```

Across real16, protein chi coordinate oracle error is at most 4.13e-7 rad.
The three `HIGH_REACHABLE_RMSD` observations are the known 1a7x and two 1a4h
instances; they are diagnostic reachability tails and did not violate build,
mapping, topology, chirality or replay contracts. Four root0 RDKit `df_init`
diagnostics were handled by the bounded seed fallback and produced valid,
strictly loadable samples; they are not hidden publication failures.

Sampling limitation: real16 was not selected by explicit ARG-chi4,
crosslink/disulfide and invalid-ligand-torsion feature counters. It therefore
does not measure those category prevalences. The executable contracts prove
their semantics; the full-root audit must report their real distribution.
This limitation does not require another mixed build. Proceed with the two
already-frozen production manifests, then strict-verify and scientifically
audit both full roots. Full PT evidence/manifests must stay in `datasets/cache`;
bounded scratch checks may use timestamped `outputs`.

External basis: standard residue bonds and CYS-specific disulfide inference
reuse the approach in [OpenMM topology](https://github.com/openmm/openmm/blob/master/wrappers/python/openmm/app/topology.py);
LINK/SSBOND identity/symmetry follows [wwPDB records](https://www.wwpdb.org/documentation/file-format-content/format33/sect6.html);
canonical chi pi-periodicity follows the [AlphaFold residue table](https://github.com/google-deepmind/alphafold/blob/main/alphafold/common/residue_constants.py).
This is an adaptation to the existing apo atom/index contract, not a new force
field, chemistry research branch or guarantee of ready-made RL rewards.
Future FF preparation/protonation and reward-specific auxiliary assets remain
optional derived views; runtime state, noise, pocket edges, action/log-prob and
reward are not baked into the immutable PT core.

### Frozen selection: full PT construction after the corrective gate

Production selection is now frozen according to the user-supplied server
terminal transcript. Both per-root verifiers reported PASS and both manifest
SHA256 checks reported OK. The transcript was inspected locally; the actual
server files have not been independently rehashed in this workspace.

| Dataset | Admitted build candidates | Excluded | Source total |
|---|---:|---:|---:|
| APObind | 10,358 | 156 | 10,514 |
| Apo2Mol | 24,523 | 67 | 24,590 |
| Total | 34,881 | 223 | 35,104 |

Durable production workspace roots:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902
```

Recorded server-reported hashes:

```text
APObind production_manifest.jsonl
038650964c0f2b63a52d2ff66801cbabe59fb2873d7a5a235d417404f62c8e64
APObind exclusion_ledger.jsonl
7a80bc08c0a09384650861e83c60e5b3ec206235e1e564a38d0c4023c1993603
APObind AIDocking root_manifest.json
31d143f9ebb2385c00c02e2a771a76308112302b147a902bd349ac7649f81006
APObind AIDocking root_build_uid
build:sha256:41201e599d6e54b5ec12aa2b81b424c8ae0ca08a8151e52ce8e5f503b29142d5

Apo2Mol production_manifest.jsonl
42890b7ceaa167a9cc0ce0bedd84d8d1de5560c6240300fa6b072e85372c41ea
Apo2Mol exclusion_ledger.jsonl
2d724de06a923f1fed04852f1bf15163a8e7dd470aa06eb9fc117dd6d1767985
Apo2Mol AIDocking root_manifest.json
efe2df400143e9ce4d983d6a68e3ecd3512af86d0c638b38ab6c607d30a4eb04
Apo2Mol AIDocking root_build_uid
build:sha256:edc4487b6aacc0b932b21e7f5a1fbc497f5ace6784571a42eb5c17d20a64ef08
```

Do not rerun the freeze command below or replace its outputs. After the current
corrective gate above, build the
two selected full PT payloads under each root's `pt_v2/`, verify them strictly,
and run the full read-only scientific audit. This step did not create PT, seed
or ESM payloads; 34,881 remains a build-candidate count until publication.

### Completed selection gate and reproducibility command (do not rerun)

Positive64/negative64, corrected scientific64 and real frozen-Trunk64 now pass.
The historical closing evidence (before the semantic repair above) is `pt_v2_scientific_continue_20260902_182427_308649`,
archive SHA256
`fcf01381a5faff4fa77a66b94ec9118585453356b2325aab75dc2a026cd71871`.
It used exact native V2 endpoints, canonical seeds, nonempty Sparse/Z_lr and
finite nonzero loss/backward without optimizer update. The same-root scientific
reports, root manifests and checkpoint identity are hash-bound. Do not rebuild
the mixed PT, seed or ESM, and do not rerun negatives, geometry or Trunk64.

The completed operation froze separate root-bound production manifests. The
V7 34,885-row positive pool already excludes all 219 current
generator-profile blockers; the freeze removed the four additional explicit
unsupported seed-chemistry cases. Those manifests and
their exclusion/provenance records must be created and retained inside their
eventual formal cache roots under `/datasets/cache`; a path under `/outputs`
cannot be either their publication location or a durable dependency. `/outputs`
is reserved for bounded tests/audits/training runs and the protected
`outputs/ckpt` hierarchy. Only after this manifest freeze should the two formal
build commands later in this document run. Do not substitute an unbounded
`--limit 0` build without the reviewed fixed manifests.

The formal freezer is `tools/freeze_pt_v2_production_manifests.py`. It is a
selection-only operation: it does not generate seeds/ESM, build PT, modify
AIDocking, or run Dynamic. The following records the completed command; its
existing outputs are protected and it must not be rerun now:

```bash
bash <<'BASH'
set -euo pipefail
trap 'rc=$?; echo "[FAILED] line=$LINENO rc=$rc，请保留输出，不要启动全量构建"; exit "$rc"' ERR

BASE=/home/dataset-local/data_local/wuzheyu
PROJECT=$BASE/projects/MultiFlowDock
PYTHON=$BASE/envs/docking/bin/python
V7=$BASE/outputs/pt_v2_preflight_v7_full35104_20260812_120857

APOBIND=$BASE/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841/aidocking_v2
APO2MOL=$BASE/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105/aidocking_v2

OUT_APOBIND=$BASE/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902
OUT_APO2MOL=$BASE/datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902

echo "========== FREEZE PREFLIGHT =========="
test -x "$PYTHON"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

for file in summary.json sample_audit.jsonl root_verification.json evidence_hashes.json; do
  if [[ ! -f "$V7/$file" ]]; then
    echo "[MISSING_V7_EVIDENCE] $V7/$file"
    exit 1
  fi
  echo "[PASS_FILE] $V7/$file"
done
test -f "$APOBIND/root_manifest.json"
test -f "$APO2MOL/root_manifest.json"
test ! -e "$OUT_APOBIND"
test ! -e "$OUT_APO2MOL"

"$PYTHON" -m py_compile \
  multiflowdock/data_v2/publication_paths.py \
  multiflowdock/data_v2/pt_production_selection.py \
  tools/freeze_pt_v2_production_manifests.py \
  scripts/build_coflowdock_data_v2.py
echo "[COMPILE_PASS]"

echo "========== FREEZE TWO MANIFESTS =========="
"$PYTHON" tools/freeze_pt_v2_production_manifests.py \
  --v7-evidence-dir "$V7" \
  --aidocking-root "$APOBIND" \
  --aidocking-root "$APO2MOL" \
  --output-root "$OUT_APOBIND" \
  --output-root "$OUT_APO2MOL"

for root in "$OUT_APOBIND" "$OUT_APO2MOL"; do
  test -f "$root/production_manifest.jsonl"
  test -f "$root/production_manifest.sha256"
  test -f "$root/exclusion_ledger.jsonl"
  test -f "$root/production_manifest_provenance.json"
  (cd "$root" && sha256sum -c production_manifest.sha256)
done

echo "[PT_V2_PRODUCTION_MANIFEST_FREEZE_COMPLETE]"
echo "[APOBIND_ROOT] $OUT_APOBIND"
echo "[APO2MOL_ROOT] $OUT_APO2MOL"
BASH
```

The command must print global counts `total=35104`, `admitted=34881`,
`lightweight_blockers=219`, `seed_unsupported=4`, `excluded=223` and PASS for
both roots. Per-root counts are evidence to record, not values to guess. If any
check fails, preserve the terminal output and do not start a full PT build.
The CLI pins the recorded V7 content tree
`c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662`.
34,881 is the frozen build-candidate count, not a guarantee that every unseen
full-data sample will build successfully. Any subsequent build failure must be
reported; never silently shrink the manifest to the successful subset.

The following command is retained only for reproducible rerun if roots/code/
checkpoint change; it is not the current next action:

After syncing the project, run:

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
MFD_SCIENTIFIC_REUSE_RUN=/home/dataset-local/data_local/wuzheyu/outputs/pt_v2_scientific_continue_20260902_165850_308581 \
bash scripts/run_pt_v2_scientific_continue.sh
```

This thin continuation reuses the existing official audit tools, verifies the
previous positive-root hashes and frozen E2 checkpoint hash, verifies the prior
scientific output hashes/contract/PASS/counts against identical roots, copies
those reports with explicit reuse provenance, and runs GPU0 Trunk
forward/loss/backward with NO update. Without `MFD_SCIENTIFIC_REUSE_RUN`, the
historical default still runs scientific audits (12+12 CPU workers) first.
`MFD_AUDIT_GPU` selects another physical GPU if needed. All new files go into a
fresh timestamped `/outputs/pt_v2_scientific_continue_*` directory. A tar.gz and
SHA256 are emitted even on audit failure; upload these two files. It preserves
the old selection/negative evidence explicitly as prior evidence, not a new run.

Protein angle convention at the audit boundary: with the current canonical
`pt_schema_v2._dihedral_rad`, positive right-handed rotation about quad[1]->quad[2]
decreases the measured angle. The stored target is wrapped `(chi_holo-chi_apo)`;
thus `apply_protein_chi_delta` must receive `-target_chi_delta_rad` for this PT
oracle. Stored labels and the shared legacy rotation helper are NOT changed.
Do not apply this sign globally to ligand torsion or old Dynamic. New Dynamic
must later validate its own state/velocity/integrator convention end-to-end.
Audit v3 also measures dihedrals from final coordinates and checks periodic
closure; the old arithmetic-only check could not detect the error. Coordinate
RMSD remains a distribution diagnostic, not a requirement that rigid frames
plus chi perfectly reproduce non-rigid holo geometry.

Old checkpoints remain loadable; no shape-safe load, optimizer/scaler reset or
PT rebuild is required. The native endpoint bridge changes only loss-side
compatibility of verified V2 targets, never model forward or persisted labels.
Rollback restores the old V2 supervision failure; V1 behavior remains unchanged.
Historical evidence stays intact, but old wrong-sign RMSDs are not quality
evidence. Full PT still requires the remaining server compatibility result and
root-bound production selection, not a claim based on local synthetic tests.

The project now has one opt-in entry point for:

```text
RAW -> AIDocking V2 -> PT V2 -> strict loader verification
```

It is `scripts/build_coflowdock_data_v2.py`. It never overwrites a published
sample, never modifies legacy PT, publishes each manifest last, and publishes a
root manifest only after every selected sample succeeds. A failed build leaves
`build_report.json` and resumable per-sample artifacts but no valid root
manifest.

### Current formal upstream roots and PT-only mainline

Full AIDocking V2 publication is complete for the two current datasets:

```text
APObind  = /home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841
Apo2Mol  = /home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105
```

These workspaces are immutable upstream assets. PT construction must read only
their published `aidocking_v2/root_manifest.json` and sample artifacts. It must
not rediscover RAW, redownload entry mmCIF/CCD, rerun authority recovery, or
rebuild AIDocking. Earlier sections that describe those operations are retained
as provenance/history, not as the current PT launch path.

The current PT mainline is:

```text
use the frozen V7 AIDocking root evidence
-> execute the manifest-5 strict schema contract
-> one mixed128 build/control smoke + four unsupported-seed evidence rows
-> publish one separate full PT V2 cache root per dataset under datasets/cache
-> strict root/loader verification
-> one full read-only scientific audit
```

Do not start the full PT commands until the manifest-5 mixed evidence recorded
in `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` passes review.

Pre-smoke review repairs (2026-09-02) are locally tested: the schema executable
passes, and data_v2 has 126 passes / 0 failures / 2 Windows platform skips.
The seed adapter validates canonical coordinates, finite energy, optimizer
status and provenance before setting legacy validity; force-field convergence
is diagnostic rather than an ordinary-organic hard gate. The strict loader checks mapping
permutations, both inverse closures and mapping-UID content. Chi replay follows
`prot_chi_period_rad`, not an unconditional 2*pi period. Existing manifest-5
fields, tensor spaces, model state-dicts and frozen roots have not changed.
Only valid already-built samples may be reused; stricter rejection is not
permission to silently repair old caches or overwrite an audit run.

The ligand target SDF is never a second chemistry authority. Manifest-6 has
already verified its ordered non-stereo chemistry and physical order against
`ligand_identity.sdf`; PT must use the shared admitted-pair reader and move only
target XYZ through `ligand_canonical_heavy_to_artifact_atom`. Independent target
canonicalization, substructure rematching and UID relaxation are prohibited.

The protein endpoint repeats `protein_residue_order_uid` and
`protein_atom_order_uid` solely to bind its labels to the apo input spaces.
The loader requires exact nonempty string equality and retains INPUT ownership
of these two keys in the disjoint merged view. No other target/input collisions
are allowed. This loader-only repair does not require rebuilding published PT;
verify existing positive roots read-only first. The mandatory schema executable
tests the real endpoint merge and its fail-closed cases before the mixed build.

Subsequent producer repair (protein geometry v4): raw residue names must come
from the existing apo PDB residue parser, not canonical `prot_atom_resname`.
The producer checks residue order/identity closure, retains canonical/raw names
separately and derives modification flags consistently with the residue graph.
This corrects modified-residue chi action/loss masks without changing their
policy. INPUT collisions are now checked before sample publication with the
same loader helper. Unlike the preceding loader-only repair, v4 requires a fresh
mixed PT output root/build UID; do not admit or overwrite affected v3 artifacts.

The later negative-control stop on `5hlm` is failure precedence: embedding failed
before its known insufficient mapping could be tested. PT generator admission
now runs the existing mapper and unchanged 0.80 / 20 common-residue / injectivity
gate before seed/ESM. Final target QC still enforces the same gate; arbitrary
seed errors do not satisfy a negative mapping test. No successful artifact,
seed protocol, mapping policy, schema or model changes with this reordering.

To continue from already-built v4 positive64 without rebuilding seed/ESM, use
the same mixed script with a NEW `MFD_RUN` and
`MFD_REUSE_POSITIVE_RUN=<old-mixed-run>`. The helper
`scripts/verify_pt_v2_mixed_positive_reuse.py` checks matching selection hashes,
source UIDs, current producer protocols, checkpoint/ESM hashes and both strict
training/input-only loaders before the script read-links those positive roots.
It still rebuilds negative controls into new directories, checks expected reasons,
and runs the remaining scientific and Trunk audits. Do not delete the source
run while its linked samples are needed. `positive_reuse.json` records original
producer code evidence and previous negative reports separately from current
audit code; original PTs and failure evidence are never overwritten. This is
audit continuation, not full-cache publication or an exact training resume.
The mandatory preflight exercises ordinary SER and modified SEP through both
input producers, shared-field merging and endpoint chi-loss construction.

The mixed runner packages `source_code_hashes.json` and explicitly labels
success as execution PASS. Full PT still requires (1) review of oracle RMSD and
peptide continuity distributions, (2) matched frozen-Trunk V1/V2 quality evidence
on the real per-dataset cache intersection, with raw/all-atom -> heavy rebind
stratified from unchanged-count cases, and (3) a settled ligand rigid R/t target
decomposition and production source-snapshot/build-UID binding. The current
forward/loss/backward tool reports `v1_v2_matched_quality_comparison=NOT_RUN`;
it must not be cited as that comparison. Do not force V7 positive IDs absent
from historical V1 into the matched comparison or rerun the V1 inventory.

The V7 full lightweight preflight is now complete and frozen. It audited both
formal roots (35,104 samples) with 24 workers, 35,104 passes, zero sample
failure, zero timeout and zero worker crash. Its final positive pool is 34,885;
219 unique rows are current full-flex builder blockers and remain preserved in
the AIDocking roots. The preflight evidence archive SHA256 is
`51c1bae5ede5d90831638c2e9e7516199ccba8755b577540f8b95260ac94a59f`
and its deterministic semantic tree SHA256 is
`c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662`.
Do not rerun the full lightweight inventory unless an upstream root or one of
its scientific contracts changes.

### PT V1 field evidence before PT V2 schema hardening

The V7 AIDocking preflight proves the immutable upstream roots, but it does not
prove what is actually stored in the historical PT V1 caches or which of those
fields the frozen Static Trunk consumes. Before changing the PT V2 builder, run
the repository-owned read-only inventory:

```text
multiflowdock/data_v2/pt_v1_inventory.py
tools/audit_pt_v1_to_v2_field_inventory.py
tests/data_v2/test_pt_v1_to_v2_field_inventory.py
```

This tool loads the selected V1 artifacts directly. It does not call the legacy
loader normalizers, does not truncate, pad, zero-fill or rewrite a tensor, and
checks every input artifact hash before/after its read. It records actual field
presence, dtype, shape, finite/all-zero state, known index-space dimensions,
sidecar key collisions and conservative `PT V1 -> PT V2` dispositions. Unknown
fields remain `UNRESOLVED_NEEDS_REVIEW`; they are never silently dropped.

It also verifies the frozen trunk-only checkpoint scope/schema, extracts the
real `StaticApoLigandPriorTrunk.forward` signature and five ligand chemistry
inputs, and resolves the ligand seed source from checkpoint config or an
explicit authoritative run `args.json`. A missing seed provenance remains
`UNRESOLVED`; graph-seed or another seed source must not be guessed.
Both repository-owned static-component encodings are recognized explicitly:
`coflowdock_component_weights_v1` / `coflowdock-model-component-v1` and the
trainer's `coflowdock_training_component_v1` /
`coflowdock-training-component-v1`. In either case, `component=static_trunk`, a
`trunk-only` or `legacy-split` scope and exclusively `static_trunk.*` model keys
remain mandatory; joint or foreign-key checkpoints fail closed.

The frozen V7 positive 64 manifest is reserved for the later PT V2 mixed smoke;
it is not a PT V1 inventory manifest because some valid future-V2 samples never
existed in the historical V1 caches. For this evidence bridge, omit
`--sample-manifest`. The tool selects 64 samples from the real
`PT V1 cache membership ∩ corresponding frozen AIDocking root`, balances the
two datasets and spreads selection over `graph.pt` byte cost. The emitted
`sample_manifest.jsonl` freezes that exact selection for review/reproduction:

```bash
set -euo pipefail
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
BASE=/home/dataset-local/data_local/wuzheyu

APOBIND_PT=$BASE/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
APO2MOL_PT=$BASE/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
APOBIND_AID=$BASE/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841/aidocking_v2
APO2MOL_AID=$BASE/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105/aidocking_v2

V7=$BASE/outputs/pt_v2_preflight_v7_full35104_20260812_120857
ROOT_EVIDENCE=$V7/root_verification.json

TRUNK=$BASE/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt
RUN=$BASE/outputs/pt_v1_to_v2_field_inventory_$(date +%Y%m%d_%H%M%S)

test -x "$PYTHON"
test -f "$ROOT_EVIDENCE"
test -f "$TRUNK"

cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
"$PYTHON" -m py_compile \
  multiflowdock/data_v2/pt_v1_inventory.py \
  tools/audit_pt_v1_to_v2_field_inventory.py

"$PYTHON" tools/audit_pt_v1_to_v2_field_inventory.py \
  --cache-root "$APOBIND_PT" \
  --cache-root "$APO2MOL_PT" \
  --aidocking-root "$APOBIND_AID" \
  --aidocking-root "$APO2MOL_AID" \
  --aidocking-verification-evidence "$ROOT_EVIDENCE" \
  --checkpoint "$TRUNK" \
  --sample-limit 64 \
  --output-dir "$RUN"

echo "[PT_V1_TO_V2_FIELD_INVENTORY] $RUN"
```

If the frozen V7 `root_verification.json` is unavailable, omit
`--aidocking-verification-evidence`; the tool then calls
`verify_aidocking_v2_root()` on both complete roots. Do not use
`--skip-aidocking-root-verification` for formal evidence.

Required outputs are `summary.json`, `frozen_trunk_input_contract.json`,
`frozen_trunk_checkpoint_metadata.json`, `sample_manifest.jsonl`,
`run_config.json`, `field_inventory.jsonl`, `field_summary.json`, `shape_mismatch.jsonl`,
`silent_fix_risk.jsonl`, `mapping_comparison.jsonl`, `failures.jsonl`,
`root_verification.json` and `evidence_hashes.json`. Review these outputs and
freeze the exact INPUT/TARGET/AUDIT_ONLY/DROP schema before modifying the PT V2
builder. This inventory itself does not authorize mixed PT or full PT.

The next executable PT gate is one mixed deep smoke under `/outputs`: the
frozen 64 positive manifest, the frozen 64 negative fail-closed controls and
four fixed Torsion-v3 metal-coordination records (`3bwf`, `3cst`, `3fy0`,
`3zp9`). The suite still contains 132 evidence rows, but the four metal rows are
not build candidates: they must be retained as
`FULL_PT_UNSUPPORTED_SEED_CHEMISTRY`. Successful negative controls must be
rejected with their expected reason, not published. Full PT remains blocked
until all 64 positive rows build and pass deep contracts while all 64 negative
controls fail closed.

The repository-owned entry point for this gate is:

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
bash scripts/run_pt_v2_schema_v5_mixed132_smoke.sh
```

It freezes the V7 selection into root-bound manifests, builds positive64 as
audit-only PT roots under `/outputs`, records fixed4 as explicit unsupported
seed chemistry, requires all 64 negative controls to fail without publishing a
root, executes the strict ligand/protein scientific oracle audit, then runs the
frozen final Static Trunk through forward, configured Static loss and backward
without an optimizer step. It packages evidence only; it does not package PT
payloads or the checkpoint. A final line explicitly keeps full PT unauthorized
pending evidence review.

### Formal lightweight AIDocking -> PT preflight

Before the repaired mixed PT smoke, run the repository-owned read-only preflight
over both immutable AIDocking roots: first a bounded worker execution smoke,
then the complete inventory. This is an inventory and admission
map, not a PT build: it validates the official AIDocking root manifests,
the published mapping-array/index closure, published identity/target ordered
chemistry, Torsion V2 topology, protein chain/residue mapping and structural
frame/chi feasibility, then deterministically selects the mixed-smoke manifests.
It deliberately does not run canonical
conformer optimization, reachability, target-derived stable-core alignment,
frame/chi endpoint construction or oracle replay.

For the first server execution, do not jump directly to the full 35k sample
worker traversal. The following command still fully verifies both immutable root
authorities, but runs the per-sample 24-worker audit only on the first 64
root-manifest rows from each dataset (128 real samples total):

```bash
set -euo pipefail
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
RUN=/home/dataset-local/data_local/wuzheyu/outputs/pt_preflight_worker_smoke_$(date +%Y%m%d_%H%M%S)

APOBIND=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841/aidocking_v2
APO2MOL=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105/aidocking_v2

cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"

"$PYTHON" tools/audit_aidocking_v2_pt_preflight.py \
  --aidocking-root "$APOBIND" \
  --aidocking-root "$APO2MOL" \
  --output-dir "$RUN" \
  --workers 24 \
  --sample-timeout-sec 300 \
  --max-tasks-per-worker 250 \
  --sample-limit-per-root 64 \
  --smoke-size 64
```

This subset must report `audit_inventory_complete=false`,
`full_pt_gate_status=NOT_EVALUATED_SUBSET_EXECUTION_SMOKE`, zero worker
timeouts/crashes and no orphan processes. Its status begins with `PASS` even
when the audited prefix contains expected negative PT controls. It is not a
full-data conclusion.

The preflight suppresses RDKit's process-local diagnostic stream during full
root verification and bounded-worker reads of already-published ligand
artifacts. In particular, valid V3000 SCD/SED collections can otherwise emit
hundreds of thousands of repeated notices. Parse, identity, mapping,
sanitization and torsion failures remain fail-closed through explicit return
values and exceptions; only redundant stderr notices are suppressed. V5 also
selects an explicit `PROTEIN:PEPTIDE_BASELINE_FRACTURE` mixed-smoke bucket and
labels empty-bucket scope as `FULL_INVENTORY` or `AUDITED_SUBSET_ONLY`.

The frozen semantic contract is
`coflowdock-aidocking-v2-pt-preflight-v7-lightweight`. V6 differed from V5 only
in one correctness repair: potential-stereo inventory is computed on an RDKit
molecule copy because `FindPotentialStereo(..., cleanIt=True)` may mutate stereo
annotations. Reusing that report-mutated object caused 68 false Torsion V2
identity-UID failures in the first complete 35,104-sample v5 inventory. Do not
use that v5 run's `failures.jsonl` or mixed-smoke manifests as final admission
inputs. Preserve it as execution/distribution evidence. The fixed-four
diagnostic proved
that the remaining invalid actions were nonseparating Strict-SMARTS candidates
in metal coordination graphs. Torsion protocol v3 filters only those candidates
before action construction, records the raw/separating/nonseparating counts,
retains all valid actions and does not exclude the ligand sample or weaken the
validator. V7 identifies the subsequent Torsion protocol-v3 disposition. Its
fixed-four server regression and the subsequent full V7 inventory have now
completed. The final frozen count is 219 unique lightweight blockers, with
34,885 rows in the positive pool.

Historical reproduction note: after a worker smoke passes, the full form uses a fresh
`RUN=/home/dataset-local/data_local/wuzheyu/outputs/pt_preflight_full_<timestamp>`
and remove `--sample-limit-per-root 64`. The default value `0` means the
complete inventory. Do not confuse `--smoke-size` (the maximum size of each
emitted mixed-smoke manifest) with `--sample-limit-per-root` (the number of
rows actually audited per verified root).

The CLI accepts only a fresh strict child of
`/home/dataset-local/data_local/wuzheyu/outputs/`; it refuses the outputs root
itself, non-empty destinations, symlink escape and overlap with the input
AIDocking roots. A successful run records root-manifest SHA256 before and after
the traversal and fails if the immutable upstream changes mid-audit. The core
outputs are `sample_audit.jsonl`, `ligand_mapping_audit.jsonl`,
`torsion_topology_audit.jsonl`, `protein_mapping_audit.jsonl`,
`peptide_baseline_audit.jsonl`, `mixed_smoke_manifest.jsonl`,
`mixed_smoke_negative_controls.jsonl`, `summary.json` and
`evidence_hashes.json`. Runtime telemetry is kept separate from the deterministic
semantic content hash. The positive `mixed_smoke_manifest.jsonl` contains only
rows for which the lightweight audit proved no current-builder blocker. Known
blockers are isolated in `mixed_smoke_negative_controls.jsonl` for explicit
fail-closed tests and are never mixed into the positive build manifest.
`WOULD_FAIL_CURRENT_PT_BUILDER` is an admission finding, not permission to
mutate or exclude the source sample. `true` means the lightweight preflight
proved a current-builder blocker; `false` is not a PT readiness proof. In
particular, `RIGID_HOLO_RECEPTOR` is inventoried correctly as holo input but is
rejected by the current apo-to-holo PT profile. Mapping-gate buckets and mapping
ratio summaries include only flexible samples with an available apo-to-holo
mapping; mapping-unavailable samples are not coerced to ratio zero. A CLI exit
status of 2 with `BLOCKED_FOR_FULL_PT` means evidence was written successfully
and the full build gate remains closed; it is not equivalent to a worker crash.

The preflight fully re-verifies mapping-array indices, inverses and closure plus
the published identity/target ordered chemistry. It does not reopen historical
RAW/source molecules to recompute their chemistry; those upstream semantics are
trusted from the frozen AIDocking publication provenance and hashes. Reopening
RAW belongs to AIDocking authority work and is outside this PT preflight.

### Disposable output versus formal cache roots

All non-full work is disposable and must use:

```text
--publication-scope audit
/home/dataset-local/data_local/wuzheyu/outputs/<timestamped-run>/
```

This includes preflight inventories, fixed-manifest and mixed smokes, diagnostics,
benchmarks, temporary manifests, partial test builds and audit packages. The
project owner may clean all of `/outputs`; no formal cache is allowed to depend
on a path below it.

Formal full PT/cache publication must use one new self-contained root per
dataset below:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/<dataset-specific-PT-V2-root>/
├── root_manifest.json
├── build_report.json
├── samples/
├── provenance/
└── validation/
```

The two published AIDocking workspaces remain immutable read-only upstream
roots under `datasets/aigen_doocking`; PT production must not write a `pt_v2`
subtree into either workspace. The PT root must bind the exact upstream
AIDocking root-manifest path and SHA256, source sample-manifest hashes, resolved
protocol bundle, build configuration and software versions.

Before a formal cache is declared complete, every durable artifact required for
reproduction or later investigation must be copied or generated inside that
cache root. This includes the frozen production selection, exclusion/failure
records, build command/config, protocol bundle, software versions, source/root
hashes, final validation summary and evidence hashes. A report that exists only
under `/outputs` is disposable evidence and cannot be a dependency of the
formal root.

Prepare that workspace with
`tools/prepare_data_v2_production_workspace.py`. It reclassifies the full RAW
universe using the exact builder strict-chemistry rule, freezes recovered SDF,
entry-mmCIF and CCD dependencies inside the workspace, and optionally moves
only explicitly named historical evidence paths from `/outputs` or `/tmp`.
Broad root moves are forbidden. Every moved file tree is hashed before and
after the same-filesystem atomic relocation, with rollback on failure.

Production construction requires the frozen in-workspace
`production_samples.jsonl` and, when present, the frozen authority manifest
plus `authority_merge_manifest.json`. The latter binds the final authority
rows to its summary, evidence-hash file, and complete pass/fail coverage; an
APObind build without it fails closed.
It rejects `--limit` and any authority/selection path outside the workspace.
Consequently a later cleanup of `/outputs` and `/tmp` cannot break the formal
dataset. Dataset-specific evidence path lists are one-time commands and must
not be hard-coded into the generic builder.

Promotion smokes remain below `/outputs` and may be deleted after their results
have been reviewed. Only the final full-build validation and provenance needed
for long-term acceptance are persisted below the formal `datasets/cache` root.
Use `--plan-only` on the workspace preparation tool before any evidence move.

Before real data, run the full server contract smoke in a fresh output
directory (replace the ESM path with the actual frozen local checkpoint):

```bash
set -euo pipefail
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
RUN_DIR=/home/dataset-local/data_local/wuzheyu/outputs/data_v2_contract_smoke_$(date +%Y%m%d_%H%M%S)
ESM_MODEL=/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt

cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"

"$PYTHON" -m compileall -q multiflowdock scripts tools
"$PYTHON" tools/check_data_v2_end_to_end_contract.py \
  --workdir "$RUN_DIR" \
  --esm-model-path "$ESM_MODEL" \
  --esm-device cuda
```

The smoke must report `status=PASS`, zero target opens for `input_only`, three
target opens for supervised loading, successful PackedBatch construction, and
rejection of a tampered target artifact. A command existing is not a passed
smoke; retain its `contract_result.json`.

The 2026-08-04 fresh server smoke
`data_v2_contract_smoke_fixed_20260804_174637` passed this complete contract.
Its evidence archive SHA256 is
`bf3b8e6a4020a29b79445eb37c9b9cab8f2690dd21955ec883d4b21a2728da47`.
This permits the bounded real-data gate; it does not authorize a full build.

## Frozen RAW -> AIDocking V2 processing contract

This section is the normative project contract for converting a dataset RAW
sample into AIDocking V2.  `strict-valid`, `official authority`, `experimental
coordinates`, and `model input` are distinct claims and must not be collapsed.

### 1. Freeze RAW sources and roles

RAW is immutable.  Every dataset adapter must explicitly define and record:

```text
dataset and release
raw_sample_id
apo source
holo source
ligand identity/target source
source path and SHA256
selection protocol and mutually exclusive reason code
```

Directory iteration order, first-file selection, silent aliases, silent
fallback, in-place cleaning, and `apo_added` substitution are forbidden.

### 2. Audit the RAW ligand before publication

The frozen parser protocol must check separately:

```text
exactly one valid SDF molecule record
connected-component / salt / metal / fragment status
strict RDKit parse and sanitize status
atoms, elements, bonds, bond orders, formal charges and stereo
expected coordinate count and finite XYZ
one-to-one chemistry-index / coordinate-index association
```

The RDKit version, parser parameters, tool version, status and bounded error
must be retained.  One SDF record does not imply one connected component.

### 3. RAW chemistry that is strict-valid

When the manifest-selected RAW SDF is strict-valid under the frozen parser,
accept it as the **dataset-defined chemical graph** and retain its RAW
coordinate-index order and experimental XYZ.  This does not claim exact CCD
agreement, a universally correct protonation state, or official-chemistry
authority.

Do not re-perceive or guess this accepted graph through
`SDF -> XYZ -> OpenBabel -> SDF`, automatic neutralization, arbitrary
reprotonation, bond-order guessing, or unsupported stereo rewriting.
Deterministic formatting or explicit-H removal is allowed only when the
formal-charge/implicit-H semantics and a reversible RAW-to-artifact atom map
remain fixed and verified.

### 4. RAW chemistry that is strict-invalid

RAW coordinates may remain target evidence, but strict-invalid RAW chemistry
cannot be the model chemical graph.  Recover it only through this authority
chain:

```text
dataset-provided verifiable component instance and atom mapping
or, when those are absent, official entry mmCIF instance discovery
  -> unique component identity / comp_id
  -> fixed official CCD snapshot chemistry
  -> CCD atom <-> entry atom <-> RAW coordinate-index mapping
  -> CCD chemistry in the frozen artifact order + RAW experimental XYZ
```

The three sources have non-interchangeable ownership:

```text
manifest-selected RAW ligand target
  = experimental XYZ and the coordinate-index order to preserve

official entry mmCIF (or equivalent dataset-provided instance evidence)
  = the concrete structure entry and non-polymer instance, used to establish
    which component the RAW ligand represents and to bridge atom identities

fixed official CCD snapshot (or an equivalent versioned chemistry authority)
  = component atoms, bonds, bond orders, formal charges and stereo
```

The entry mmCIF is resolved from the sample's authoritative structure-entry
identity; it is not selected by chemical-similarity search against the RAW
ligand.  CCD ideal/reference coordinates must never replace the
manifest-selected RAW experimental target coordinates.  If a future dataset
already supplies a verifiable component instance plus a complete atom mapping,
that evidence may replace entry-mmCIF instance discovery, but not the frozen
chemistry authority or the mapping/validation gates.

Publication requires a unique target instance, unique component identity,
bijective and closed atom mapping, matching elements/counts, coordinate match
within a frozen threshold, verified bond/formal-charge/stereo semantics, and a
strictly sanitizable recovered molecule.  Otherwise the sample is
`UNRESOLVED` or `EXCLUDED`.  OpenBabel repair, lax-parse publication, index
guessing, unofficial-cache fallback, and silent degradation are forbidden.

### 5. Default component scope

Unless a dataset-specific contract explicitly opts in an additional component,
AIDocking V2 contains only:

```text
apo/holo: target protein polymer component
ligand:   the single selected target ligand component
```

Water, buffer/crystallization additives, free ions/salts/solvent, unrelated
small molecules, unrelated cofactors, nucleic acids, and other non-target
polymers are removed by a deterministic component filter.  Presence in
`HETATM` is neither a keep rule nor an authority claim.  A metal, cofactor,
covalently attached ligand, modified residue, or other auxiliary component
may be retained only by an explicit dataset/sample contract recording its
role, reason, source SHA256, INPUT/TARGET visibility, and mapping.  No implicit
third chemical component is allowed.

### 6. Protein source and mapping contract

Each dataset adapter must freeze apo/holo filename roles, model/altloc policy,
chain/residue/atom mapping, modified-residue policy, missing-region state, and
component filtering.  It must not glob and take the first PDB or silently
choose an alternative.  Mapping must be injective where required, with
ambiguity and missing coverage represented by explicit status/masks rather
than guessed correspondence.

### 7. AIDocking V2 physical artifacts

Each flexible apo-to-holo sample publishes:

```text
input/apo.pdb
input/ligand_identity.sdf
target/holo.pdb
target/ligand_holo_target.sdf
provenance.json
```

`ligand_identity.sdf` contains the accepted chemical graph and fixed atom
indexing but no target/crystal conformer.  `ligand_holo_target.sdf` contains
the same graph/indexing plus experimental XYZ from the manifest-selected RAW
target file.  CCD ideal coordinates and newly generated conformers are never
training target coordinates.  The canonical model seed is generated later
from `ligand_identity` alone and must not open the holo target.

Identity and target must agree exactly on atom count/order, element, isotope,
bond connectivity/order, formal charge, aromaticity, stereo and fragment
membership.  Persist a deterministic graph/order hash plus the reversible
RAW-to-artifact atom mapping and revalidate them in AIDocking, PT and loader.
When both roles are the same RAW SDF, the publisher must strictly parse that
artifact once and derive the conformer-free identity and conformer-bearing
target from the same admitted molecule. Separate identity and target artifacts
must still be parsed independently and pass the complete chemistry/order
comparison; same-source derivation is not a fallback for authority mismatch.
After publication, `ligand_identity.sdf` remains the sole chemistry authority
and `ligand_holo_target.sdf` carries ordered experimental coordinates. A
published-target read must verify exact atom order and all non-stereo chemistry,
then bind its coordinates onto the identity graph; it must not let RDKit
re-perceive special stereo differently merely because one MolBlock is
conformer-free and the other is marked 3D. This coordinate-carrier rule is only
valid for artifacts emitted and hash-bound by the publisher, not for RAW or
external authority admission.

Before a production selection manifest is frozen, the exact current
`ligand_identity.sdf` writer/parser round trip must preserve both the complete
heavy-atom chemistry identity UID and a codec-stable indexed atom/bond payload.
The latter normalizes each undirected bond endpoint because RDKit may reverse a
bond's internal begin/end orientation without changing atom indices. An in-memory
RDKit molecule being strict-valid is not sufficient evidence that MolBlock can
represent every stereo feature. V2000/V3000 fallback, stereo weakening, or
canonical-string substitution is forbidden when it changes either UID. Such a
row is excluded as
`IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED` and its RAW source remains
available for a future, separately versioned identity-artifact schema.

A dataset with only a holo receptor instead publishes `input/holo.pdb`, omits
`target/holo.pdb`, and declares `docking_capability=RIGID_HOLO_RECEPTOR`.
It remains usable as a rigid-receptor AIDocking sample, but it must not expose
protein-flexibility targets or enter the current apo-to-holo PT profile.

### 8. Status, provenance and publication

Every ligand decision is one of:

```text
RAW_PRESERVED_STRICT_VALID
CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED
CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED
UNRESOLVED
EXCLUDED
```

Provenance records the source snapshot, authority mode, official entry/CCD
snapshot when used, mapping UID, parser/tool versions, status/reason, graph and
order UIDs, and all source/content hashes.  Publication remains staged,
validated, hashed, manifest-last and immutable.  A missing final manifest is
not a loadable sample/root.

### 9. Current dataset policy and promotion boundary

For Apo2Mol, strict-valid RAW chemistry is preserved; rare strict-invalid or
ambiguous samples are audited and normally excluded unless a separately
authorized authority path exists.  The historical `24,601 / 24,600 / 1`
counts are not production evidence until regenerated from a full per-sample
machine-readable audit.

For APObind, strict-valid RAW chemistry is preserved.  Only strict-invalid
production candidates enter entry-instance plus official-CCD recovery.  The
server evidence closure for the raw-apo subset established 13,139 raw-apo
samples, 5,486 strict-invalid samples, 2,306 unique-recovery candidates and
825 stereo-conflict candidates; the 630 experimentally validated stereo rows
give `2,306 + 630 = 2,936` official-CCD revalidation candidates.  These are
candidates, not published production samples.

The APObind authority compiler must preserve their provenance as two distinct
admission classes. `RECOVERABLE_UNIQUE` maps to
`CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED`; `STEREO_CONFLICT` is admitted only
when P0.5 status is exactly `CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED`, and maps to
`CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED`. The 161
`TRUE_CCD_3D_STEREO_CONFLICT` and 34 `STEREO_GEOMETRY_UNRESOLVED` rows are never
admitted by this recovery path.

The completed full-2,936 v4 run produced 2,872 publishable rows, 36 official
CCD-vs-RAW stereo conflicts, 12 stereo-unresolved rows and 16 other failures.
Eleven other failures were compiler representation errors, not exclusion
evidence: legacy PDB and official mmCIF files must be bound by entry identity,
not equal bytes; historical CCD integer positions are not stable atom
identifiers across explicit-H/order variants. Compiler v5 independently
rebuilds the production mapping from official entry/CCD atom identities and
coordinates, retains legacy indices only as provenance, and requires a bounded
repair plus deterministic universe-preserving merge before promotion.

This paragraph describes the pre-publication gate as it stood during the
authority repair. The executable contracts and full AIDocking server builds
later passed. The two formal roots named at the top of this document are now the
only upstream inputs; PT V2 hardening and publication are the remaining gates.

## CPU policy for data reads and audits

RAW discovery and candidate auditing use 24 process workers by default through
`MFD_CPU_WORKERS=24`. Each worker forces BLAS/NumPy/RDKit-adjacent thread pools
to one thread, so the default budget is approximately 24 CPU cores rather than
24 workers multiplied by 24 inner threads. Results are merged in fixed-manifest
order and the requested/effective worker counts are written to `summary.json`
and `run_config.json`. The command prints `[AUDIT_PROGRESS]` every 16 completed
samples by default. Repeated RDKit warning/error lines are suppressed from the
terminal because their structured parser status and bounded error text remain
in the TSV/JSON evidence.

Completed samples taking at least five seconds emit `[AUDIT_SLOW_SAMPLE]` with
per-stage timing. If no active sample completes for 60 seconds, the active
sample IDs and their last reported stages are recorded as
`AUDIT_SAMPLE_TIMEOUT`, the worker pool is forcibly recycled, and the remaining
fixed-manifest samples continue. Ctrl+C and exceptions forcibly terminate the
pool so multiprocessing workers cannot remain as CPU-consuming orphans.

When a fixed manifest is supplied, directory names are checked first and only
the selected samples are discovered, hashed and parsed. The audit must not hash
every file in the complete RAW root before selecting 256 samples. The initial
Data audit also uses `protein_mapping_mode=source_only`: it verifies protein
source presence and parsing, while the expensive apo/holo residue alignment is
deferred to the dedicated Protein fixed-manifest audit.

The read-only entry point is:

```bash
MFD_CPU_WORKERS=24 bash scripts/run_data_v2_raw_readonly_audit.sh
```

Set `MFD_CPU_WORKERS=1` for deterministic local debugging. The production V2
publisher remains single-sample atomic and now uses a bounded supervisor with
per-sample timeout, stage heartbeat, crash classification and worker recycling;
partial staging directories are quarantined rather than treated as published
samples.

An Apo2Mol small build uses:

```bash
FIXED_MANIFEST=/home/dataset-local/data_local/wuzheyu/outputs/<raw-audit>/apo2mol_fixed_manifest.jsonl

"$PYTHON" scripts/build_coflowdock_data_v2.py all \
  --raw-root /home/dataset-local/data_local/wuzheyu/datasets/raw/Apo2Mo \
  --dataset apo2mol \
  --release Apo2Mo_LOCAL_RAW_SNAPSHOT_20260804_CANDIDATE \
  --output-root /home/dataset-local/data_local/wuzheyu/outputs/data_v2_apo2mol_small_$(date +%Y%m%d_%H%M%S) \
  --profile generator_training \
  --esm-model-path "$ESM_MODEL" \
  --esm-device cuda \
  --fixed-sample-manifest "$FIXED_MANIFEST"
```

The first real fixed16 invocation reached 16/16 AIDocking publication but
stopped at 10/16 PT samples because of a now-fixed apo/holo chain-reservation
bug.  That partial PT directory has no root manifest and must not be loaded or
resumed as a dataset.  After synchronizing the repair, rerun the same immutable
fixed manifest into a new timestamped output root.  Acceptance requires 16/16
PT publication, a final PT root manifest, strict verification, and stable input
manifest hashes.  Do not add `--overwrite`, lower the 0.80 mapping gate, or
exclude the six samples merely to make the build pass.

The repaired server run
`data_v2_apo2mol_real16_mappingfix_20260804_181124` passed this gate with 16/16
AIDocking samples, 16/16 PT samples, zero failures and strict verification.
For automated assertions, AIDocking's selected count is stored at
`build_report["root_build_parameters"]["n_selected"]`; unlike the PT report,
it is not a top-level `n_selected` field.  A post-build script that reads the
wrong top-level field can fail after successful publication and verification;
that does not invalidate the immutable roots.
The successful evidence archive SHA256 is
`3cbe12e41e82d3fd9419a9a7cb87f8e9ec936ce3a346c1dd09950bcadd4ddb46`.
Archive-side verification rehashed all 80 AIDocking artifacts and all 144 PT
artifacts with no mismatch.

APObind additionally requires an explicit JSONL authority manifest. Every row
must contain:

```text
raw_sample_id
component_identity
identity_sdf
apo_pdb
holo_pdb
ligand_target_sdf
authority
authority_decision_status=PASS
authority_evidence_uid
entry_id
entity_id
asym_id
comp_id
entry_mmcif
ccd_cif
raw_to_ccd_mapping_uid
artifact_to_raw_atom_json
artifact_to_raw_mapping_uid
```

The paths may be absolute or relative to the JSONL. The evidence UID is the
canonical hash of the declared authority identity plus the exact source file
hashes and mapping UID; the loader recomputes it before accepting the row. The
builder will not infer the CCD/component from a protein HETATM or choose the
first SDF. APObind holo discovery uses the explicit dataset rule:
`_protein_nowat.pdb` first, then `_protein.pdb`. Missing or hash-inconsistent
authority is a build failure. RAW samples absent from a PASS-only authority
manifest are excluded before `--limit`, rather than counted as failed builds.

If a historical authority manifest has already been moved into a dataset
workspace but still contains absolute paths into a cleaned `/outputs` run, do
not hand-edit its JSONL and do not use basename search. Materialize a new bundle
with `tools/materialize_data_v2_authority_bundle.py`. The command requires the
exact historical manifest SHA256 plus explicitly named preserved evidence
roots. It resolves only exact path suffixes, rejects different-content
ambiguity, copies identity/target/entry/CCD artifacts, revalidates every
authority evidence UID, writes a new trust manifest and atomically publishes
the result. The new bundle can then be passed to
`tools/prepare_data_v2_production_workspace.py` as both the authority source and
the evidence source to freeze.

For a bounded APObind fixed manifest, prepare the missing official entry
mmCIF files, `entry_index.tsv`, and a bounded per-component CCD directory with
one project tool. Entry files are downloaded from the official RCSB file
service; the already downloaded consolidated wwPDB CCD is read locally and is
not downloaded again:

```bash
"$PYTHON" tools/prepare_apobind_authority_sources.py \
  --fixed-sample-manifest "$FIXED_SAMPLE_MANIFEST" \
  --components-cif-gz /home/dataset-local/data_local/wuzheyu/software/wwpdb_ccd/20260804/components.cif.gz \
  --expected-components-sha256 474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214 \
  --output-root "$RUN_DIR/apobind_authority_sources" \
  --workers 24
```

Plain four-character APObind IDs are accepted as explicit legacy PDB entry
IDs. Any other local sample name must carry a `pdb_entry_id` field in the
fixed manifest; the tool does not guess it from a filename. The output bundle
is immutable after `authority_source_manifest.json` is published.

The source bundle is only an input-completeness artifact. It does not make a
historical recovery row publishable. Compile a strict AIDocking authority
manifest with the official-CCD revalidator before an APObind build:

```bash
"$PYTHON" tools/compile_apobind_official_ccd_authority.py \
  --fixed-sample-manifest "$FIXED_SAMPLE_MANIFEST" \
  --historical-closure-tsv /home/dataset-local/data_local/wuzheyu/outputs/apobind_historical_evidence_closure_20260804_212605/apobind_p0_raw_apo_joined.tsv \
  --raw-root /home/dataset-local/data_local/wuzheyu/datasets/raw/apobind_v3/v2019-other-PL \
  --authority-source-root "$AUTHORITY_SOURCE_ROOT" \
  --output-root "$AUTHORITY_COMPILE_ROOT" \
  --release APObind_v3_v2019-other-PL_RAW_SNAPSHOT_20260804 \
  --workers 24 \
  --coordinate-tolerance-angstrom 0.05
```

The default is fixed-manifest all-pass. Do not add `--allow-partial` for the
fixed16 promotion smoke. A PASS row requires all of the following:

```text
RAW chemistry is strict-invalid (strict-valid rows must stay RAW-preserved)
historical entry file exists and its hash matches both closure and source bundle
the historical comp/auth-chain/auth-seq/insertion instance is present
exactly one model plus coherent whole-residue altloc matches RAW coordinates
blank shared atom rows may join one altloc, but different nonblank altlocs never mix
official CCD atom IDs/elements/bonds/formal charges build a strict-valid graph
each CCD R/S or E/Z annotation is independently perceived from RAW 3D and agrees
historical RAW-to-CCD mapping equals the independently recomputed official map
recovered target XYZ equals RAW XYZ through an injective artifact-to-RAW map
the final authority evidence UID is recomputable by the AIDocking loader
```

The compiler writes only to a new output root. It publishes
`authority_manifest.jsonl` last; under the default all-pass policy that file is
not created when any selected sample fails. In that case inspect
`authority_revalidation_audit.jsonl` and `failures.jsonl`; do not weaken the
coordinate threshold, mapping, stereo or sanitization contracts merely to make
the smoke pass.

The stereo authority gate uses RDKit's accurate CIP labeler, not the legacy
approximate `_CIPCode` assignment. Its result is explicit:

```text
PASS        every applicable CCD R/S and E/Z descriptor was perceived and matched
CONFLICT    RAW 3D produced the opposite valid descriptor
UNRESOLVED  the current heavy-atom graph/3D geometry could not assign a descriptor
```

`CONFLICT` and `UNRESOLVED` are scientifically different but both remain
fail-closed. Missing perception (`UNASSIGNED`, `STEREONONE`, or `STEREOANY`)
must never be reported as a proven opposite configuration. The compiler writes
the stereo protocol, disposition counts, and per-sample disposition into its
summary/audit/failure evidence. A compiler protocol change requires a fresh
output root and rerun of the fixed manifest; old evidence is not overwritten.

PDBx/mmCIF `_atom_site` may repeat a component atom across models or alternate
conformations. The authority compiler treats model numbers as separate
candidates and evaluates each nonblank `label_alt_id` as a coherent residue
conformation together with shared blank-altloc rows. It must not select the
highest-occupancy row independently for every atom, because that can create a
coordinate set that never existed experimentally. The manifest-selected RAW
coordinates, not occupancy alone, must leave exactly one candidate inside the
frozen 0.05 A mapping tolerance.

The current manifest contracts are:

```text
AIDocking V2 = coflowdock-aidocking-v2-manifest-6
PT V2        = coflowdock-pt-v2-manifest-5
```

For a strict-invalid ligand recovered through authority evidence, the
manifest-6 authority row must carry an injective artifact-heavy-atom to RAW
coordinate-index map and its content UID. The publisher verifies atom elements
and target XYZ against the exact selected RAW SDF; the recovered SDF is not
allowed to become an untracked replacement coordinate authority.
An authority recovery row for a strict-valid RAW ligand is a contract error:
strict-valid chemistry must remain `RAW_PRESERVED_STRICT_VALID`.

Pre-manifest-6 AIDocking roots and pre-manifest-4 PT roots are intentionally
rejected by their current strict paths. AIDocking manifest-6 retains the
manifest-5 authority/RAW-index contract and additionally enforces true
heavy-only identity with `Chem.RemoveAllHs`; mapped or stereo-protected
explicit H cannot remain as model atoms. Manifest-5 retained the manifest-4
raw-ID naming contract and bound the strict-valid vs
official-recovered ligand decision, reversible RAW-heavy-atom mapping,
protein-component filtering, dataset-adapter protocol, and apo/holo-only
capability. Manifest-4 originally added the exact validated
`raw_sample_id` as `sample_directory`. Physical sample paths therefore match
V1 cache/blacklist naming (`samples/<raw_sample_id>/`) instead of exposing an
opaque sample-UID digest. `sample_uid` remains the cryptographic semantic
identity and is not replaced by the directory name. Older roots must be
rebuilt into a fresh root;
they must not be edited in place. Legacy pre-V2 PT roots remain
unchanged and load through their legacy path. This hardening does not change
model parameter shapes, but moving any checkpoint onto rebuilt V2 data is a
data-distribution migration: use weights only, a new output directory and a
fresh optimizer/scaler; exact resume is invalid.

The 2026-09-01 NumPy-aware historical V1 inventory confirms why this rebind is
mandatory rather than cosmetic. In its balanced 64-sample evidence set, 31 V1
model ligand counts already equal the AIDocking heavy-artifact count. The other
33 equal the frozen AIDocking RAW source count, and their exact count difference
equals the provenance-declared dropped-source count. These rows are not bad
samples and must not be deleted. PT V2 remains heavy-only and must consume the
published RAW/artifact mapping to bind every ligand-indexed INPUT/TARGET field;
it must never reuse a legacy V1 ligand index on the assumption that V1 and V2
physical atom orders or populations are identical. Frozen Static use on the
new heavy-only distribution is a weights-compatible but semantic data migration
and must be checked in the mixed deep smoke.

For a fixed real PT V2 manifest, run the read-only scientific contract audit
before any full-data promotion:

```bash
"$PYTHON" tools/audit_data_v2_scientific_contract.py \
  --pt-root "$PT_V2_ROOT" \
  --fixed-sample-manifest "$FIXED_SAMPLE_MANIFEST" \
  --output-dir "$RUN_DIR/scientific_audit" \
  --workers 24 \
  --limit 0
```

The audit reports ligand torsion reachability, protein frame/chi coverage and
frame-then-chi full-atom replay, peptide continuity, missing segments,
stable-core fallback, and atom-order/mask consistency. It never modifies the
PT root and never promotes a high-error sample to an exclusion automatically.

For the already established Apo2Mol fixed16 gate, the repository provides one
fresh-build wrapper that recreates the same raw-ID set in manifest-4, verifies
human-readable directory naming, runs the full audit with a total 24-worker CPU
budget, and packages evidence without copying the PT payload itself:

```bash
bash scripts/run_data_v2_v4_real16_scientific_smoke.sh
```

PT V2 requires the frozen apo ESM checkpoint. Its content SHA256, not its
filesystem path, enters artifact/build provenance. The ligand seed uses pinned
canonical conformer protocol v3: historical 16-candidate AddHs -> ETKDGv3 is
attempted first, followed only on failure by deterministic no-symmetry-pruning
and random-coordinate ETKDG fallbacks. MMFF94s/UFF refinement is bounded; a
finite topology/order/stereo-preserving result may be used even when the
optimizer does not report convergence, with exact status retained in
provenance. Unsupported metal/cofactor seed chemistry is excluded from the
generator-training profile and preserved in AIDocking/evidence. Multi-fragment
identity remains fail-closed until an explicit component policy/authority
resolves it.

After the repaired mixed PT smoke passes, first freeze one reviewed, root-bound
production manifest per dataset from the V7 positive pool, excluding explicit
unsupported seed chemistry. Do not run a blind/unbounded all-sample build.
Build PT directly from each already published AIDocking root using that fixed
manifest. Do not invoke `all`, pass RAW paths, or create a new combined V2 root
under `/outputs`. The manifest, exclusion ledger, provenance, PT payload and
full-data scientific evidence must all live in the same durable formal dataset
workspace below `/datasets/cache`. The command shape for either formal PT root
is:

```bash
set -euo pipefail
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
WORKSPACE=<ONE_EXACT_FORMAL_WORKSPACE_ABOVE>
PT_ROOT=<NEW_DATASET_CACHE_ROOT>
PT_MANIFEST=<REVIEWED_ROOT_BOUND_PRODUCTION_MANIFEST>
ESM_MODEL=/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt

cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"

test -f "$WORKSPACE/aidocking_v2/root_manifest.json"
test ! -e "$WORKSPACE/pt_v2/root_manifest.json"

"$PYTHON" scripts/build_coflowdock_data_v2.py build-pt \
  --publication-scope production \
  --output-root "$PT_ROOT" \
  --aidocking-root "$WORKSPACE/aidocking_v2" \
  --pt-root "$PT_ROOT/pt_v2" \
  --fixed-sample-manifest "$PT_MANIFEST" \
  --profile generator_training \
  --esm-model-path "$ESM_MODEL" \
  --esm-device cuda \
  --limit 0

"$PYTHON" scripts/build_coflowdock_data_v2.py verify \
  --publication-scope production \
  --output-root "$PT_ROOT" \
  --aidocking-root "$WORKSPACE/aidocking_v2" \
  --pt-root "$PT_ROOT/pt_v2" \
  --fixed-sample-manifest "$PT_MANIFEST" \
  --profile generator_training
```

The PT-only command does not need dataset, release, RAW, authority, CCD or
entry-mmCIF arguments: those decisions are already frozen by AIDocking. A
published PT root is immutable; use `verify`, never overwrite it. Recovery of an
unpublished partial PT root is permitted only with identical AIDocking root,
profile, ESM hash/protocol and PT build contract.

## 2026-07-29 RDKit sibling PT contract

For a newly built cache, the unchanged one-click
`scripts/build_coflowdock_all_pt.py` order remains authoritative. Its RDKit
stage creates, from one in-memory conformer pool:

```text
rdkit_torsion_sidecar.pt
ligand_rdkit_min_energy_sidecar.pt
```

The four current `_torsion_v02` roots are a different case. The 2026-07-29
source audit proved that their existing torsion PTs are migrated history, and
the recovered roots are almost entirely crystal-fallback pools. A subsequent
full read-only chemistry audit found that all 6,358 recovered samples fail
both source-SDF and graph sanitization with neutral tetravalent nitrogen:
1,235/1,235 Apo2Mol-recovered and 5,123/5,123 APObind-recovered. Do not guess
formal charges, do not use crystal fallback as a clean seed, and do not include
either recovered root in the current RDKit minimum-energy Static seed line.

Do **not** use `scripts/upgrade_rdkit_min_energy_seed_sidecar_v1.py` for the
existing roots and do not overwrite `rdkit_torsion_sidecar.pt`. On the two
clean roots only, run the same RDKit builder with explicit targets:

```text
rdkit_min_energy_seed_pool_v1.pt
ligand_rdkit_min_energy_sidecar.pt
```

The builder resolves `input_ligand_sdf` first and then the audited
`input_ligand_sdf_original_holo_frame` identity source. In either case it calls
`RemoveAllConformers()` before ETKDG, so source coordinates cannot select or
orient the clean seed. Use `--ff mmff_or_uff`: MMFF94s is selected when the
molecule has MMFF parameters, otherwise the entire molecule pool uses UFF.
Never mix energy scales within one pool.

Run `tools/audit_rdkit_min_energy_seed_contract.py` with the new companion
name. Do not copy a canonical sidecar between roots or generate it with a
second ETKDG invocation. Canonical-invalid samples must be regenerated or
explicitly excluded before a clean-seed Static run. The trainer overlay enables
full canonical PT + companion PT + graph identity/protocol preflight.

The first two-clean-root parallel build exposed and fixed one builder/validator
contract mismatch. The builder accepted the independently recomputed canonical
XYZ torsions when their wrapped difference from RDKit's selected pool row was
at most `5e-4` rad, but the same publication path then rejected differences
above `1e-5` rad. This falsely invalidated 1,892 otherwise accepted samples.
`CANONICAL_THETA_CONSISTENCY_TOL_RAD=5e-4` is now the single shared bound used
by both construction and cross-file validation. This does not relax the
canonical-XYZ check beyond its original bound and does not alter any old
`rdkit_torsion_sidecar.pt`. The targeted rebuild and full two-root audit are
complete: all 1,892 affected pairs are valid, all 1,892 historical torsion
hashes are unchanged, and the clean-seed admission set is 31,166/31,372
(23,226 Apo2Mol plus 7,940 APObind). Explicitly exclude the remaining 206
samples before trainer preflight. Their categories remain separate: 87
above-bound XYZ/pool torsion disagreements, 105 ETKDG zero-conformer cases, 6
no-finite-energy cases, and 8 non-one-hot graph bond contracts. Do not merge
those failures into the tolerance repair.

## 1. Current Produced Caches

Clean full caches:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
```

Recovered ligand-sanitize caches:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

Do not overwrite existing cache artifacts; the new clean pair uses new
filenames. The legacy graph-seed/broad-data policy used all four formal
`_torsion_v02` roots:
Apo2Mol fullpt_all (23,365), APObind fullpt_all (8,007), Apo2Mol recovered
(1,235), and APObind recovered (5,123), for a reported total of 37,730 unique
complexes. The 2026-07-29 four-root audit confirmed all 37,730 directories and
all 37,730 original ligand SDF paths. This does not make the recovered
chemistry RDKit-valid. The current minimum-energy Static seed production and
training line explicitly uses only the two clean roots (31,372 complexes).
This is a required chemistry-contract boundary, not an arbitrary ablation.
Cache production remains separate from OOM sample exclusion, which is handled
at training time through blacklist/exclude files.

Recovered caches are lower-confidence training-readable repairs, not chemically
identical replacements for clean data. Keep them as separate roots so their
behavior can be monitored or removed.

## 2. Full Cache Production Template

Use this when building a full CoFlowDock v05 cache from a raw Apo2Mol/APObind
folder.

The builder now writes the v0.2 torsion contract directly. Every new output
root must end in `_torsion_v02`; do not build a new current cache under a legacy
unsuffixed name and plan to migrate it later.

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
INPUT_ROOT=/path/to/raw_dataset
CACHE_ROOT=/path/to/output_cache_torsion_v02

rm -rf "$CACHE_ROOT"
mkdir -p "$CACHE_ROOT"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PROJECT:$PYTHONPATH" "$PYTHON" "$PROJECT/scripts/build_coflowdock_all_pt.py" \
  --input_root "$INPUT_ROOT" \
  --output_root "$CACHE_ROOT" \
  --repo_root "$PROJECT" \
  --python "$PYTHON" \
  --n_jobs 24 \
  --limit 0 \
  --preflight_raw 1 \
  --preflight_strict 0 \
  --base_cache_use_preflight_ok_ids 1 \
  --allow_base_cache_failures 1 \
  --base_cache_max_fail_frac 0.10 \
  --base_cache_max_fail_n 10000 \
  --progress_every 200 \
  --verbose_success 0 \
  --esm_model_path /home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt \
  --esm_device cuda \
  --esm_dtype fp16 \
  --rdkit_n_confs 32 \
  --rdkit_keep_top_k 8 \
  --rdkit_prune_rms_thresh 0.5 \
  --rdkit_ff mmff \
  --rdkit_seed 0 \
  --flex_selection_mode all_valid \
  --interaction_n_jobs 8 \
  --interaction_plip_mode cmd \
  --interaction_plip_cmd plip \
  --interaction_tmp_dir /home/dataset-local/data_local/wuzheyu/tmp \
  --report "$CACHE_ROOT/build_all_pt_report.json" \
  2>&1 | tee "$CACHE_ROOT/build_all_pt_full.log"
```

`CUDA_VISIBLE_DEVICES=0` is enough for ESM because the script sees that as
`cuda:0` internally.

## 3. Apo2Mol Full Build

```bash
INPUT_ROOT=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel
CACHE_ROOT=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
```

Use the template above.

## 4. APObind Full Build

```bash
INPUT_ROOT=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel
CACHE_ROOT=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
```

Use the template above. If GPU0 is reserved for ESM, keep:

```bash
CUDA_VISIBLE_DEVICES=0
```

## 5. Check Success And Failure Counts

```bash
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python

CACHE_A=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
CACHE_B=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
CACHE_A_REC=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
CACHE_B_REC=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02

"$PYTHON" - <<'PY'
import json
import torch
from pathlib import Path
from collections import Counter

roots = [
    Path("/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02"),
    Path("/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02"),
    Path("/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02"),
    Path("/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02"),
]

sidecars = [
    "graph.pt",
    "protein_esm_sidecar.pt",
    "protein_atom_static.pt",
    "protein_flex_topology_sidecar.pt",
    "rdkit_torsion_sidecar.pt",
    "energy_sidecar.pt",
    "interaction_sidecar.pt",
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_region_mechanism_sidecar.pt",
    "coflow_path_probe_sidecar.pt",
]

for root in roots:
    print("\n==", root)
    dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    graph_dirs = [p for p in dirs if (p / "graph.pt").exists()]
    print("sample_dirs:", len(dirs))
    print("graph_dirs :", len(graph_dirs))
    for name in sidecars:
        print(f"{name:36s} {sum((d / name).exists() for d in graph_dirs)}")
    expected = (
        "rdkit_torsion_sidecar_v0.2",
        "rdkit_signed_dihedral",
        "rdkit_signed_dihedral",
    )
    metadata_counts = Counter()
    metadata_bad = []
    for d in graph_dirs:
        sidecar_path = d / "rdkit_torsion_sidecar.pt"
        if not sidecar_path.exists():
            metadata_bad.append((d.name, "missing_sidecar"))
            continue
        payload = torch.load(sidecar_path, map_location="cpu", weights_only=False)
        observed = (
            str(payload.get("sidecar_version", "")),
            str(payload.get("crystal_theta_convention", "")),
            str(payload.get("pool_theta_convention", "")),
        )
        metadata_counts[observed] += 1
        if observed != expected:
            metadata_bad.append((d.name, observed))
    print("torsion metadata:", dict(metadata_counts))
    if metadata_bad:
        print("bad torsion metadata examples:", metadata_bad[:20])
        raise SystemExit(f"{root}: {len(metadata_bad)} invalid v0.2 torsion sidecars")
    pre = root / "_preflight_raw_inputs" / "raw_pt_preflight_summary.json"
    if pre.exists():
        s = json.loads(pre.read_text())
        print("preflight n:", s.get("n"), "ok:", s.get("ok_n"), "hard_fail:", s.get("hard_fail_n"))
        print("top flags:", Counter(s.get("flag_counter", {})).most_common(10))
    rep = root / "build_all_pt_report.json"
    if rep.exists():
        r = json.loads(rep.read_text())
        print("report stages:", [(x.get("stage"), x.get("returncode")) for x in r.get("stages", [])])
PY
```

## 6. Repair Failed Ligand-Sanitize Samples

Important: the repair script does not edit raw data. It creates an overlay raw
root containing only repaired samples plus symlinks/copies to the original
non-ligand files.

### Apo2Mol repair

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
RAW_A=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel
CACHE_A=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
OVERLAY_A=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel_ligsan_training_read_overlay

rm -rf "$OVERLAY_A"
mkdir -p "$OVERLAY_A"

PYTHONPATH="$PROJECT:$PYTHONPATH" "$PYTHON" "$PROJECT/scripts/repair_raw_ligand_sdf_overlay.py" \
  --input_root "$RAW_A" \
  --flags_csv "$CACHE_A/_preflight_raw_inputs/raw_pt_preflight_flags.csv" \
  --overlay_root "$OVERLAY_A" \
  --flags lig_sanitize_fail \
  --use_obabel 1 \
  --obabel_cmd obabel \
  --link_mode symlink \
  --overwrite 1 \
  --progress_every 100 \
  --verbose_success 0 \
  --verbose_fail 0 \
  --report "$OVERLAY_A/repair_report.json" \
  2>&1 | tee "$OVERLAY_A/repair.log"
```

### APObind repair

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
RAW_B=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel
CACHE_B=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
OVERLAY_B=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel_ligsan_training_read_overlay

rm -rf "$OVERLAY_B"
mkdir -p "$OVERLAY_B"

PYTHONPATH="$PROJECT:$PYTHONPATH" "$PYTHON" "$PROJECT/scripts/repair_raw_ligand_sdf_overlay.py" \
  --input_root "$RAW_B" \
  --flags_csv "$CACHE_B/_preflight_raw_inputs/raw_pt_preflight_flags.csv" \
  --overlay_root "$OVERLAY_B" \
  --flags lig_sanitize_fail \
  --use_obabel 1 \
  --obabel_cmd obabel \
  --link_mode symlink \
  --overwrite 1 \
  --progress_every 200 \
  --verbose_success 0 \
  --verbose_fail 0 \
  --report "$OVERLAY_B/repair_report.json" \
  2>&1 | tee "$OVERLAY_B/repair.log"
```

## 7. Build Recovered Caches

### Apo2Mol recovered cache

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
OVERLAY_A=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel_ligsan_training_read_overlay
REPAIR_CACHE_A=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02

rm -rf "$REPAIR_CACHE_A"
mkdir -p "$REPAIR_CACHE_A"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PROJECT:$PYTHONPATH" "$PYTHON" "$PROJECT/scripts/build_coflowdock_all_pt.py" \
  --input_root "$OVERLAY_A" \
  --output_root "$REPAIR_CACHE_A" \
  --repo_root "$PROJECT" \
  --python "$PYTHON" \
  --n_jobs 16 \
  --limit 0 \
  --preflight_raw 1 \
  --preflight_strict 0 \
  --base_cache_use_preflight_ok_ids 1 \
  --allow_base_cache_failures 1 \
  --base_cache_max_fail_frac 0.10 \
  --base_cache_max_fail_n 1000 \
  --progress_every 200 \
  --verbose_success 0 \
  --esm_model_path /home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt \
  --esm_device cuda \
  --esm_dtype fp16 \
  --rdkit_n_confs 32 \
  --rdkit_keep_top_k 8 \
  --rdkit_prune_rms_thresh 0.5 \
  --rdkit_ff mmff \
  --rdkit_seed 0 \
  --flex_selection_mode all_valid \
  --interaction_n_jobs 8 \
  --interaction_plip_mode cmd \
  --interaction_plip_cmd plip \
  --interaction_tmp_dir /home/dataset-local/data_local/wuzheyu/tmp \
  --report "$REPAIR_CACHE_A/build_all_pt_report.json" \
  2>&1 | tee "$REPAIR_CACHE_A/build_all_pt_full.log"
```

### APObind recovered cache

Use the same command with:

```bash
OVERLAY_B=/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel_ligsan_training_read_overlay
REPAIR_CACHE_B=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

and replace `OVERLAY_A`/`REPAIR_CACHE_A` accordingly.

## 8. Why The Repair Logic Changed

The first repair attempt failed with all samples rejected because validation
required full RDKit sanitize. This was too strict for training. The current
logic uses the same robust ligand reader as cache construction:

```text
try normal sanitize
fallback to sanitize=False
initialize property/ring/aromatic/hybridization metadata best-effort
require atoms + conformer + usable ring info
```

Therefore:

```text
lig_sanitize_fail       = warning / repair candidate
lig_training_read_fail  = hard failure
```

If older local notes mention `_ligsan_repair_overlay`, treat that as the same
repair-overlay concept. The current preferred name is
`_ligsan_training_read_overlay`, because the acceptance criterion is
training-compatible ligand reading rather than strict full RDKit sanitization.

## 9. Full-DOF Cache Requirements

For the current full-protein DOF model, a cache root is suitable only if the
CoFlow v05 fields are present and nonzero on valid samples:

```text
coflow_v05_target_res_tr_by_res
coflow_v05_target_res_rot_by_res
coflow_v05_target_res_frame_valid_mask
coflow_v05_target_chi_by_flex_chi
coflow_v05_chi_valid_by_flex_chi
coflow_v05_chi_loss_weight_by_flex_chi
coflow_protein_res_pos_B0_to_B5
coflow_path_valid_mask_B0_to_B5
coflow_case_type_id
```

Important loader note: these fields may look zero/missing if the dataset is
loaded without the optional CoFlow sidecars. Always audit through the same
optional sidecar list used by training before deciding a PT cache must be
rebuilt.
# 2026-09-06 recovery clarification

The full-build recovery patch fixes canonical identity diagnostic mutation and
permits unavailable optional Gasteiger INPUT features as zero placeholders,
matching the existing legacy energy-sidecar convention. Only fallback samples
carry `lig_partial_charge_valid` and `lig_partial_charge_source`; physical
charge/energy consumers must not interpret those placeholders as measured charge.
Finite-charge samples retain their prior chemistry payload. Atom ordering,
target identity, protein mapping, frame/chi validity, seed geometry and finite
seed-energy checks are not relaxed. No production manifest was edited.

The launcher lets an independent second dataset finish when the first fails;
it still reports overall failure and does not publish a failed root. Recover
the existing dataset roots rather than deleting successful sample artifacts.
Local evidence: 8 real identity cases + 10 real charge cases pass their repaired
operations; 7 focused tests pass. Full server recovery remains NOT_RUN.
19 metal seed/bond failures remain; this patch is not an all-37 success claim.
