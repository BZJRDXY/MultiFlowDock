# CoFlowDock v05 PT Pipeline

This script-level README is intentionally short. The canonical PT/cache guide is:

```text
../06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md
```

Current legacy PT-V1 production entry (used by the active Static run):

```text
scripts/build_coflowdock_all_pt.py
```

Data V2 is a separate evidence-gated migration and must not be swapped into the
active PT-V1 Static run. Its AIDocking->PT build and verification entry is:

```text
scripts/build_coflowdock_data_v2.py
```

Formal Data V2 roots must first be frozen with:

```text
tools/prepare_data_v2_production_workspace.py
```

For the two current datasets that preparation and full AIDocking publication are
already complete. The only formal upstream workspaces are:

```text
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105
```

Do not rerun RAW discovery, authority recovery or AIDocking for PT production.
After the current PT hardening, use `build-pt` directly against each published
`aidocking_v2` root as a read-only input. All bounded tests and smokes go under
`/home/dataset-local/data_local/wuzheyu/outputs/`. Formal full PT roots must be
published separately under
`/home/dataset-local/data_local/wuzheyu/datasets/cache/`, one root per dataset;
the builder must not write PT output into either AIDocking workspace. Every
durable provenance and validation artifact needed after `/outputs` cleanup must
be stored inside the corresponding formal cache root. The canonical command and
acceptance sequence live in `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`.

Historical authority JSONL files whose artifact paths still point to cleaned
`/outputs` runs must first be converted with
`tools/materialize_data_v2_authority_bundle.py`. The materializer requires the
exact source hash and explicit preserved roots, prints bounded progress, and
publishes a new evidence-UID-validated trust bundle atomically.

`scripts/run_data_v2_full_aidocking_resume.sh` is the guarded operational
wrapper. When creating a new APObind workspace, historical workspace paths,
relocation roots and the exact source hash are mandatory inputs. When the
APObind workspace is already `FROZEN`, the wrapper verifies and reuses its
in-root selection/authority instead. An unpublished AIDocking root is resumed
with `--recover-incomplete`: identical published samples are verified and reused,
and incomplete sample directories are quarantined. A published root is verified
but never rebuilt or overwritten. The script performs no broad discovery and no
deletion.

Before an unpublished root's `build_report.json` is replaced by a continuation,
the builder stores its exact bytes under `aidocking_v2/recovery_history/` using
the report SHA256 in the filename. Failed-attempt evidence therefore remains
available after a successful recovery.

The bounded worker supervisor contract v2 uses an explicit retirement
acknowledgement. A worker that reaches `--max-tasks-per-worker` does not exit
until the parent has consumed its final result, preventing a normal recycle from
being misclassified as a crash because of `multiprocessing.Queue` feeder delay.

Ligand identity/order UIDs are computed from the exact serialized
`ligand_identity.sdf` and `ligand_holo_target.sdf`, not only from the pre-write
RDKit molecules. The builder verifies `.root_manifest.pending.json` against all
sample artifacts before publishing `root_manifest.json`. With explicit recovery,
an already-visible but invalid root manifest is hash-archived, semantically
invalid sample directories are quarantined, and matching valid samples remain
reusable; a verified immutable root is returned unchanged.

Production workspace selection also executes the exact identity-SDF
writer/parser round trip before freezing `production_samples.jsonl`. The gate
uses the graph-invariant identity UID plus a bond-direction-invariant indexed
atom/bond payload; it does not mistake an RDKit bond endpoint reversal for atom
renumbering. A molecule that is valid in memory but loses chemistry identity or physical atom order in
the current MolBlock codec is retained in the exclusion manifest with
`IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED`; it is not discovered only
after a full publication run.

Use `--publication-scope audit` only for disposable bounded runs under
`/outputs`. For AIDocking publication, `--publication-scope production` owns a
direct dataset workspace under `datasets/aigen_doocking`. For PT publication,
the formal destination is instead a separate dataset root under
`datasets/cache`. Both production forms require in-root frozen provenance and
must remain usable after `/outputs` and `/tmp` are cleaned.

The current V2 contracts are `coflowdock-aidocking-v2-manifest-6` and
`coflowdock-pt-v2-manifest-5`. Under both roots, physical sample directories
use the exact validated V1-compatible `raw_sample_id`; cryptographic
`sample_uid` remains in the manifests and must not be used as the directory
name. Older V2 roots are immutable historical artifacts and must be rebuilt,
not renamed in place.

AIDocking manifest-6 uses registered dataset adapters. Apo2Mol and APObind are
built in; future layouts register an adapter rather than adding branches to
the publisher. RAW strict-valid ligand chemistry is preserved, while a
strict-invalid row requires a verified authority record. The CLI defaults to
24 sample workers. Holo-only adapters may publish rigid-receptor AIDocking
samples (`input/holo.pdb` with no protein target); the current PT V2 profile
rejects those samples explicitly until a rigid PT profile is implemented.
Recovered authority rows must bind artifact heavy atoms back to RAW coordinate
indices; the publisher verifies the mapping, elements and target XYZ before
publishing the sample.

Before full production, run the repository mixed PT smoke and strict
loader/model check. Its fixed four metal-coordination rows are unsupported-seed
evidence, not trainable PT build candidates. After both full PT roots publish
from reviewed root-bound manifests, run the read-only scientific contract audit
once over the full manifests:

```text
tools/audit_data_v2_scientific_contract.py
```

It checks ligand canonical-to-holo torsion reachability, protein frame/chi
target coverage and frame-then-chi oracle replay, peptide continuity and
missing regions, stable-core fallback, and INPUT/TARGET atom-order and mask
consistency. The audit defaults to 24 CPU workers and writes only to a new
explicit output directory.

Before PT V2 builder hardening, the one-time historical PT V1 field inventory
and frozen Static Trunk input-contract extraction entry is:

```text
tools/audit_pt_v1_to_v2_field_inventory.py
```

It is audit-only and writes to a fresh `/outputs/<task>/` directory. It reads
V1 tensors without legacy shape repair, compares selected ligand atom counts
against AIDocking mapping authority, and emits evidence for the final V2 field
disposition table. Without an explicit inventory-only manifest it selects from
each historical V1-cache/AIDocking-root intersection, balances datasets and
spreads the bounded sample over `graph.pt` byte cost. The V7 positive-64
manifest is reserved for the later V2 mixed smoke and must not be reused here.
This tool is not a PT builder and does not replace that 132-case mixed deep
smoke. See `../06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` for the canonical
command and acceptance boundary.

Current repair entry:

```text
scripts/repair_raw_ligand_sdf_overlay.py
```

Current preflight entry:

```text
scripts/audit_raw_pt_inputs.py
```

Current rule:

```text
lig_sanitize_fail      = warning / repair candidate
lig_training_read_fail = hard failure
```

Current full-DOF training also requires usable v05 CoFlow protein/path fields.
When auditing a cache for the upgraded model, verify these through the same
optional sidecar loading path used by training:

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

Clean and recovered caches must stay separate. Recovered caches are
training-readable sanitize repairs, not silent replacements for clean roots.

Do not use older v04 PT notes or legacy `prepare_cache.py` recipes as the main
CoFlowDock Apo2Mol/APObind production path.
