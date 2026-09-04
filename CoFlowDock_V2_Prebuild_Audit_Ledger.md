# CoFlowDock V2 Prebuild Audit Ledger

Last updated: 2026-09-04

## Current readiness override (2026-09-04)

Production selection is frozen; full PT publication is not yet verified.
The authorized protein-bond/ARG-chi4/ligand-target-validity corrections are
IMPLEMENTED and locally tested. The server standalone CPU fixture contract
passed per user terminal output on 2026-09-04; corrected real-sample build/replay
is still pending. `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` owns the current gate and `06`
owns its precise protocols/commands. Historical entries below are not orders to
rebuild AIDocking, rerun selection or reopen seed/DOF/RL design. Preserve the
34,881 candidate manifest and all existing assets; do not treat old-semantic
mixed PT as current merely by changing protocol metadata.

## Purpose And Authority

This is the living readiness ledger for the planned transition:

```text
RAW -> AIDocking V2 -> PT V2 -> loader/collate -> Static/Dynamic/full-DOF
```

It exists by explicit project-owner request. It records confirmed defects in
the legacy PT/data path, unresolved hypotheses, contract decisions, required
audits, and the gate that authorizes a V2 build. It is not a replacement for
the canonical owners:

- `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` owns the concise current state.
- `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` owns PT production commands.
- `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` owns forward/no-leak semantics.
- `02_TRAINING_MODES_CORRUPTION_REPAIR.md` owns corruption/training modes.
- `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md`
  owns protein full-DOF promotion design.

This ledger owns only the cross-cutting **V2 preparation and readiness
decision**. When a contract is frozen, its normative definition must also be
written into its canonical owner before V2 production begins.

## Current Decision

```text
PREPARATION_STATUS = AIDOCKING_FULL_PUBLISHED_PT_HARDENING
V2_CODE_INTEGRATED = YES
V2_RAW_READONLY_AUDIT_AUTHORIZED = YES
V2_SERVER_CONTRACT_SMOKE_AUTHORIZED = YES
V2_BOUNDED_REAL_DATA_BUILD_AUTHORIZED_AFTER_SMOKE_AND_RAW_AUDIT = YES
V2_FULL_AIDOCKING_BUILD_COMPLETE = YES
V2_FULL_PT_BUILD_AUTHORIZED = NO
LEGACY_PT_OVERWRITE_AUTHORIZED = NO
CURRENT_STATIC_RUN_PT_SWAP_AUTHORIZED = NO
RAW_TO_AIDOCKING_CONTRACT = MANIFEST6_FULL_PUBLISHED_TWO_DATASETS
V2_LOWRANK_DOMAIN_HEAD = DELETE
EXTERNAL_REPORTS_RECONCILED = 3
EXTERNAL_CODE_ZIP_AUTO_ACCEPT = NO
NON_CLOSED_DOOR_RESEARCH_GATE = REQUIRED
EXTERNAL_CANDIDATES_REVIEWED = 3
DATA_V2_CANDIDATE_ACCEPTED = INTEGRATED_WITH_PROJECT_HARDENING
TORSION_V2_CANDIDATE_ACCEPTED = INTEGRATED_WITH_PROJECT_HARDENING
REMOVE_LOWRANK_CANDIDATE_ACCEPTED = INTEGRATED
EXTERNAL_CANDIDATE_BASELINE_SHA256 = 8e7e13cfe057f7d939e8b961ac5c9df27e08e3118f05592d800b8c0db125ccc3
EXTERNAL_CANDIDATE_BASELINE_HASH_STATUS = LOCALLY_VERIFIED
```

The integrated implementation is project-owned rather than a direct archive
overlay. It adds `multiflowdock/data_v2/` and
`scripts/build_coflowdock_data_v2.py`, connects explicit PT V2 loading to the
current dataset/trainer, integrates the validated Torsion V2 payload through a
compatibility adapter, and removes the active domain-like coarse response
path. It also closes candidate gaps found during integration: apo ESM is a
required hashed INPUT artifact, formal roots are immutable, root/sample index
hashes are verified, APObind source authority is explicit, multi-fragment
identity fails closed, and protein-only topology construction never opens a
ligand target.

The full AIDocking runtime gate is complete. The remaining gate is PT-specific
contract hardening and runtime evidence, not another RAW/AIDocking redesign:

```text
close PT coordinate-carrier, atom-order mapping and protocol-UID contracts
-> one mixed PT/loader/model smoke across both formal AIDocking roots
-> full Apo2Mol and APObind PT publication
-> one full-manifest identity/torsion/protein scientific audit
```

### 2026-08-09 reconciliation of historical issue rows

The detailed tables below are an evidence ledger, not a second current-state
specification. Their original finding text is intentionally retained, but old
phrases such as "current code has no V2 registry" or "deletion is not yet
implemented" describe the baseline on which the issue was opened. Current
disposition is:

- RAW/AIDocking identity, authority, naming, atomic publication and strict
  loader gaps are closed for the two formal manifest-6 roots. Do not use old
  `DATA-*` rows to reopen those builds.
- The current Torsion V2 implementation supersedes the old private rotor,
  sign-parity, incomplete UID/validator, collate order, nonconverged-conformer
  selection and silent-no-op findings. Full-data rotor prevalence and
  canonical-to-holo reachability distributions remain empirical gates; legacy
  Dynamic corruption/integration remains a separate closed-loop issue.
- `PROTEIN-005` through `PROTEIN-010` are historical evidence for why the
  lowrank/domain-like branch was removed. The removal and retired-key migration
  are implemented. They are not open design requests and must never be used to
  restore that branch.
- `PROTEIN-001` through `PROTEIN-003` remain full-DOF/closed-loop blockers.
  Protein mapping, altloc, symmetry, target masks and endpoint frame/chi payload
  are implemented and bounded-tested; full-manifest coverage, peptide
  continuity and action integration remain unproven.

When this reconciliation conflicts with an original issue row, this subsection
and the canonical current owners take precedence. The old row remains only to
preserve the defect's origin and evidence trail.

### 2026-08-05 category-2/category-3 deferred risk register

The owner requested that the next milestone repair only the RAW→AIDocking
path. The following items are recorded and must be revisited before PT V2 or
full Dynamic/full-DOF promotion; they are not part of the current builder repair.

| Category | Confirmed or suspected issue | Required later gate | Current state |
|---|---|---|---|
| AIDocking→PT | PT currently reparses `ligand_holo_target.sdf` as an independent chemistry authority instead of binding its XYZ to the published identity graph | Shared AIDocking pair-reader contract plus mixed PT regression | `PT_V2_BUILD_BLOCKER` |
| AIDocking→PT | PT canonicalizes atoms but does not yet persist the actual reversible artifact-order↔canonical-order arrays in its tensor/index contract | Round-trip mapping UID/array tests through seed, target, torsion, graph and loader | `PT_V2_BUILD_BLOCKER` |
| AIDocking→PT | PT build identity does not yet bind the complete torsion topology/reachability protocol; AddHs/RemoveHs policy is not one frozen production contract | Build-UID audit plus fixed-manifest PT scientific smoke | `CLOSED_LOOP_EVAL_BLOCKER` |
| AIDocking→PT | The v05 endpoint adapter can silently truncate/pad malformed target tensors | Production fail-closed shape tests; legacy coercion, if retained, must be explicitly named and counted | `PT_V2_BUILD_BLOCKER` |
| AIDocking→PT | Frame/chi replay, peptide continuity, missing-region handling, and INPUT/TARGET masks need one real PT evidence package | Full fixed-manifest PT audit; synthetic tests are insufficient | `HYPOTHESIS_REQUIRING_EXPERIMENT` |
| Model/training | Legacy Dynamic torsion updater remains the production caller while strict Torsion V2 helpers are not yet the closed-loop path | Explicit caller migration and replay equivalence audit | `CLOSED_LOOP_EVAL_BLOCKER` |
| Model/training | Target-derived CoFlow chi masks can influence forward in the legacy path | Leakage test with target removed and decoy-only forward | `CURRENT_STATIC_TRAIN_BLOCKER` for that Dynamic mode; Static-only unaffected |
| Model/training | ColdBridge is a project-defined staged prior; paper equivalence to cold-inbetweening/minimum-energy paths is unproven | Primary-paper comparison plus deterministic ablation | `HYPOTHESIS_REQUIRING_EXPERIMENT` |
| Model/training | Full-residue frame/chi heads are not proven to be integrated into a closed-loop generator | End-to-end coordinate action and continuity audit | `FULL_DOF_PROMOTION_BLOCKER` |

These entries are deliberately not fixed by the current RAW→AIDocking change.
The acceptance order remains: executable project evidence, primary external
basis, then a deterministic project experiment.

### 2026-08-04 independent-report reconciliation

The three supplied Data/Torsion/Protein reports were treated as candidates and
reproduced against the integrated source. The operational result is:

| Finding | Evidence decision | Current state |
|---|---|---|
| Identity/target physical atom-order mismatch; sample manifest not root-bound; multi-record SDF first-record behavior; input-only target placeholders; weak artifact/path checks | Reproduced | `RESOLVED_IN_CODE`, manifest-v2 rebuild required |
| APObind authority row accepted without cryptographic binding to entry/CCD/source evidence | Reproduced | `RESOLVED_IN_CODE` for tamper binding; scientific authority still requires bounded real-data audit |
| Two V2 namespaces exist | Code fact, but not by itself a correctness blocker | Accepted temporarily: `data_v2_candidate` remains audit/reference evidence; `data_v2` is the single production entry. Do not create a third stack. Consolidation is deferred until server validation, not mixed into this repair. |
| Full build must be impossible because an earlier candidate round prohibited it | Rejected as a permanent product requirement | Full build remains deliberately implemented. Full AIDocking has passed; `V2_FULL_PT_BUILD_AUTHORIZED=NO` until the PT-specific gates pass. |
| Legacy edge rotor bit and projector mixed with V2 action contract; geometry/path validity used OR or silent no-op fallback | Reproduced | `RESOLVED_IN_CODE`; strict V2 action, reachability and AND masks now own PT V2 |
| Reachable projection coordinates were in seed internal frame | Newly found during repair | `RESOLVED_IN_CODE`; published projection is target-frame Kabsch-aligned and RMSD-rechecked |
| Non-injective apo/holo chain mapping; atom-wise altloc mixing; v0.5/collate fail-open masks; missing flattened chi endpoint payload; symmetric atom-name ambiguity | Reproduced | `RESOLVED_IN_CODE`; real-manifest prevalence/coverage audit pending |
| Stable-core gauge, modified-residue/HETATM policy, missing/disordered regions, peptide-continuous path and full-DOF integration | Not established as one universal code fix | Remain `HYPOTHESIS_REQUIRING_EXPERIMENT` or `FULL_DOF_PROMOTION_BLOCKER` |
| APObind PASS-only manifest treated unapproved RAW rows as build failures; selection limit applied before authority filtering | Reproduced | `RESOLVED_IN_CODE`; authority filtering precedes limit and fixed-manifest IDs must all be PASS |
| Server smoke expected an input-only target placeholder; loader fixture created artificial generic-schema collisions | Reproduced | `RESOLVED_IN_CODE`; strict input-only asserts absence and fixture keys are artifact-owned |
| Root semantics and recover requests were not fully committed | Reproduced | `RESOLVED_IN_CODE`; manifest-3 binds selection, authority, ESM and producer protocol |
| Apo2Mol identity depended on ligand filename; APObind treated nowat+protein as ambiguous | Reproduced from RAW layout | `RESOLVED_IN_CODE`; stable ligand slot and explicit nowat-first policy |
| Stable-core fallback mode was not machine-readable | Reproduced | Mode/validity now recorded; loss-mask policy waits for fixed-manifest evidence |
| V2 physical sample directories used opaque sample-UID digests while V1 caches/blacklists used raw IDs | Reproduced on the real16 archive | `RESOLVED_IN_CODE` in manifest-v4; new roots use validated `raw_sample_id`, retain `sample_uid`, and bind both in sample/root manifests |
| Torsion reachability, frame/chi replay, peptide continuity, missing regions, stable-core fallback, and atom/mask consistency lacked one integrated real-PT gate | Reproduced | `RESOLVED_IN_CODE`; 24-worker read-only scientific audit implemented, server fixed-manifest execution pending |

No legacy PT, checkpoint, active run, loss weight or model parameter tensor was
modified. Current Static-only training is not a validation of these V2 paths.

`MultiFlowDock(166).zip` is only an archive-count label, not a semantic version.
Web upload/download surfaces may change that numeric suffix. Candidate review
is therefore bound to the expected SHA256, not the displayed filename. The
actual supplied baseline was named `MultiFlowDock.zip`; its SHA256 and all three
candidate baseline declarations were independently verified. A hash mismatch
is `BASELINE_MISMATCH`; a renamed file with the exact hash is not different code.

The repository may continue its current Static-only work on its existing data
contract. V2 must be built into new roots. A changed atom identity, torsion
topology, seed protocol, protein mapping, or target semantics is a data-
distribution/schema migration and is not an exact continuation merely because
checkpoint tensor shapes still load.

## Evidence And Promotion Rules

Every incoming observation starts as `CANDIDATE`. It may be promoted only
after evidence is checked against the current repository or a named runtime
artifact.

| State | Meaning |
|---|---|
| `CANDIDATE` | Proposed by a report; not yet accepted as project fact. |
| `CONFIRMED_CODE` | Reproduced in executable source with file/line evidence. |
| `CONFIRMED_RUNTIME` | Reproduced in a named log, PT, checkpoint, or audit artifact. |
| `CONFIRMED_UPSTREAM` | Established in an authoritative dependency source/release. |
| `CONFIRMED_OWNER_DECISION` | Explicit project-owner contract decision; implementation may still be pending. |
| `HYPOTHESIS_REQUIRING_EXPERIMENT` | Plausible, but prevalence or consequence is not measured. |
| `RESOLVED_IN_CODE` | Fix implemented; cache/runtime effect not yet fully audited. |
| `AUDITED_SAMPLE` | Passed only a bounded smoke/sample audit. |
| `AUDITED_FULL` | Passed the declared full-manifest/full-root audit. |
| `ACCEPTED_RISK` | Deliberately retained with owner, reason, and monitoring. |
| `REJECTED` | Disproved or inapplicable; reason retained to prevent recurrence. |

Issue severity is separate from evidence state. Use the project scopes:

```text
CURRENT_STATIC_TRAIN_BLOCKER
CLOSED_LOOP_EVAL_BLOCKER
FULL_DOF_PROMOTION_BLOCKER
CONTRACT_HARDENING
HYPOTHESIS_REQUIRING_EXPERIMENT
```

No external GPT conclusion is accepted solely because it sounds plausible.
Each accepted entry requires an affected path, observable consequence, and
evidence reference. Server-only evidence must be labelled as such.

### Non-closed-door research gate

No new data, torsion or protein-DOF contract may be invented from the repository
alone or copied from one external model by analogy. Promotion requires all three:

1. **project evidence:** current executable code plus named RAW/PT/checkpoint/log
   artifacts;
2. **external primary basis:** official specifications/documentation, original
   papers or official reference repositories for the relevant chemistry,
   structural biology or data-engineering decision;
3. **project experiment:** deterministic fixed-manifest comparison showing the
   effect, failure taxonomy, cost and compatibility in CoFlowDock.

Each candidate must state alternatives considered, what was adopted, what was
not copied, and why. External sources are design evidence, not proof that a
choice works in this project. A proposal lacking this triangulation remains
`HYPOTHESIS_REQUIRING_EXPERIMENT` and cannot enter PT V2 production.

## Workstream A: RAW -> AIDocking V2 -> PT V2

### Required contract

The final chain must define one authoritative identity and mapping path:

```text
raw source and provenance
-> apo receptor identity
-> holo receptor target identity
-> ligand chemical identity
-> ligand holo target coordinates
-> deterministic atom/residue maps
-> PT V2 producers
-> atomic publication
-> strict loader/collate validation
```

Identity and target coordinates must be physically and semantically separate.
Holo/true-pocket information may construct targets and metrics but must not
select blind forward inputs, topology, routes, edges, masks, or stable cores.

### Current legacy one-click stage order

The executable `scripts/build_coflowdock_all_pt.py` currently runs, unless a
stage is explicitly skipped:

| Order | Stage | Primary output / role | Current source semantics |
|---:|---|---|---|
| 1 | `raw_preflight` | raw CSV/JSON and accepted-ID list | Reads apo, holo and one heuristically selected ligand SDF. |
| 2 | `base_cache` | `graph.pt`, `meta.json`, `qc.json`, CoFlow v0.4 core/extra sidecars | Builds apo graph, ligand graph/seed/projection, apo-holo mapping and target bridges in one sample function. |
| 3 | `legacy_inputs` | apo-frame holo ligand SDF, aligned holo protein PDB, mutated `meta.json` | Re-exposes target structures under legacy producer keys. |
| 4 | `protein_esm` | `protein_esm_sidecar.pt` | Protein sequence/graph-aligned representation. |
| 5 | `protein_atom_static` | `protein_atom_static.pt` | Reads `input_protein_pdb` (apo path). |
| 6 | `protein_flex_topology` | `protein_flex_topology_sidecar.pt` | Default selection is protein-only/all-valid; ligand target geometry remains present for labels/diagnostics. |
| 7 | `rdkit_torsion` | paired `rdkit_torsion_sidecar.pt` and `ligand_rdkit_min_energy_sidecar.pt` | Identity chemistry source plus graph crystal/rotor schema; the pair has the strongest current cross-file validator. |
| 8 | `energy` | `energy_sidecar.pt` | Reads apo protein plus legacy `input_ligand_sdf`, which currently denotes aligned holo-target ligand geometry. |
| 9 | `interaction` | `interaction_sidecar.pt` | Reads aligned holo protein and aligned holo ligand as interaction labels. |
| 10 | `coflow_v05` | endpoint, region/mechanism and path-probe sidecars | Derived from graph, alignment/bridge, flex topology and loss masks. |

This table describes the current producer chain; it is not the approved V2
order. In V2, each field must additionally declare `identity`, `forward`,
`state-construction`, `target`, `diagnostic`, or `oracle-only` role.

### Initial issue ledger

| ID | Evidence state | Scope | Finding | Evidence / missing evidence | V2 requirement |
|---|---|---|---|---|---|
| `DATA-001` | `CONFIRMED_RUNTIME` from canonical server audit record; local raw/PT unavailable | `CONTRACT_HARDENING` | The two recovered roots contain 6,358/6,358 ligand records that fail source and graph sanitization with neutral tetravalent nitrogen. Training-readable recovery is not valid chemical identity recovery. | `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`; server artifacts must be retained/rechecked. | Do not guess charge and do not promote recovered chemistry into V2 identity. Recover from authoritative raw chemistry or exclude with a reason code. |
| `DATA-002` | `CONFIRMED_RUNTIME` from canonical server audit record | `CONTRACT_HARDENING` | The clean RDKit-seed admission set excluded 206 samples: 87 XYZ/theta mismatches, 105 zero-conformer, 6 finite-energy failures, and 8 non-one-hot bond records. | `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`, `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`; local PTs unavailable. | Preserve categories separately. V2 must not collapse them into one generic invalid class. |
| `DATA-003` | `CANDIDATE` design requirement | `CONTRACT_HARDENING` | AIDocking V2 identity/target physical split and exact atom mapping are not yet frozen in the current production contract. | Requires RAW/AIDocking feasibility audit and builder trace. | Freeze `ligand_identity`, `ligand_holo_target`, apo/holo protein identity, mapping UID, and provenance before PT schema freeze. |
| `DATA-004` | `HYPOTHESIS_REQUIRING_EXPERIMENT` | `CONTRACT_HARDENING` | APObind CCD recovery and raw-apo suitability for current protein supervision are not established for the complete dataset. | Need full feasibility counts and failure taxonomy from authoritative RAW/mmCIF sources. | Do not infer target CCD from protein PDB HETATM presence. Do not replace `apo_added` with raw apo without mapping/chi/frame coverage evidence. |
| `DATA-005` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | Existing paired RDKit seed/torsion publication improves synchronization but validates against the legacy graph torsion schema; internal agreement does not prove chemical correctness. | `scripts/build_rdkit_torsion_sidecar.py` and current graph contract. | PT V2 must have one authoritative topology UID shared by graph, canonical seed, torsion targets, loader, and audit. |
| `DATA-006` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; V2 admission blocker | The current raw preflight hard-fail set excludes `lig_sanitize_fail`, `lig_multi_fragment`, `lig_mol_n_not_1`, and `apo_holo_low_ca_key_overlap`. Such samples can enter the base-cache accepted-ID list when the training reader succeeds. | `scripts/audit_raw_pt_inputs.py:304-325,379-414`. | Define a separate V2 identity-admission policy. Training-readable is not sufficient evidence of chemically valid identity or supervision mapping. |
| `DATA-007` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; V2 identity blocker | RAW discovery prefers `ligand.sdf` but otherwise silently selects the first ligand-named/first SDF. Apo/holo filenames also use aliases. Multiple candidate files therefore have no explicit identity decision or ambiguity failure. | `multiflowdock/coflowdock/apo2mol.py:100-150`; `scripts/audit_raw_pt_inputs.py:43-48`. | AIDocking V2 must require explicit filenames and provenance, or fail on ambiguity. It must not guess which SDF is ligand identity/target. |
| `DATA-008` | `CONFIRMED_CODE` | V2 build blocker | Base-cache sample publication is not transactional. The directory is created first, `graph.pt` is saved before six CoFlow sidecars and QC/meta, and a no-overwrite rerun treats any existing `graph.pt` as an already-built sample. A crash after graph publication can therefore leave a half-published sample; if QC is absent, the skip path fabricates `{"ok": true, "code": "EXISTS"}`. | `scripts/build_coflowdock_apo2mol_cache.py:488-497,655-686`. | Build into a per-sample staging directory, validate the complete artifact set, then atomically publish a completion manifest/directory. Never use `graph.pt` existence alone as completion. |
| `DATA-009` | `CONFIRMED_CODE` | V2 build blocker | `save_graph()` writes `graph.pt` directly; on any torch-save exception it writes a `.pkl` fallback, but the caller ignores the returned filename and records `meta["graph_file"] = "graph.pt"`. | `multiflowdock/utils/serialize.py:5-20`; `scripts/build_coflowdock_apo2mol_cache.py:655-657`. | PT V2 must use one mandatory serialization format, atomic save, post-save load/hash validation, and no silent format fallback. |
| `DATA-010` | `CONFIRMED_CODE` | V2 build blocker | ESM and paired RDKit publication are atomic/staged, but protein-atom, flex-topology, energy, interaction and the three v05 sidecars use direct `torch.save`. The v05 triple is written sequentially and is not an atomic set. | `scripts/build_protein_atom_static.py:182-183`; `build_protein_flex_topology_sidecar.py:158-159`; `build_energy_sidecar_v2.py:147-148`; `build_interaction_sidecar_v1_preparecache_compatible_v1_2.py:201-202`; `build_coflowdock_pt_v05_sidecars.py:256-259`. | Every V2 producer must stage, reload/validate, hash and atomically publish. Multi-file products need one generation UID and completion manifest/rollback. |
| `DATA-011` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; V2 verification blocker | The one-click post-stage verifier checks only file existence/count for every stage except the paired RDKit contract. A corrupt, stale or wrong-schema PT can satisfy the “complete” report. | `scripts/build_coflowdock_all_pt.py:143-174,255-276`. | V2 completion must run schema/content/UID/hash validators for every artifact, not presence checks. |
| `DATA-012` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; train/load ambiguity | Dataset loading silently ignores missing/unreadable optional sidecars and merges all sidecar fields into one `sidecar_` namespace with first occurrence winning. The winning producer depends on requested sidecar order; no collision error or per-key provenance is retained. | `multiflowdock/data/cache_dataset.py:303-325,451-480`. Current trainer makes its main six sidecars strict, but optional CoFlow behavior remains mode-dependent. | PT V2 loader must validate a root/schema manifest, preserve producer namespaces or prove collision equality, and fail on unapproved missing/colliding fields. |
| `DATA-013` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; torsion schema ambiguity | Loader torsion canonicalization converts missing/malformed rotatable bonds to an empty tensor and may silently emit empty rotating groups for a nonzero torsion count. Collate also creates default/fill tensors for missing legacy torsion fields. | `multiflowdock/data/cache_dataset.py:202-258`; `multiflowdock/data/collate.py:173-285`. | V2 strict mode must reject malformed topology. Compatibility fallback may exist only in an explicitly named legacy adapter with counters. |
| `DATA-014` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; semantic naming blocker | `input_ligand_sdf` is mutated by the legacy-input stage to mean the holo ligand transformed into the apo frame. Flex labels, energy and interaction producers then consume that key for different target roles. The name does not distinguish chemical identity, seed, or holo target. | `scripts/coflowdock_prepare_legacy_inputs.py:97-133`; producer reads in flex/energy/interaction builders. | AIDocking/PT V2 must use physically distinct `ligand_identity` and `ligand_holo_target` references with role-specific consumers. No generic mutable ligand path key. |
| `DATA-015` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | Base metadata primarily records absolute source paths and mutable derived paths; a complete content-addressed RAW-to-sample provenance graph is not the admission authority. | `scripts/build_coflowdock_apo2mol_cache.py:498-510,655-686`. | Store source hashes, dataset/release/sample IDs, parser/standardization versions, mapping UIDs and producer config hashes. Paths are locations, not identity. |
| `DATA-016` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; reproducibility blocker | The one-click builder does not expose or forward the base-cache seed/projection/anchor protocol arguments. The base stage therefore relies on hidden defaults such as `seed_source=etkdg`, projection random/refinement counts and anchor settings, while the command only makes the later RDKit sidecar protocol explicit. | `scripts/build_coflowdock_all_pt.py:281-359,404-423`; `scripts/build_coflowdock_apo2mol_cache.py:689-723`. | PT V2 must materialize one resolved build configuration containing every producer argument and hash it into root/sample provenance. Phase-defining defaults cannot remain implicit. |
| `DATA-017` | `CONFIRMED_CODE`; prevalence figures remain external-report evidence | V2 identity blocker | Both historical clean-OpenBabel preparation paths explicitly pass ligand XYZ through OpenBabel bond reperception. XYZ does not preserve the authoritative bond-order/charge/stereo record. | `tools/prepare_apo2mol_clean_obabel.py:128-197`; `tools/prepare_apobind_v3_clean_obabel.py:209-264`. The report's chemistry-change counts require the named P0/P0.5 artifacts before promotion to `CONFIRMED_RUNTIME`. | V2 identity must preserve strict-valid RAW chemistry or use a frozen authoritative recovery. Do not use `clean_obabel` chemistry as V2 authority. |
| `DATA-018` | `CONFIRMED_CODE` | V2 blind-input blocker | The APObind preparation path hard-codes `<ID>_apo_added.pdb`, while the generic raw locator otherwise prefers `<ID>_protein.pdb`; on APObind RAW this may denote holo protein. | `tools/prepare_apobind_v3_clean_obabel.py:295-297`; `multiflowdock/io.py:11-40`. Provenance and full raw-apo feasibility counts remain runtime evidence. | Use dataset-specific explicit RAW readers. V2 APObind input must name raw apo directly and fail on absence/ambiguity; no `apo_added` or generic protein-name fallback. |
| `DATA-019` | `CONFIRMED_CODE` | V2 input/target-separation blocker | The current ligand reader requires a conformer, and `build_ligand_graph()` reads that conformer into `lig_atom_pos_crystal`; the base graph therefore cannot be built from chemistry identity alone. | `multiflowdock/io.py:81-112`; `multiflowdock/graphs/ligand_graph.py:15-52`. | Add separate identity and target readers/builders. V2 input graph must not contain crystal/projection fields and must build without opening target artifacts. |
| `DATA-020` | `CONFIRMED_CODE` | V2 no-leak blocker for legacy seed/projection production | The legacy base builder passes the crystal-bearing molecule to `choose_seed_mol`; ETKDG candidate selection can rank by rigid/projected RMSD to crystal, and failure can return the input/crystal conformer. | `multiflowdock/builder.py:105-154`; `scripts/build_coflowdock_apo2mol_cache.py:565-577`; `multiflowdock/supervision/project_gt.py:361-449,587-643`. This does not describe the current clean Static sidecar path. | V2 canonical API may accept only identity chemistry plus frozen protocol. Energy selection must be ligand-only and canonical failure must be explicit; Static and Dynamic receive the same canonical source. |
| `DATA-021` | `CONFIRMED_CODE` / missing capability | V2 implementation blocker | Current source has no frozen-manifest/AIDocking-V2/PT-V2 artifact registry, protected-key ownership, strict input-only loader, or V2 production entry. Existing components are legacy cache/sidecar infrastructure. | Repository tree and current one-click path. | Implement only after all three workstream contracts are reconciled; new roots, explicit INPUT/TARGET ownership, cross-artifact UIDs, atomic publication, strict audit and input-only deletion tests are required. |

| `DATA-022` | `CONFIRMED_CODE` and isolated synthetic reproduction | V2 loader blocker | Candidate `StrictV2Loader(mode=TRAINING)` accepts a published sample whose manifest contains only INPUT artifacts and therefore returns an empty target mapping. TRAINING currently means “load any listed TARGET” rather than “require the frozen training artifact set”. | Candidate `multiflowdock/data_v2_candidate/loader.py:54-121`; registry `contracts.py:73-99`. Reproduction accepted identity/source-only publication in TRAINING mode. | The registry/loader contract must declare required artifact types by mode and fail closed before opening payloads. Tests must cover missing manifest entries, not only missing files named by existing entries. |
| `DATA-023` | `CONFIRMED_CODE` and isolated synthetic reproduction | V2 identity/integrity blocker | Candidate publication/loading does not prove equality between manifest `sample_uid` / `source_snapshot_uid` and the same protected fields in `source_metadata`. It also accepts tampered manifest `schema_version`, `producer_protocol` and `payload_keys` because registry validation checks only type/visibility/key collisions and the loader recomputes UID from registry values. | Candidate `contracts.py:73-99`, `loader.py:62-112`, `publish.py:102-123`. Independent tamper reproductions were accepted. | Validate every manifest schema/protocol/dependency field against the registered spec, compare declared payload keys with actual payload keys, and enforce cross-artifact/top-level UID equality. Recompute and verify all relevant UIDs from the validated payload. |
| `DATA-024` | `CONFIRMED_CODE` | V2 collate blocker | Generic candidate collate forms the union of artifact types and silently omits samples that lack a type, producing shorter per-artifact lists and losing batch alignment. It never requires the same mode-specific artifact set for every sample. | Candidate `multiflowdock/data_v2_candidate/collate.py:33-57`. | Fail on per-sample artifact-set mismatch unless a registry-declared optional artifact supplies an explicit aligned sentinel/mask. Every collated artifact output must preserve batch cardinality and sample association. |
| `DATA-025` | `CONFIRMED_CODE`; crash prevalence unmeasured | `CONTRACT_HARDENING` before production publication | Candidate manifest-last publication is invisible to the strict loader until final rename, but a crash after staging-directory rename and before final-manifest rename leaves an invisible final directory that blocks retry. | Candidate `multiflowdock/data_v2_candidate/publish.py:124-140`. | Add an explicit recovery/quarantine policy for incomplete final directories and deterministic retry. Keep no-overwrite semantics for completed generations. |

## Workstream B: Ligand Torsion

### Required contract

```text
ligand identity chemistry
-> fragment/H/charge/stereo policy
-> versioned rotatable-bond selection
-> oriented bond + rotating group + quad + torsion UID
-> canonical conformer pool and selected seed
-> holo atom mapping and crystal target
-> full-vector forward/reverse reachability
-> corruption/target/loss masks
-> inference integration and recenter convention
```

The topology must be derived from ligand identity chemistry, not holo
coordinates. Holo coordinates remain target/audit-only.

### Initial issue ledger

| ID | Evidence state | Scope | Finding | Evidence / missing evidence | V2 requirement |
|---|---|---|---|---|---|
| `TORSION-001` | `CONFIRMED_RUNTIME`, historical and migrated | `CONTRACT_HARDENING` | Legacy v0.1 sidecars mixed `project_custom_pi_minus_rdkit` crystal angles with RDKit-signed pool angles. Existing v0.2 roots were migrated and passed the historical gate. | `coflowdock_training_guidance.md`; `CoFlowDock_FM_Torsion_Target_and_Noise_Semantics.md`. | Never reintroduce v0.1 semantics. PT V2 uses one named signed-angle convention and replay tests. |
| `TORSION-002` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | Rotatable-bond selection depends on a private RDKit attribute and otherwise uses the simplified fallback `[!$(*#*)&!D1]-!@[!$(*#*)&!D1]`. | `multiflowdock/chemistry/ligand.py:9,139`. Actual cache contamination prevalence is unmeasured. | Replace with a public, explicit, versioned and audited heavy-atom rotor protocol; record protocol/RDKit signatures. |
| `TORSION-003` | `CONFIRMED_UPSTREAM` plus user-provided server version | `CONTRACT_HARDENING` | RDKit 2025.09.4 has a known explicit-H Strict-rotor issue later fixed upstream. | Official RDKit PR 9096; server preflight reported 2025.09.4. Exact environment must be re-recorded in the audit artifact. | Derive action rotors on the mapped heavy-atom identity molecule and pin an accepted RDKit/protocol version. Hydrogens must not become action nodes. |
| `TORSION-004` | `CONFIRMED_CODE` | `FULL_DOF_PROMOTION_BLOCKER` for any PT target/reachability path using this updater | NumPy torsion application uses row-vector `v @ R`, while the Torch path uses the standard Rodrigues orientation. The same nominal signed delta is not a proven common convention. | `multiflowdock/geometry/torsion.py:92`; paired +delta unit test required. | Fix or retire the NumPy path before it generates PT V2 targets/audits; require NumPy/Torch/RDKit signed-response agreement. |
| `TORSION-005` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | Canonical generation removes conformers but does not freeze an explicit `AddHs -> ETKDG/FF -> RemoveHs` protocol; behavior can depend on input hydrogen state. | `multiflowdock/chemistry/rdkit_conformer.py:188-189`. | Freeze a temporary-H conformer protocol and deterministic heavy-atom remapping. Store hydrogen policy in provenance. |
| `TORSION-006` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | RDKit ETKDG uses `params.numThreads = 0`. Sample-level multiprocessing can therefore oversubscribe the machine. | `multiflowdock/chemistry/rdkit_conformer.py:127`. | PT V2 parallel build must enforce a total CPU budget, normally worker-level parallelism with RDKit internal threads set to one. |
| `TORSION-007` | `CONFIRMED_CODE` | `CONTRACT_HARDENING` | Current dynamic sidecar matching key canonicalizes bond+quad but does not identify root/fragment/complete rotating-group membership. | `multiflowdock/train/trainer_se3torsion_fm.py:3100`. | Define a torsion UID over oriented bond, rotating group, quad, fragment/root, atom-map UID, and protocol version. |
| `TORSION-008` | `HYPOTHESIS_REQUIRING_EXPERIMENT` | `FULL_DOF_PROMOTION_BLOCKER` | Historical single-torsion replay does not establish that the complete vector of coupled/nested torsions reconstructs the selected seed or target, is order-stable, and reverses consistently. | Need full-vector forward/reverse/order audit on a fixed manifest and then all admitted samples. | Record rigid-only and torsion+rigid reachable RMSD, forward/reverse replay error, order sensitivity, centroid shift, chirality and geometry validity. |
| `TORSION-009` | `HYPOTHESIS_REQUIRING_EXPERIMENT` | `FULL_DOF_PROMOTION_BLOCKER` | The fraction of ligands whose crystal conformer is poorly reachable from the canonical protocol minimum under the existing ligand DOFs is unknown. | Requires symmetry-aware atom mapping and full-data reachability distributions. | Do not add new DOFs before measuring. Keep crystal as target; classify high-error causes and decide exclusion/curriculum policy from evidence. |
| `TORSION-010` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; V2 cross-artifact identity blocker | The current pair validator and Dynamic alignment prove only rotatable bond plus dihedral quad identity. They do not compare complete rotating-group membership, root/fragment ownership or axis-sign metadata, so two action schemas can match while rotating different atoms. | `multiflowdock/chemistry/rdkit_seed_contract.py:145-147,222-230`; `multiflowdock/train/trainer_se3torsion_fm.py:3100,3280-3289`. | A V2 torsion UID and strict validator must cover the complete action definition, not only bond+quad. No index fallback in strict V2 mode. |
| `TORSION-011` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; training/inference seed-semantics blocker | The compatibility-named RDKit `fullpose` repair path is angle-only. It samples sidecar torsion angles, forms `theta_pool - theta_crystal`, and applies those torsion deltas to `lig_pos_gt`; it does not use the actual canonical RDKit XYZ as the Dynamic initial pose. Crystal bond lengths/angles therefore remain in the corrupted state. | `multiflowdock/train/trainer_se3torsion_fm.py:3349-3353`; `multiflowdock/fm/se3torsion_fm.py:670-675`. | Rename/document the legacy behavior accurately. V2 must explicitly choose and test either canonical-XYZ initialization or angle-only crystal-geometry corruption, and make training/inference use the same declared source. |
| `TORSION-012` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; silent action-validity risk | The Torch torsion integrator silently skips a near-zero axis or an empty rotating group, while the main torsion loss can remain valid unless an upstream mask catches the condition. | `multiflowdock/geometry/torsion_torch.py:64-70`; `multiflowdock/train/trainer_se3torsion_fm.py:13415-13431`. | V2 topology validation must reject impossible actions before training and emit per-torsion action-valid counters/masks. A requested nonzero action must not silently become a no-op teacher. |
| `TORSION-013` | `CONFIRMED_CODE` | `CONTRACT_HARDENING`; PT target-generation blocker | The legacy projection helper measures `crystal - seed` with RDKit but applies it through the NumPy row-vector updater whose positive angle is opposite to the Torch Rodrigues convention. Reusing the projector unchanged is unsafe. | `multiflowdock/supervision/project_gt.py:290-299,728-729`; `multiflowdock/geometry/torsion.py:5-17,92`. | Before any PT V2 projection/reachability production, patch or retire the NumPy updater and pass paired NumPy/Torch/RDKit single- and multi-torsion signed replay tests. |

| `TORSION-014` | `CONFIRMED_CODE` | V2 multi-sample collate blocker | Candidate torsion collate offsets parent indices by `action_base` but concatenates each sample's local `apply_order` unchanged. Two nonempty samples therefore produce duplicate order values rather than one batched permutation. Atom counts are not supplied, so per-sample atom-index bounds cannot be checked. | Candidate `multiflowdock/data/torsion_v2_adapter.py:110-179`, especially `:153-161`. Existing synthetic collate test did not exercise two nonzero-action samples. | Offset apply order consistently (or represent order per sample explicitly), accept atom counts, validate local bounds before offsetting, and add two-sample nested/disjoint round-trip tests. |
| `TORSION-015` | `CONFIRMED_CODE` | V2 topology/UID integrity blocker | Candidate payload and strict topology validators check shapes/basic membership but do not recompute action/topology UIDs, validate the pinned schema/protocol signature, prove parent acyclicity/depth/order consistency, or fully bounds-check quads/groups and their axis/group relation. Out-of-range group indices can be skipped by the hydrogen check. | Candidate `multiflowdock/data/torsion_v2_adapter.py:43-78`; `multiflowdock/chemistry/torsion_v2/validator.py:32-76`; UID builders in `schema.py:178-206`. | One strict validator must take atom count plus authoritative identity/mapping/protocol, recompute all UIDs, validate the action forest/order and all bounds/relations, and reject any mismatch before loader/collate/training use. |
| `TORSION-016` | `CONFIRMED_CODE`; dataset prevalence requires experiment | `CONTRACT_HARDENING` | Canonical conformer selection minimizes energy across every finite row before checking optimizer status. A nonconverged lower-energy row can be selected and make the sample fail even when a converged finite conformer exists. | Candidate `multiflowdock/chemistry/torsion_v2/conformer.py:167-211`. | Freeze and test an explicit policy: normally select minimum energy among converged finite candidates; separately report the no-converged-candidate case and any approved fallback. Measure impact on the fixed manifest. |
| `TORSION-017` | `CONFIRMED_CODE` | Cross-workstream integration blocker | Candidate collate output retains topology UID but drops per-sample identity UID, mapping UID and protocol signature, preventing the future generic Data V2 collator/loader from proving graph/seed/torsion identity after batching. | Candidate `multiflowdock/data/torsion_v2_adapter.py:159-179`. | Preserve the complete per-sample identity/mapping/protocol/topology chain in the adapter output and validate it against Data V2 ownership; do not invent a second generic registry. |

## Workstream C: Protein Degrees Of Freedom

### Required contract

```text
apo/holo residue and atom identity mapping
-> chi topology and validity
-> residue-frame and chi targets
-> corruption and masks
-> context set versus supervision set versus action set
-> decoder proposals
-> de-duplicated coordinate integration
-> continuity/geometry/cumulative-cap validation
```

### Initial issue ledger

| ID | Evidence state | Scope | Finding | Evidence / missing evidence | V2 requirement |
|---|---|---|---|---|---|
| `PROTEIN-001` | `CONFIRMED_CODE` by prior canonical audit | `FULL_DOF_PROMOTION_BLOCKER`, not by itself a PT-publication blocker | `res_chi_update_all` has a head/loss path but is not established as a coordinate-integrated freedom in the audited iterative path. The former domain-like coarse response outputs are covered separately by the deletion decision in `PROTEIN-006`. | `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`; direct re-audit must cover every sampling entry. | PT V2 may store explicit-mask all-residue chi endpoint labels as `TARGET_ONLY`. Do not encode “closed-loop full DOF” in PT/model claims or expose those labels to blind input; coordinate integration still requires a separate promotion gate. |
| `PROTEIN-002` | `HYPOTHESIS_REQUIRING_EXPERIMENT` / design gate | `FULL_DOF_PROMOTION_BLOCKER`, not by itself a PT-publication blocker | Local/all-residue chi duplication, frame/chi order, peptide continuity and protein Euler/Heun semantics remain unresolved. Coarse/full-residue overlap is removed from V2 design scope by `PROTEIN-006`. | Compare only designs that exclude the retired coarse response path. | Freeze the endpoint target/mask/provenance contract without pretending to freeze runtime action scope or order. Select and validate one integration design before enabling these outputs in closed-loop Dynamic inference. |
| `PROTEIN-003` | `CONFIRMED_CODE` by prior canonical audit | `CLOSED_LOOP_EVAL_BLOCKER` | Blind stable-core selection can consume holo-derived masks in the audited path. | `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`; exact active sampling entries require re-audit. | V2 may store holo deformation for labels/audit, but blind stable-core/action selection must be apo-only. |
| `PROTEIN-004` | `HYPOTHESIS_REQUIRING_EXPERIMENT` | `CONTRACT_HARDENING` | RAW apo may not preserve the residue/atom coverage and mapping needed for current chi, frame, CoFlow path and local-interface targets. | Need full raw-apo feasibility counts, missing-residue/atom taxonomy and mapping quality. | Freeze an apo/holo mapping policy and explicit validity masks before protein PT V2 production. |
| `PROTEIN-005` | `CONFIRMED_HISTORICAL_CODE_AND_CURRENT_RETIREMENT` | `RESOLVED_CONTRACT_HARDENING` | The former compatibility-named path was not strict low-rank/domain motion: it had no proven shared modes, domain assignment or explicit target-side factorization. The active branch is now deleted. | Historical audit plus current no-lowrank runtime contract. | Keep this only as the scientific reason for retirement; do not reintroduce the old name or semantics into current PT/model claims. |
| `PROTEIN-006` | `CONFIRMED_CODE_AND_OWNER_DECISION` | `RESOLVED_ARCHITECTURE_MIGRATION` | The owner decision to delete `lowrank_res_tr_update` / `lowrank_res_rot_update` has been implemented. PT V2 records `lowrank_domain_motion=RETIRED_NOT_BUILT`; active model/config/loss/runtime paths do not recreate the head. | `multiflowdock/data_v2/pt_builder.py`; `multiflowdock/utils/retired_lowrank_contract.py`; `tools/check_remove_lowrank_contract.py`. | PT V2 must continue to omit coarse-response targets/masks. Retired keys are recognized only by explicit migration/audit code. |
| `PROTEIN-007` | `RESOLVED_CURRENT_CODE` | `RESOLVED_CONTRACT_HARDENING` | The old inert/misleading runtime options were removed from active CLI/YAML/model semantics. Their names remain only in the retired-key allowlist so old checkpoints/configs can be audited explicitly. | `multiflowdock/utils/retired_lowrank_contract.py`; active-source no-lowrank contract. | New configs containing a retired key must fail or enter explicit migration mode; they must never be silently ignored or mapped to full-residue fields. |
| `PROTEIN-008` | `RESOLVED_CURRENT_CODE` | `RESOLVED_SEMANTIC_MISCLASSIFICATION` | The old coarse target was derived from ordinary full-residue targets, so deleting it did not require a PT rebuild solely for that reason. The retained full-residue frame and chi targets remain separate. | Historical target audit plus current PT/runtime no-lowrank contract. | Preserve the retained frame/chi tensors; do not add replacement coarse targets during PT V2 construction. |
| `PROTEIN-009` | `RESOLVED_MIGRATION_CONTRACT` | `CHECKPOINT_MIGRATION_RULE` | Old Dynamic checkpoints may contain retired tensor prefixes. Current migration strips only the allowlisted retired prefixes and then requires strict remaining key/shape agreement. Optimizer/scaler and counters restart; exact Dynamic resume is forbidden. | `multiflowdock/utils/retired_lowrank.py`; trainer migration path; no-lowrank contract checker. | Treat old Dynamic checkpoints as shape-safe weights-migration candidates only. PT-V1 -> PT-V2 is independently a data-distribution migration and also starts a fresh optimizer/scaler run. |

| `PROTEIN-010` | `RESOLVED_STATIC_COMPATIBILITY` | `STATIC_ONLY_COMPATIBILITY_RULE` | The active trainer now has a separately audited Static-only exact path for legacy checkpoints whose retired Dynamic tensors were never optimizer members. This avoids interrupting the current Static run without weakening Dynamic migration rules. | Current trainer `retired_static_exact` audit path and Static training contracts. | Keep the exception restricted to proven Static-only optimizer membership/order/state. Dynamic checkpoint migration remains weights-only with fresh optimizer/scaler. |

## Cross-Workstream Contracts To Freeze

These contracts cannot be decided independently by the three workstreams:

1. One ligand heavy-atom identity order across graph, seed, holo target,
   torsion topology, interaction labels, energy labels, loader and collate.
2. One protein chain/residue/atom identity map across apo, holo, chi topology,
   residue frames, protein atoms, interactions and CoFlow targets.
3. One provenance graph from RAW inputs through AIDocking V2 and every PT V2
   artifact, with content hashes and producer/protocol versions.
4. One no-leak boundary identifying forward inputs, state construction,
   targets, diagnostics and oracle-only evaluation fields.
5. One missing/invalid policy: fail, exclude, mask, or approved fallback. No
   silent first-wins sidecar collision or silent stale-QC acceptance.
6. One atomic publication and rollback protocol. Paired artifacts cannot be
   published independently when they claim the same seed/topology/mapping.
7. One migration classification for every current checkpoint: exact resume,
   same-shape weights warm start, shape-safe migration, or incompatible.
8. The V2 protein action schema excludes the former domain-like coarse response
   path entirely. Residue-frame and chi motions must not retain hidden coarse
   targets, losses, outputs, optimizer groups, inference updates or metrics.
9. Every frozen contract must pass the non-closed-door research gate: project
   evidence, external primary basis and a fixed-manifest CoFlowDock experiment.
10. V2 identity has four noninterchangeable layers: stable semantic
    `sample_uid`, exact-source `source_snapshot_uid`, content/protocol/dependency
    addressed `artifact_uid`, and resolved-manifest/config/software `build_uid`.
    No producer may collapse these into one content hash or silently change
    sample identity when a builder/schema changes.
11. Generic V2 registry, INPUT/TARGET ownership, UID framework, atomic publish,
    strict loader and collate orchestration belong to the data workstream.
    Torsion owns only torsion payload/schema/action UID/validators/adapters and
    replay. Protein owns its payload/deletion/migration contracts. A missing
    generic interface is represented by a minimal protocol/stub, not a second
    global implementation.

## V2 Readiness Gates

V2 production remains unauthorized until every gate is checked here and in
its canonical owner.

| Gate | Current state | Required evidence |
|---|---|---|
| Three read-only audits completed and reconciled | `PARTIAL_RECONCILIATION_CURRENT_CODE_REAUDIT` | Earlier reports are recorded; current code/primary-source reconciliation remains open for the PT-specific questions. |
| AIDocking V2 identity/provenance contract frozen | `FULL_PUBLISHED_SERVER_VERIFIED` | Manifest-6 formal roots: Apo2Mol 24,590/24,590 and APObind 10,514/10,514. PT must consume these immutable roots without reopening RAW authority. |
| Ligand torsion V2 contract frozen | `IMPLEMENTED_BOUNDED_VERIFIED_FULL_AUDIT_PENDING` | Schema/action/replay tests and fixed16 evidence exist; full-manifest prevalence and resolved protocol binding remain pending. |
| Protein DOF V2 contract frozen | `IMPLEMENTED_BOUNDED_VERIFIED_FULL_AUDIT_PENDING` | Mapping/altloc/symmetry/mask fixes and fixed16 replay evidence exist; full-manifest coverage/continuity remains pending. |
| No-leak matrix passed | `IMPLEMENTED_BOUNDED_VERIFIED_PT_HARDENING_PENDING` | Input-only target-open count is zero in server smoke; target coordinate-carrier and explicit order mapping still require final PT contracts. |
| Compatibility/migration matrix frozen | `PARTIAL` | V1 sample naming/model tensor compatibility is preserved; PT-V1 -> PT-V2 remains weights-only with fresh optimizer/scaler, and a real old-model PT-V2 forward is pending. |
| Small deterministic V2 build passed | `RUN_PASS` | Synthetic end-to-end and real Apo2Mol fixed16 publication/strict-loader gates passed. |
| Loader/collate/model smoke passed | `PARTIAL_RUN_PASS` | Strict loader/collate passed bounded server gates; mixed APObind plus real old-model full forward remains pending. |
| Full-manifest V2 audit passed | `NOT_READY` | Coverage, exclusions, identity, mapping, replay and protocol uniformity. |
| Non-closed-door research basis reconciled | `PARTIAL` | Existing reports provide candidates; current PT/torsion/protein questions still require explicit primary-source cross-check. |

## Feedback Intake Template

### Isolated external-review rule

The three external GPT reviews are deliberately siloed:

- the data-chain reviewer audits only RAW, AIDocking V2, PT production,
  provenance, identity/mapping artifacts, publication and loading contracts;
- the ligand-torsion reviewer audits only ligand identity, hydrogen/rotor/
  group/quad/sign conventions, canonical conformers, torsion targets and
  torsion integration;
- the protein-DOF reviewer audits only protein mapping, chi/residue-frame
  targets, masks, decoder actions and protein coordinate integration.

An external reviewer must not redesign another workstream, assign global
severity, authorize V2 production or decide cross-workstream compatibility.
It reports local evidence and local requirements only. This ledger performs
deduplication and conflict resolution; the primary Codex audit freezes the
cross-workstream contract.

Every external GPT report or new experiment must be entered first in this
format:

```text
Report ID / date / source version:
Workstream:
Claim:
Proposed severity:
Code files and exact lines:
Runtime artifact and path/hash:
Reproduction:
Affected producer/consumer:
Checkpoint/PT impact:
No-leak impact:
What remains unconfirmed:
Decision: candidate / accepted / rejected / needs experiment
Ledger IDs changed:
```

If reports conflict, no contract is frozen until the current executable path
or a controlled experiment resolves the conflict.

## External Report Register

### DATA-REPORT-001 — MultiFlowDock163 complete data-chain plan

Source: `CoFlowDock_RAW_AIDockingV2_PTV2_Final_Complete_Plan_With_Confirmed_Issues_MultiFlowDock163_20260803.md`.

Accepted after local code cross-check:

- the OpenBabel chemistry-reperception path (`DATA-017`);
- APObind `apo_added` and generic locator ambiguity (`DATA-018`);
- the conformer-required reader and mixed graph target (`DATA-019`);
- target-informed legacy seed selection/fallback (`DATA-020`);
- the absence of a complete V2 production/input-only contract (`DATA-021`);
- its proposed manifest, INPUT/TARGET separation, UID ownership, strict failure,
  staged publication and smoke-before-full-build direction.

Not yet accepted as frozen fact or implementation authority:

1. The report's P0/P0.5 population counts are not locally reverified because
   their raw TSV/JSON artifacts were not supplied with the report.
2. Its statement that `project_crystal_to_reachable()` can be reused unchanged
   conflicts with `TORSION-004`; the NumPy signed update must be fixed/retired
   and replayed before any V2 projection production.
3. Its conclusion that investigation is complete and implementation is the
   immediate next step is rejected. Ligand-torsion and protein-DOF gates remain
   `NOT_READY`.
4. `AddHs -> ETKDG/FF -> RemoveHs`, exact rotor semantics, 20-worker default,
   fixed keep counts and zero canonical failures remain proposed contracts, not
   owner-frozen facts.
5. The report retains `protein_global_motion` target/eligibility concepts. The
   V2 owner decision deletes the lowrank/domain-like coarse response path;
   stable-core fields may remain only for alignment/validity roles proven by
   the protein audit, not as a hidden replacement coarse-motion objective.
6. Directory-level `os.replace` is only part of publication correctness. The
   implementation must also prove same-filesystem staging, behavior when a
   final directory already exists, crash recovery and manifest-last visibility.

### TORSION-REPORT-001 — Ligand torsion V2 audit and migration plan

Source: `MultiFlowDock_Torsion_V2_Audit_and_PT_V2_Migration_Plan.md`.

Accepted after local code and upstream cross-check:

- private/fallback rotor selection is not an acceptable frozen V2 protocol
  (`TORSION-002`);
- the current RDKit 2025.09.4 environment predates the upstream Strict-rotor
  SMARTS correction released in 2025.09.6, so explicit-H prevalence must be
  audited rather than assumed (`TORSION-003`);
- NumPy/Torch signed rotation parity is broken for the same nominal positive
  delta (`TORSION-004`, `TORSION-013`);
- current pair matching does not prove complete action identity
  (`TORSION-010`);
- current `fullpose` repair is angle-only rather than canonical-XYZ pose
  initialization (`TORSION-011`);
- a full-vector reachability audit is required before adding any new ligand
  freedom or declaring the canonical seed reachable (`TORSION-008/009`).

Not yet accepted as frozen protocol:

1. The exact explicit rotor exclusion SMARTS/rules. RDKit Strict excludes
   classes such as amide and ester bonds, but the project still needs a public,
   versioned action-enumeration implementation and fixed-manifest comparison.
2. The proposed root-fragment centrality/ranking policy. It must pass atom-
   renumbering invariance and preserve the data workstream's fragment policy;
   the torsion reviewer cannot decide dataset fragment inclusion.
3. Geometry-dependent quad selection. The report must separate a topology-
   stable quad identity from per-conformer geometric validity, or prove why a
   canonical-seed-dependent quad belongs in the topology UID.
4. Arbitrary-order equality for nested torsions. Laminar groups make this a
   plausible testable contract, not a fact; paired execution orders and inverse
   replay must establish the tolerance.
5. Full automorphism storage and symmetry-aware RMSD implementation. It must
   be bounded, stereo/chemistry constrained and measured for cost before being
   required in every PT.
6. `AddHs -> ETKDG/FF -> RemoveHs` is a candidate conformer protocol, not yet
   frozen. Heavy-atom order/stereo/charge preservation and deterministic replay
   must be shown.
7. No production topology or PT builder migration is authorized from this
   report alone. The next deliverable is a read-only audit/contract-test ZIP.

### PROTEIN-REPORT-001 — Lowrank/domain-like path deletion plan

Source: `MultiFlowDock_Remove_LowRank_DomainMotion_Verified_Implementation_Plan_2026-08-03.md`.

Accepted after local code cross-check:

- the path is a second per-residue coarse-response head, not a proved low-rank
  factorization or learned domain decomposition (`PROTEIN-005/008`);
- its enable/mix/hidden/zero-init configuration is inert or misleading in the
  current strict decoder path (`PROTEIN-007`);
- it has a nonzero trainable head and loss route but no identified coordinate
  integration consumer (`PROTEIN-009`);
- deleting it must preserve fullres residue-frame and all-residue chi targets;
- no PT rebuild is needed solely for deletion because its target is derived at
  training time from the ordinary fullres target;
- old Dynamic checkpoints require shape-safe weights migration and fresh
  optimizer/scaler, not exact resume.

Corrections imposed on the implementation plan:

1. Do not invent a mandatory converted-checkpoint format as the primary path.
   The existing shape-safe loader already skips deleted old keys and marks the
   load partial. Add an explicit allowlist audit for only the retired prefixes.
2. Do not change the global `checkpoint_format` or add an architecture ID
   unless every current launcher/loader consumer is updated and contract-tested.
   A scoped runtime capability marker is preferable but remains optional.
3. Historical checkpoints and logs remain immutable evidence. Removing active
   dashboard production fields must not delete or rewrite historical artifacts.
4. Exact parameter/tensor counts quoted from the external archive remain
   unverified until the delivered ZIP includes a reproducible before/after
   inventory on the current project configuration.
5. The implementation ZIP must contain only the lowrank/domain-like deletion;
   it must not redesign chi, residue frames, stable core, PT mapping or torsion.

### CANDIDATE-REVIEW-001 — First three code candidates

Locally verified common source baseline:

```text
sha256 = 8e7e13cfe057f7d939e8b961ac5c9df27e08e3118f05592d800b8c0db125ccc3
displayed filename = MultiFlowDock.zip
```

Candidate archive verification:

| Candidate | SHA256 | Packaging | Code decision |
|---|---|---|---|
| Data V2 | `3a99705154db18f0bc6f8e912ea64610995993b451d6364ddbad3edbdd64fd90` | Verified; isolated additions, no legacy/default source mutation | `REVISE`, not mergeable (`DATA-022`–`DATA-025`) |
| Torsion V2 Rev2 | `507ed006c66dc55a9fc152c2c52e19eb0f200e9cf09e3fa0a3e928f56396edb4` | Verified; cache/bytecode removed, change manifest/diff present | `REVISE`, not mergeable (`TORSION-014`–`TORSION-017`) |
| RemoveLowRank Rev2 | `1ede0a25106562e3c54e337721adb51bcd9ae7ec1480edddc3ed693264ffd2a1` | Verified; declared production diff and evidence present | Core deletion `CONDITIONALLY_ACCEPTED`; merge/sync held by `PROTEIN-010` and missing real Dynamic checkpoint/GPU-e3nn validation |

Independent runtime limits are explicit: the local Windows environment used
for this review did not provide one interpreter containing the complete
PyTorch/e3nn/pytest stack, so submitted RUN_PASS logs were inspected but not
promoted to independently rerun server results. The Data contract failures
were nevertheless reproduced with isolated deterministic payloads; the
Torsion collate/validator defects are direct executable-code facts. No candidate
was copied into the main tree during this review.

## Next External Assignments

The next round is intentionally asymmetric:

1. **Protein reviewer:** may implement the already frozen lowrank/domain-like
   deletion now, as a complete-project ZIP. This is a code migration, not a PT
   build and not an exact-resume continuation.
2. **Torsion reviewer:** must deliver one comprehensive ZIP containing the
   read-only audit, contract tests, a versioned opt-in V2 torsion candidate and
   the paired NumPy sign correction when proven. It may not silently switch the
   legacy/default PT topology or run full production.
3. **Data reviewer:** must deliver one comprehensive ZIP containing the P0
   feasibility auditor, source artifact manifest, isolated data-only V2
   foundation, strict loader and deterministic mini-build tests. It may not run
   full AIDocking V2/PT V2 production or decide torsion/protein action semantics.

Every code delivery must include the complete project tree as a ZIP, a SHA256
file, a modification record, a unified diff, exact validation output, and a
statement of checkpoint/state-dict/PT compatibility. A ZIP is only a candidate:
the primary Codex audit extracts it separately, verifies provenance and diffs,
runs the applicable contracts, and either accepts selected changes into the
main project or returns a precise revision request. Direct overwrite of the
main project is forbidden.

Each delivery additionally requires `CHANGE_SCOPE_MANIFEST.md`, per-test truth
states (`RUN_PASS`, `RUN_FAIL`, `NOT_RUN_MISSING_DEPENDENCY`,
`NOT_RUN_REQUIRES_SERVER_DATA`, or `COMMAND_ONLY_NOT_EXECUTED`), reproduction
status for every coordinator-provided fact, and no unlisted files. Intended
archive labels are DataV2, TorsionV2 and RemoveLowRank specific; any web-added
filename suffix is ignored once SHA256 is verified.

## Change Log

### 2026-08-03

- Created the persistent V2 prebuild ledger by explicit project-owner request.
- Registered the three required workstreams and cross-workstream gates.
- Imported only findings already supported by current code, canonical runtime
  records, or authoritative upstream evidence; prevalence claims without full
  artifacts remain hypotheses.
- Kept V2 production unauthorized and prohibited legacy PT overwrite or
  mid-run PT substitution.
- Completed the first code-grounded Workstream-A producer/loader pass.
- Registered non-transactional sample publication, direct sidecar writes,
  presence-only verification, ambiguous RAW file selection, overloaded legacy
  ligand-path semantics, silent optional/collision loading and torsion fallback
  canonicalization as confirmed V2 contract defects.
- Locally verified the supplied common source archive and all three candidate
  hashes, then reviewed each candidate in an isolated extraction.
- Rejected the first Data V2 and Torsion V2 candidates pending strict
  mode/artifact, manifest/UID, batch-alignment, action-validation and
  multi-sample-collation fixes.
- Conditionally accepted the narrow RemoveLowRank deletion scope, while holding
  merge/sync because its blanket fresh-start migration also affects unfinished
  Static-only exact resumes and real Dynamic/GPU-e3nn migration smoke is absent.
- Confirmed that the current one-click command leaves base seed/projection/
  anchor protocol values implicit; V2 requires a fully resolved and hashed
  build configuration.
- Registered the owner decision to delete the V2 lowrank/domain-like coarse
  response path across PT, model, loss, optimizer, logging and inference.
- Reconciled `DATA-REPORT-001`: promoted five locally verified code findings,
  retained its server counts as unverified external evidence, and rejected its
  implementation-ready claim until torsion/protein gates pass.
- Froze the external-review topology as three isolated vertical audits. Cross-
  workstream decisions remain centralized in this ledger.
- Reconciled the torsion and lowrank/domain-like external plans against current
  code. Added complete-action UID, angle-only `fullpose`, silent torsion no-op,
  inert lowrank configuration, mean-broadcast target and checkpoint-migration
  findings.
- Authorized three comprehensive candidate ZIPs: data audit plus isolated V2
  foundation, torsion audit plus opt-in V2 candidate, and protein lowrank-path
  deletion. Full V2 production and legacy/default activation remain unauthorized.
- Accepted the coordination-level review that separated sample/source/artifact/
  build UID layers, assigned generic loader/collate ownership exclusively to the
  data workstream, added retired-config migration semantics, and required baseline
  reproduction plus change/test truth manifests. Bound all three external tasks
  to the owner-provided archive hash; the archive label `166` remains nonsemantic
  and the hash is pending local verification.
