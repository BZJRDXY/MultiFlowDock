# MultiFlowDock Static Trunk：RDKit 最低能量 Canonical Seed 实施修改记录

**实施对象：** 用户上传的 `MultiFlowDock(138).zip`  
**实施日期：** 2026-07-29  
**修改性质：** Static Trunk ligand seed 输入契约修复；当前 Dynamic / Decoder / StateFlow / CoFlow 的 legacy seed 与去噪分布保持不变。  
**设计依据：** `STATIC_TRUNK_RDKIT_MIN_ENERGY_SEED_DESIGN_PLAN_20260729.md`

---

## 0. 主项目复审后的修订边界

- 旧 graph-seed Static V5 已由用户手动停止并保留为 baseline；不得在原输出目录 exact resume 时切换 seed 分布。
- RDKit 最低能量 seed 只通过
  `configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml`
  显式启用，并必须使用新输出目录做 matched migration experiment。
- 2026-07-29 四根审计覆盖 37,730/37,730 个 complex：原始 ligand SDF 全部存在；抽样 512 个的 graph/SDF atom order 与 torsion topology 全部一致。`2y2n`、`3m1s` 仅是旧 MMFF pool energy 非有限。
- recovered 两根的旧 torsion pool 分别有 1,232/1,235、5,117/5,123 个 crystal fallback，因此旧 `rdkit_torsion_sidecar.pt` 保持不变，不能作为 clean canonical 的来源。
- 四个旧根改为新建 `rdkit_min_energy_seed_pool_v1.pt` 与 `ligand_rdkit_min_energy_sidecar.pt`。二者由同一次 conformer-pool 生成；共享验证器会核对 generation UID、pool signature、canonical UID、能量最小值、graph atom/torsion identity、XYZ/theta、protocol signature 与 RDKit version。
- `mmff_or_uff` 是 molecule-level fallback：有 MMFF 参数则整池 MMFF94s，否则整池 UFF；同一 pool 内禁止混合能量尺度。
- collate 按单个样本校验 atom count、shape、finite energy 和 validity，禁止通过 batch 总原子数“碰巧相等”掩盖错位。
- builder 以 pair 方式原子发布；正式 clean build 使用 `--require_canonical_valid`，任何 invalid canonical 都令命令非零退出。
- builder 默认拒绝覆盖已存在但不完整/不兼容的目标 pair；只有显式
  `--overwrite` 才允许替换。四根 clean 构建严禁把目标名设为历史
  `rdkit_torsion_sidecar.pt`。
- 首次 4×10 smoke 暴露并修复 graph bond schema 字段名错误：完整键拓扑
  校验必须读取真实缓存字段 `lig_bond_edge_index` /
  `lig_bond_edge_attr`，不是不存在的 `lig_edge_index` /
  `lig_edge_attr`。该失败发生在任何旧 PT 覆盖之前。
- 第二次 smoke 暴露 canonical `float64` energy 与 pool `float32`
  `conf_energy` 直接比较造成的假非最小值。契约现改为先核对 canonical 与
  selected row 的容差一致性，再在 pool 自身的 float32 尺度上验证 selected
  row 是有限能量最小值；不放宽错误 pool-index 的检查。
- 当前 fixed-matched V5 audit 仍使用 graph seed。clean-seed 的效果必须另开评估，不能污染现有基线。

---

## 1. 本次到底解决什么问题

旧数据链中：

```text
ligand
  ↓
graph.pt["lig_atom_pos_seed"]
  ↓
Static Trunk
```

`graph.pt["lig_atom_pos_seed"]` 的历史生成/选择逻辑可能使用 crystal/projected RMSD 来挑选 seed，因此它不是严格的 ligand-only blind canonical conformer。即使 Static Trunk 只读取配体内部距离等刚体不变量，内部构象本身仍可能带有 holo-informed selection 信息。

本次修改新增一条可显式启用的 clean Static 输入：

```text
ligand chemical identity / atom order
        ↓
删除输入 SDF 的所有 3D conformer
        ↓
固定 RDKit ETKDGv3 protocol
        ↓
一次 in-memory conformer pool
        ↓
同一 force-field 能量标尺
        ↓
唯一 finite-energy pool minimum conformer
        ↓
ligand_rdkit_min_energy_sidecar.pt
        ↓
static_lig_atom_pos_seed
        ↓
Static Trunk
```

与此同时，旧的：

```text
graph.pt["lig_atom_pos_seed"]
```

**没有被覆盖、没有被重建、没有被重新解释**，继续作为当前 Dynamic / Decoder / StateFlow / CoFlow 的 legacy seed。

---

## 2. 最终核心合同

### 2.1 两个 PT，但只有一个 conformer 真源

RDKit stage 现在同步生成：

```text
rdkit_torsion_sidecar.pt
ligand_rdkit_min_energy_sidecar.pt
```

但绝不是两个 builder 分别运行 ETKDG。

必须是：

```text
一次函数调用
  ↓
同一个 RDKit Mol
  ↓
同一个 in-memory conformer pool
  ↓
同一个 selected RDKit conf_id
     ├─ torsion/energy pool view → rdkit_torsion_sidecar.pt
     └─ canonical XYZ view      → ligand_rdkit_min_energy_sidecar.pt
```

因此不存在“两个 PT 各自找到一个最低构象”的问题。

### 2.2 Static 与 Dynamic seed 彻底分线

```text
static_lig_atom_pos_seed
→ Static Trunk

lig_atom_pos_seed
→ legacy Dynamic / Decoder / StateFlow / CoFlow
```

这次**禁止**在 Dataset 中全局覆盖 `graph["lig_atom_pos_seed"]`。

### 2.3 “最低能量”的严格含义

本项目现在所说的 canonical minimum 是：

> 在固定 RDKit protocol 生成的有限 conformer pool 内、统一 force-field 能量标尺下的最低 finite-energy conformer。

它不是“分子的物理全局最低能量构象”。

### 2.4 force-field 能量禁止混标尺比较

一个生成过程不会把 MMFF94s 和 UFF 的数值混在同一个 argmin 中。

- `ff_mode=mmff`：所有可比较的 finite energy 都必须来自 MMFF94s；单个失败 candidate 为 invalid energy，不自动改用 UFF。
- `ff_mode=uff`：所有可比较的 finite energy 都来自 UFF。
- `ff_mode=none`：Dynamic pool 可以保持历史兼容，但没有合法 finite-energy canonical minimum，因此 Static canonical seed 标记 invalid。

### 2.5 输入 3D 坐标不参与 canonical 生成

共享 generator 开始时显式：

```python
m = Chem.Mol(mol)
m.RemoveAllConformers()
```

所以输入 SDF 中的 crystal XYZ 不会成为 ETKDG 初始坐标、coord map 或 canonical selection 条件。

canonical selection 禁止使用：

- projected RMSD；
- rigid RMSD；
- crystal torsion distance；
- holo pocket/label；
- crystal coordinate fallback。

### 2.6 `T=0` 是明确支持的正式场景

没有 rotatable torsion 的 ligand 仍然需要 Static 3D geometry。

因此：

```text
T=0
→ 仍生成 RDKit conformer pool
→ 仍选择 finite-energy canonical XYZ
→ Dynamic theta/energy/weight/source pool 保持历史 empty 语义
→ canonical_pool_index = -1
```

不会伪造一个不存在的 torsion pool row 0。

### 2.7 crystal fallback 永远不能冒充 canonical minimum

历史 torsion fallback 仍可为了旧 Dynamic 兼容而保存 crystal theta，但：

```text
canonical_seed_valid = false
```

正式 clean Static 模式禁止回退到：

```text
crystal XYZ
graph.pt legacy seed
```

---

## 3. 新 PT：`ligand_rdkit_min_energy_sidecar.pt`

主要字段：

```text
schema_version = ligand_rdkit_min_energy_seed_v1
complex_id
canonical_seed_valid
canonical_invalid_reason

lig_atom_pos_seed           [A,3]
canonical_theta_rad         [T]
canonical_theta_valid       [T]
canonical_conf_energy
canonical_conf_source
canonical_pool_index
canonical_rdkit_conf_id

canonical_conf_uid
generation_uid
source_pool_signature

atom_count
atom_order_sha256
position_sha256
torsion_sha256
protocol

used_crystal_for_selection = false
used_crystal_fallback      = false
```

不保存整个 `[K,A,3]` conformer pool，只保存 Static 真正需要的一个 canonical `[A,3]`。

---

## 4. 三类身份字段的职责

### `generation_uid`

表示两个 sibling PT 是否属于**同一次构建事务**。

- 每次重新构建可以不同；
- 同一次发布的两个 PT 必须相同。

### `pool_signature`

表示 conformer pool 的确定性内容身份，包含：

- generation protocol；
- ligand atom/bond/stereo ordered fingerprint；
- rotatable-bond / torsion-quads schema；
- theta pool；
- valid mask；
- conformer energy；
- force-field source。

### `canonical_conf_uid`

表示最终 selected canonical conformer 的稳定身份，锁定：

- protocol；
- atom order/topology；
- XYZ；
- theta；
- energy；
- force-field method。

---

## 5. 修改 / 新增文件

### 5.1 新增 `multiflowdock/chemistry/rdkit_conformer.py`

作用：唯一共享 RDKit conformer generation / selection 实现。

实现内容：

- `RDKitConformerProtocol`；
- 固定 ETKDGv3 参数；
- `RemoveAllConformers()` no-leak 起点；
- `generate_rdkit_pool()`；
- MMFF94s / UFF 单标尺 force-field 计算；
- `select_finite_energy_minimum()`；
- `coords_from_conf()`；
- ligand ordered atom+bond+stereo fingerprint；
- RDKit version / protocol signature。

现有 audit/inference 若继续调用旧 `_generate_rdkit_pool` 名字，builder 保留兼容 wrapper，避免函数迁移直接破坏旧工具。

### 5.2 重构 `scripts/build_rdkit_torsion_sidecar.py`

这是本次最核心的 builder 修改。

新增能力：

1. 一次 in-memory pool 同步输出两个 PT；
2. 显式 finite-energy minimum selection；
3. 保存 canonical XYZ / theta / energy / conf_id；
4. `T=0` 仍生成 canonical XYZ；
5. crystal fallback 不能获得 valid canonical；
6. 两个 PT 使用共同 UID/signature；
7. 保存前交叉验证 XYZ/theta/energy 确实对应同一个 conformer；
8. 先写临时 sibling PT，通过 cross-contract 后再 replace 正式文件；
9. skip 不再只看旧 torsion PT 是否存在，而要求 canonical sibling 也存在且 cross-contract 合法；
10. 新 CLI：`--canonical_out_name`。

原 `rdkit_torsion_sidecar_v0.2` 的 torsion 数值定义、signed dihedral convention 和 Dynamic sampling schema 没有改。

### 5.3 修改 `scripts/build_coflowdock_all_pt.py`

保持原一键入口和顶层 stage 顺序：

```text
raw preflight
→ graph
→ legacy inputs
→ protein ESM
→ protein atom
→ protein flex
→ RDKit torsion stage
→ energy
→ interaction
→ CoFlow
```

RDKit stage 现在要求 sibling 输出：

```text
rdkit_torsion_sidecar.pt
ligand_rdkit_min_energy_sidecar.pt
```

并新增 cross-contract verifier，检查：

- schema；
- generation UID；
- pool signature；
- canonical UID；
- canonical XYZ shape / finite；
- canonical energy。

**没有新增顶层 stage。**

### 5.4 修改 `scripts/prepare_cache.py`

新增：

```text
--rdkit_min_energy_out_name
```

仍在原 RDKit torsion stage 内同步生成 canonical sibling，并把结果写入 manifest/summary。

### 5.5 修改 `multiflowdock/data/cache_dataset.py`

支持 canonical sidecar 新字段 dtype/schema normalization，例如：

```text
sidecar_lig_atom_pos_seed
sidecar_canonical_theta_rad
sidecar_canonical_theta_valid
sidecar_conf_energy
```

仍使用项目原有“sidecar key 加 `sidecar_` 前缀”的加载机制。

### 5.6 修改 `multiflowdock/data/collate.py`

`PackedBatch` 新增独立 Static 字段：

```text
static_lig_atom_pos_seed
static_lig_atom_seed_valid
static_lig_atom_seed_energy
static_lig_atom_seed_pool_index
```

legacy：

```text
lig_atom_pos_seed
```

保持从 `graph.pt` 读取。

缺少 canonical seed 时不会偷偷填 legacy seed；正式 clean 模式会 fail-fast。

### 5.7 重构 `multiflowdock/data/static_trunk_features.py`

新增显式 Static seed source resolver：

```text
static_ligand_seed_source = graph
static_ligand_seed_source = rdkit_min_energy_sidecar
```

`rdkit_min_energy_sidecar` 模式检查：

- `[A,3]`；
- packed atom count 与 `sum(n_atom)` 一致；
- 坐标 finite；
- 每个样本 `canonical_seed_valid=1`；
- 禁止 graph fallback。

### 5.8 修改 `multiflowdock/models/se3torsion_field.py`

`forward()` 新增可选：

```python
static_lig_atom_pos_seed: Optional[torch.Tensor] = None
```

仅 `_run_static_trunk()` 使用新 Static seed。

Strict Decoder 仍显式读取：

```text
lig_atom_pos_seed
```

所以没有把 Dynamic / Decoder 的 seed 偷换掉。

这是 forward API 扩展，不新增可训练参数，不改变 state_dict shape。

### 5.9 修改 `multiflowdock/train/trainer_se3torsion_fm.py`

新增配置：

```text
static_ligand_seed_source
static_ligand_seed_sidecar_name
static_require_min_energy_seed
```

关键行为：

- Static-enabled + canonical source 时将 canonical PT 加入 required sidecars；
- model kwargs 同时传 legacy seed 与 Static seed；
- Static-only fast path 也遵守双 seed 合同；
- 启动日志打印 `[STATIC_SEED] ...`；
- **新增正式训练 preflight**：在 curated selection + explicit exclusion 之后、DataLoader 创建之前扫描 canonical QC；未排除的 invalid/missing canonical seed 直接终止训练，不等到某个 DDP batch 才失败；
- preflight 结果写：
  `rdkit_min_energy_seed_preflight.json`。

### 5.10 修改 `scripts/train_se3torsion_fm.py`

新增 CLI：

```text
--static_ligand_seed_source {graph,rdkit_min_energy_sidecar}
--static_ligand_seed_sidecar_name ...
--static_require_min_energy_seed 0/1
```

### 5.11 保持现有 Static 基础配置的 exact-resume 语义

`configs/train_coflowdock_static_trunk.yaml` 继续显式使用：

```yaml
static_ligand_seed_source: graph
```

已停止的 Static V5 baseline 及其固定审计建立在 legacy graph seed 分布上。代码更新
不能让同一 output/checkpoint 在恢复或复评时静默改变输入分布。

### 5.12 新增 clean-seed 显式 overlay

新训练在基础 Static 配置之后加载：

```text
configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml
```

旧 checkpoint 可以 shape-safe 加载，但这属于
`legacy-seed pretrained → min-energy-seed finetune`，不是 exact resume。

### 5.13 保持现有 V5 fixed-audit 默认语义

`scripts/static_trunk_v5_audit_utils.py` 默认仍使用 graph seed，避免把当前
legacy-seed checkpoint 的 fixed matched 评估改成另一输入分布。clean-seed run
必须使用与其 run config 相同的显式 seed source。

### 5.13a 新增共享 cross-contract validator

`multiflowdock/chemistry/rdkit_seed_contract.py` 集中验证 sibling UID、schema、
canonical payload hash、finite-energy pool minimum、T=0 语义及 XYZ/theta 一致性，
供 builder 和离线 audit 共用。

### 5.14 新增 `tools/audit_rdkit_min_energy_seed_contract.py`

扫描整个 cache，检查 sibling PT：

- 是否同时存在；
- schema；
- generation UID；
- pool signature；
- canonical UID；
- valid/invalid；
- T>0 pool row 对应；
- T=0 empty torsion pool + canonical index `-1`。

默认输出：

```text
rdkit_min_energy_seed_audit.json
rdkit_min_energy_seed_invalid_ids.txt
```

### 5.15 新增 `scripts/upgrade_rdkit_min_energy_seed_sidecar_v1.py`

这是一个**条件式已有-cache升级工具**：只有旧 pool 能按原协议严格复现时
才可使用。四根真实缓存已经在首样本出现 `POOL_REGEN_MISMATCH`，且 recovered
根的旧 pool 大量来自 crystal fallback，因此四根正式 clean 构建不采用该工具，
改走新文件名的独立 clean pool + canonical pair。该工具的价值是失败安全和历史
诊断，不是当前四根的生产入口。

旧 `rdkit_torsion_sidecar.pt` 没有完整 XYZ，不能只靠 theta/energy 数学恢复原 conformer。因此升级流程是：

```text
旧 torsion sidecar + 旧 meta protocol
      ↓
冻结 RDKit 环境重新生成 pool
      ↓
与旧 Dynamic v0.2 数值字段严格比较
      ↓
PASS 才发布
├─ fresh rdkit_torsion_sidecar.pt（带 cross metadata）
└─ ligand_rdkit_min_energy_sidecar.pt

FAIL
→ 原旧 PT 不覆盖
→ 记录 POOL_REGEN_MISMATCH
```

比较字段包括：

```text
rdkit_torsion_version
theta_crystal_rad
theta_crystal_valid
theta_rdkit_pool_rad
theta_valid_mask
conf_energy
conf_weight
conf_source
rotatable_bonds
torsion_dihedral_quads
```

### 5.16 新增 `tools/check_static_dynamic_seed_isolation.py`

可执行合同测试：

```text
legacy seed = A
canonical Static seed = B
```

验证：

```text
Static resolver → B
legacy batch seed → 仍为 A
```

防止后续重构时两条数据线再次串线。

---

## 6. 哪些 PT 需要重新制作 / 新增

### 新构建 cache

继续运行原一键入口即可：

```text
scripts/build_coflowdock_all_pt.py
```

RDKit stage 会自动同步生成：

```text
rdkit_torsion_sidecar.pt
ligand_rdkit_min_energy_sidecar.pt
```

不改变顶层 PT 构建先后顺序。

### 已有旧 cache

本次 Static-only 迁移只涉及：

```text
rdkit_torsion_sidecar.pt                 # 严格重现匹配后补 cross metadata
ligand_rdkit_min_energy_sidecar.pt       # 新增
对应 meta / QC / audit                   # 新增或刷新
```

**当前不需要重做：**

```text
graph.pt
protein_esm_sidecar.pt
protein_atom_static.pt
protein_flex_topology_sidecar.pt
energy_sidecar.pt
interaction_sidecar.pt
CoFlow / bridge / mapping / path 等 PT
```

原因：当前 Dynamic / CoFlow 仍继续使用 legacy `graph.pt["lig_atom_pos_seed"]`。

---

## 7. 已有 cache 推荐升级流程

在**与旧 PT 一致的 RDKit 环境/版本**中运行升级工具。原则是：必须先证明重现 pool 与旧 v0.2 一致，才允许发布 canonical sibling。

升级后运行：

```bash
python tools/audit_rdkit_min_energy_seed_contract.py \
  --cache_root <CACHE_ROOT>
```

对于 canonical invalid 样本：

- 重新生成合法 ligand-only finite-energy conformer；或
- 明确写入项目已有 sample exclusion manifest。

禁止 silent fallback。

---

## 8. 训练使用方式

现有 Static 基础配置没有切换，以保护正在进行的 V5 exact resume。启动新的
clean-seed run 时，在基础 Static 配置之后显式加载：

```text
configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml
```

不得把该 overlay 加到当前 graph-seed 长训的原 output 目录继续 exact resume。

### Checkpoint 边界

本次没有增加模型参数，因此旧 checkpoint 技术上仍可 shape-safe 加载。

但旧 Static 权重是在 crystal-informed/legacy seed 分布上训练的，因此切换新输入后：

```text
不能称为同分布 exact resume
```

应明确记录为：

```text
legacy-seed pretrained → min-energy-seed finetune
```

正式严格 blind/no-leak 结论应来自 clean-seed run 或相应对照实验。

---

## 9. 推理边界

本次没有顺手改 Dynamic start policy。

未来 production blind inference 应与训练共享：

```text
multiflowdock/chemistry/rdkit_conformer.py
```

对应 canonical generation protocol。

Static canonical seed 不应被 Dynamic multi-start 的：

```text
n_confs
top_k
torsion noise
random start
```

参数改变。

Dynamic 后续可以独立研究：

```text
canonical minimum
multiple RDKit starts
torsion perturbation
```

但那属于下一阶段，不在本次修改范围内。

项目中的 upper-bound / trace audit 工具仍只是 audit，不在本次修改中被宣称为 production inference。

---

## 10. 实际执行的验证

### 10.1 全修改 Python 文件语法编译

执行了项目全部 `.py` 的 `py_compile`：

```text
PY_COMPILE_ALL_FILES=PASS
```

### 10.2 真实 RDKit synthetic builder smoke

使用两类 ligand：

```text
butane   → T>0
benzene  → T=0
```

结果：

- 两个样本均成功同步生成 sibling PT；
- audit：`contract_ok=2/2`；
- canonical valid：`2/2`；
- `T=0` 的 Dynamic torsion pool 仍为空；
- `T=0` canonical XYZ 合法，`canonical_pool_index=-1`。

### 10.3 Dynamic v0.2 数值保持测试

对固定 synthetic ligand，用原 MultiFlowDock(138) builder 和修改后 builder 使用相同参数生成 torsion sidecar，逐字段比较。

`T>0` 与 `T=0` 下以下字段均保持一致：

```text
theta_crystal_rad
theta_crystal_valid
theta_rdkit_pool_rad
theta_valid_mask
conf_energy
conf_weight
conf_source
rotatable_bonds
torsion_dihedral_quads
```

结果：

```text
DYNAMIC_V02_NUMERICAL_EQUIVALENCE=PASS
T0_DYNAMIC_SEMANTICS=PASS
```

### 10.4 no-leak 输入坐标测试

对同一个 butane：

```text
原输入 SDF XYZ
vs
整体平移 (+50, -23, +7) Å 后的输入 SDF XYZ
```

保持 chemical identity / atom order / protocol 不变，重新生成 canonical。

结果：

```text
canonical_conf_uid 相同
position_sha256 相同
canonical energy 相同
NO_LEAK_INPUT_COORDINATE_INDEPENDENCE=PASS
```

说明 canonical generator 没有利用输入 crystal 的绝对 3D 坐标。

### 10.5 Static / Dynamic seed isolation

执行：

```text
python tools/check_static_dynamic_seed_isolation.py
```

结果：

```text
STATIC_DYNAMIC_SEED_ISOLATION=PASS
```

### 10.6 Existing-cache migration smoke

模拟“只有旧 torsion v0.2、没有 canonical sibling”的 cache：

- upgrade 工具重新生成 pool；
- 与旧 v0.2 数值字段严格匹配；
- 仅匹配成功后发布 sibling pair；
- 最终 audit `contract_ok=2/2`。

结果：PASS。

### 10.7 新正式 Static preflight

对 synthetic clean cache 执行训练侧 canonical QC preflight：

```text
checked=2
valid=2
invalid=0
STATIC_PREFLIGHT_VALID_SMOKE=PASS
```

### 10.8 CLI / 一键入口兼容 smoke

以下 help 入口均正常解析：

```text
scripts/build_rdkit_torsion_sidecar.py
scripts/upgrade_rdkit_min_energy_seed_sidecar_v1.py
tools/audit_rdkit_min_energy_seed_contract.py
scripts/prepare_cache.py
scripts/train_se3torsion_fm.py
```

并确认新增参数可见。

---

## 11. 一个与本次修改无关的既有 Static contract 失败

执行仓库自带：

```bash
python tools/check_static_trunk_contract.py
```

修改后项目得到：

```text
protein:uncertainty_logits independent-frame invariant check failed
max_abs ≈ 8.254e-03 > 2.000e-05
```

为判断是否由本次修改引入，对**原始、完全未修改的 MultiFlowDock(138)** 执行同一工具，得到相同：

```text
max_abs ≈ 8.254e-03 > 2.000e-05
```

因此该失败是上传项目原有行为，不是本次 canonical seed / 双 seed 通道修改造成的回归。

本次没有顺手修改它，因为这属于另一个 Static architecture/invariance 审查问题，和当前 seed provenance 修复不是同一任务。

---

## 12. 本次明确没有做的事情

没有：

1. 改 Dynamic conformer sampling；
2. 改 torsion corruption/curriculum；
3. 改 Flow Matching target；
4. 改 protein DOF；
5. 改 Static Trunk 参数量/网络模块；
6. 覆盖 `graph.pt["lig_atom_pos_seed"]`；
7. 重建 CoFlow/protein/energy/interaction PT；
8. 用 crystal RMSD / target torsion / pocket label 选择 canonical seed；
9. 把 invalid canonical seed silent fallback 到 graph/crystal；
10. 把 audit inference 工具冒充 production inference。

---

## 13. 当前最终数据流

```text
                    ligand chemical identity
                              ↓
                    fixed RDKit protocol
                              ↓
                   RemoveAllConformers()
                              ↓
                    one in-memory pool
                              ↓
             one finite-energy minimum conf
                   ┌──────────┴──────────┐
                   ↓                     ↓
        canonical XYZ/theta/E      Dynamic torsion pool
                   ↓                     ↓
ligand_rdkit_min_energy_sidecar.pt  rdkit_torsion_sidecar.pt
                   └──── UID/signature ────┘
                   │                     │
                   ↓                     ↓
      static_lig_atom_pos_seed     Dynamic torsion data
                   ↓
              Static Trunk

legacy graph.pt["lig_atom_pos_seed"]
                   ↓
      Dynamic / Decoder / StateFlow / CoFlow
```

---

## 14. 最终验收状态

### 已完成

- [x] canonical ligand-only generator；
- [x] 单一 force-field energy scale；
- [x] sibling PT 同一 pool / same conf；
- [x] UID / signature cross contract；
- [x] `T=0`；
- [x] no crystal fallback；
- [x] Static/Dynamic seed 分线；
- [x] 一键 PT 顶层顺序保持；
- [x] legacy upgrade 路径遇到历史 pool 不匹配时失败安全（四根正式迁移不采用该路径）；
- [x] 旧 torsion PT 不覆盖、独立 clean pool + canonical pair 路径；
- [x] audit 工具；
- [x] training full PT/graph/protocol preflight；
- [x] legacy graph seed compatibility overlay；
- [x] synthetic RDKit / no-leak / equivalence / migration tests；
- [x] Python syntax compile。

### 尚未在本环境执行

- [ ] 用户真实四根 cache 的全量 clean pair 构建与全量 audit；
- [ ] 用户 GPU 环境中的正式 Static V5 长训；
- [ ] 新 canonical seed 下的 Top-1/DCC 与 legacy V5 matched A/B；
- [ ] Dynamic 去噪起点迁移到 canonical minimum（本轮故意不做）。

这些需要用户服务器上的真实 cache / checkpoint / GPU 才能完成；本次压缩包已经包含相应构建、升级、审计和训练数据通道。

---

## 15. 一句话结论

> 本次已把 Static Trunk 的 ligand 3D seed 从历史 `graph.pt` seed 中解耦：由同一个 RDKit torsion stage 在一次、无 crystal 坐标参与的 in-memory conformer pool 中选择统一 force-field 标尺下的唯一 finite-energy pool minimum，并生成独立 `ligand_rdkit_min_energy_sidecar.pt`；Static 通过独立 `static_lig_atom_pos_seed` 使用它，而当前 Dynamic / Decoder / StateFlow / CoFlow 继续使用原 legacy seed，因此无需重建 graph/protein/energy/interaction/CoFlow PT，也没有改变当前去噪训练分布。
