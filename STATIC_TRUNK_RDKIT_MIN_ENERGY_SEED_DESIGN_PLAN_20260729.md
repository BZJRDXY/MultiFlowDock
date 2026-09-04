# MultiFlowDock Static Trunk：RDKit 最低能量 Canonical Seed 修改方案

**审查对象：** 当前工作区 `G:/桌面/MultiFlowDock`  
**修订日期：** 2026-07-29  
**方案性质：** Static Trunk 输入契约修复；不修改当前 Dynamic 去噪分布  
**本轮状态：** 仅修订设计文档，尚未修改源码或 PT

---

## 0. 修订后的最终决定

采用一个新的独立文件：

```text
ligand_rdkit_min_energy_sidecar.pt
```

但它**不由第二个 builder 独立生成构象池**。它与：

```text
rdkit_torsion_sidecar.pt
```

必须由现有 RDKit torsion 构建阶段，在：

```text
同一次函数调用
同一个RDKit Mol
同一个conformer pool
同一个selected conf_id
```

下同步生成。

因此本方案不是：

```text
PT A 独立找一次最低能量构象
PT B 再独立找一次最低能量构象
```

而是：

```text
一个唯一RDKit conformer pool
        ↓
一个唯一canonical conformer
        ├─ 完整XYZ视图 → ligand_rdkit_min_energy_sidecar.pt
        └─ torsion pool视图 → rdkit_torsion_sidecar.pt
```

### 必须保持不变

- `graph.pt` 不改。
- 当前 `rdkit_torsion_sidecar_v0.2` 的 torsion 语义不改。
- PT 顶层构建阶段顺序不改。
- `scripts/build_coflowdock_all_pt.py` 仍是一键正式入口。
- 当前 Dynamic、StateFlow、Decoder、CoFlow 继续读取 legacy `graph.pt["lig_atom_pos_seed"]`。
- 新 canonical seed 只通过独立 Static 通道进入 Static Trunk。
- 模型参数 shape 不变，旧 checkpoint 仍可加载。

### 当前不做

- 不调整 Dynamic 加噪分布。
- 不把 Dynamic 起点切换为最低能量构象。
- 不重建 protein、energy、interaction 或 CoFlow PT。
- 不覆盖 `graph.pt["lig_atom_pos_seed"]`。
- 不让 Static Trunk forward 自己打开任何 PT 文件。

---

## 1. 为什么采用独立 PT

`rdkit_torsion_sidecar.pt` 已经承担严格的：

```text
rdkit_torsion_sidecar_v0.2
rdkit_signed_dihedral
theta_crystal / theta_pool
conf_energy / conf_weight
torsion schema
```

职责。完整 ligand canonical XYZ 属于 Static 输入契约，不属于 torsion
target schema。

把 XYZ 直接塞进现有 torsion sidecar 虽然技术上可行，但会：

- 把 Static 输入与 Dynamic torsion 监督耦合；
- 增加 v0.2 migration/audit 的歧义；
- 使 `T=0` 分子的空 torsion 语义与必须存在的 Static XYZ 冲突；
- 让未来 Static seed 协议难以独立版本化。

因此使用独立 PT 更清晰。但独立文件不代表独立生成：两个 PT 必须共享
同一个内存 conformer 和同一个 generation UID。

---

## 2. 当前代码事实

### 2.1 当前 `graph.pt` seed 不是严格 ligand-only

当前 base-cache seed 生成会使用 crystal/projected RMSD 参与 conformer
选择。因此旧：

```text
graph.pt["lig_atom_pos_seed"]
```

不能作为严格 blind Static Trunk 的最终 canonical seed。

### 2.2 Static Trunk 确实读取 seed 内部几何

`multiflowdock/models/static_apo_ligand_prior_trunk.py` 会根据
`lig_atom_pos_seed` 现场构建：

- ligand 空间邻居；
- seed geometry residual；
- Global Pair Mixer ligand spatial edges；
- Local Pairformer seed-distance features。

这些空间边是运行时从坐标重建的，不是旧 seed 的缓存空间边。因此新增
Static-only 坐标通道不会形成“新坐标配旧空间边”的问题。缓存中的 covalent
bond topology 与构象选择无关。

### 2.3 当前 RDKit pool 已按能量排序

`scripts/build_rdkit_torsion_sidecar.py::_generate_rdkit_pool()` 当前执行：

```text
ETKDGv3 EmbedMultipleConfs
→ FF optimize/energy
→ finite energy优先排序
→ keep top K
```

正常路径下，最低 finite energy conformer 通常位于保留 pool 的第 0 行。
实现时仍必须显式计算：

```python
canonical_pool_index = argmin(finite conf_energy)
```

不能只假设固定为 0。

### 2.4 当前 sidecar 没有完整 XYZ

当前保存：

```text
theta_rdkit_pool_rad [K,T]
theta_valid_mask     [K,T]
conf_energy          [K]
conf_weight          [K]
conf_source          [K]
```

但没有完整 `[A,3]` conformer 坐标。torsion angle 无法唯一恢复键长、键角、
环构象、宏环状态和其他非 rotatable 内部几何。

### 2.5 `T=0` 当前会提前返回

当前 `torsion_count == 0` 时会写空 torsion pool 后返回。这对 torsion
supervision 合理，但不满足 Static canonical XYZ 契约。

新实现必须让 `T=0` ligand 也生成最低能量完整坐标，同时保持：

```text
theta_rdkit_pool_rad = empty
conf_energy/weight/source的旧torsion语义不被伪造
```

### 2.6 crystal fallback 不是最低能量构象

当前 fallback 可能保存 crystal theta，并写入占位 `conf_energy=0.0`。
这个值不是力场能量，绝不能成为 Static canonical seed。

若没有合法 ligand-only finite-energy conformer：

```text
canonical_seed_valid = 0
```

正式新 Static 训练通过 preflight 排除或 fail-fast，禁止回退到 crystal 或
旧 graph seed。

---

## 3. 唯一 canonical conformer 的硬合同

### 3.1 只允许生成一次

在一次 RDKit stage 内：

```python
pool_mol, keep_ids, energies, methods = generate_pool(...)

k = argmin_finite_energy(energies)
conf_id = keep_ids[k]
conf = pool_mol.GetConformer(conf_id)

pos_min = coordinates(conf)
theta_min = theta_pool[k]
energy_min = energies[k]
```

`XYZ`、`theta`、`energy`、`conf_id` 必须来自同一个 `conf`。

禁止：

- 新 PT builder 再次调用 ETKDG；
- Static loader 现场重新生成 conformer；
- inference 为 Static 独立使用另一套 RDKit 参数；
- 仅因两个结果都叫“最低能量”就认为它们相同。

### 3.2 唯一身份

每个 canonical conformer 必须有：

```text
canonical_conf_uid
generation_uid
pool_signature
```

建议：

```text
canonical_conf_uid =
SHA256(
  seed schema version
  + atom-order fingerprint
  + saved float32 XYZ bytes
  + saved theta bytes
  + selected conf energy/method
)
```

```text
pool_signature =
SHA256(
  rotatable_bonds
  + torsion_dihedral_quads
  + theta_rdkit_pool_rad
  + theta_valid_mask
  + conf_energy
  + conf_source
  + generation protocol
)
```

两个 PT 使用同一个 `generation_uid`，新 canonical PT 保存所对应 torsion
sidecar 的 `pool_signature`。

### 3.3 必须交叉验证

对于 `T>0` 正常样本：

```text
canonical.energy
== torsion_sidecar.conf_energy[canonical_pool_index]

canonical.theta
== torsion_sidecar.theta_rdkit_pool_rad[canonical_pool_index]

theta(canonical.xyz)
≈ canonical.theta
```

角度比较必须使用 wrapped periodic error。

任意一项失败，不得发布这两个 PT。

---

## 4. 新 PT 契约

文件：

```text
ligand_rdkit_min_energy_sidecar.pt
```

建议字段：

```python
{
    "schema_version": "ligand_rdkit_min_energy_seed_v1",
    "complex_id": str,

    "canonical_seed_valid": uint8,
    "canonical_invalid_reason": str,

    "lig_atom_pos_seed": FloatTensor[A, 3],
    "canonical_theta_rad": FloatTensor[T],
    "canonical_theta_valid": UInt8Tensor[T],
    "canonical_conf_energy": float,
    "canonical_conf_source": str,

    "canonical_pool_index": int,
    "canonical_rdkit_conf_id": int,

    "canonical_conf_uid": str,
    "generation_uid": str,
    "source_pool_signature": str,

    "atom_count": int,
    "atom_order_sha256": str,
    "position_sha256": str,
    "torsion_sha256": str,

    "rdkit_version": str,
    "etkdg_version": "ETKDGv3",
    "random_seed": int,
    "n_confs_requested": int,
    "n_confs_generated": int,
    "keep_top_k": int,
    "prune_rms_thresh": float,
    "ff_mode": str,
    "max_ff_iters": int,

    "used_crystal_for_selection": False,
    "used_crystal_fallback": False,
}
```

不要保存整个 `[K,A,3]` pool；当前只需一个 canonical `[A,3]`，减少空间和
新语义面。

---

## 5. 原 torsion sidecar 契约

继续保持：

```text
rdkit_torsion_version = rdkit_torsion_sidecar_v0.2
crystal_theta_convention = rdkit_signed_dihedral
pool_theta_convention = rdkit_signed_dihedral
```

原有 Dynamic 数组语义不变。

为同步双 PT，可以增加不参与 torsion 数值语义的交叉引用元数据：

```text
generation_uid
pool_signature
canonical_conf_uid
canonical_pool_index
canonical_seed_sidecar_name
```

不得修改：

- torsion 定义；
- signed-dihedral convention；
- rotatable-bond/quads schema；
- Dynamic conformer sampling模式；
- v0.2 version string。

---

## 6. PT 构建顺序与一键入口

顶层顺序保持：

```text
raw preflight
→ base graph.pt
→ legacy inputs
→ protein ESM
→ protein atom
→ protein flex topology
→ RDKit torsion stage
→ energy
→ interaction
→ CoFlow v05
```

一键入口仍然是：

```text
scripts/build_coflowdock_all_pt.py
```

只增强当前 `rdkit_torsion` stage：

```text
build_rdkit_torsion_sidecar.py
        ↓
同一次pool生成
        ↓
同步输出
├─ rdkit_torsion_sidecar.pt
└─ ligand_rdkit_min_energy_sidecar.pt
```

不新增顶层 stage，不改变后续 PT 的先后顺序。

### 6.1 原子写入

两个 PT 先写临时文件：

```text
rdkit_torsion_sidecar.pt.tmp
ligand_rdkit_min_energy_sidecar.pt.tmp
```

完成内容交叉验证后，再替换正式文件。

严格意义上跨两个文件无法形成单文件系统事务，因此 verifier 仍必须检查：

```text
generation_uid一致
pool_signature一致
canonical_conf_uid一致
```

发现半升级状态必须 fail-fast。

---

## 7. 现有 cache 的迁移边界

旧 `rdkit_torsion_sidecar.pt` 没有 XYZ，所以无法只从旧 PT 数学上恢复原
conformer 的完整环/键角几何。

因此不能声称：

> 只读旧 theta/energy 就能无损恢复旧最低能量完整构象。

### 7.1 严格迁移

迁移脚本必须：

1. 读取旧 torsion sidecar 与其记录的生成参数。
2. 在冻结的 RDKit 环境中重新生成 pool。
3. 将新 pool 与旧 pool 比较：
   - torsion/quads schema；
   - K；
   - wrapped theta；
   - valid mask；
   - finite energy；
   - conf source。
4. 只有旧、新 pool 通过严格等价检查，才同步写出：
   - 新 torsion sidecar；
   - 新 canonical seed sidecar。
5. 任一不匹配，不修改原文件，记录 `POOL_REGEN_MISMATCH`。

这样当前发布后的两个 PT 确实来自同一次新 pool，同时可证明 Dynamic pool
语义与旧版本匹配。

### 7.2 不允许的迁移

禁止：

- 保留旧 torsion PT，另起一次未经匹配的 RDKit 生成并只写 XYZ；
- 只按 energy 值匹配 conformer；
- theta/energy 不匹配仍强行升级；
- migration 失败后用旧 graph/crystal seed 填充。

### 7.3 `T=0`

`T=0` 没有旧 torsion pool row。迁移时：

- 生成 ligand-only RDKit pool；
- 选择 finite-energy minimum；
- 写 canonical XYZ；
- torsion sidecar 继续保持空 theta pool；
- 两个 PT 共享 generation/protocol metadata。

### 7.4 fallback

历史 crystal fallback 样本默认：

```text
canonical_seed_valid = 0
```

除非重新生成出合法 ligand-only finite-energy pool，并按照一个明确的 recovery
protocol 作为独立批次审计。禁止把 `conf_energy=0.0` 占位值当作 minimum。

---

## 8. Data Loader 与模型数据流

### 8.1 不覆盖 legacy seed

当前：

```text
batch.lig_atom_pos_seed
```

继续定义为 legacy graph/Dynamic seed。

新增：

```text
batch.static_lig_atom_pos_seed
```

定义为 Static-only canonical min-energy seed。

不能在 Dataset 中全局覆盖 `graph["lig_atom_pos_seed"]`，否则联合 forward 时
Dynamic、Decoder、StateFlow 也会悄悄改用新 seed。

### 8.2 Sidecar 加载

`CacheGraphDataset` 已支持加载多个 sidecar，并将字段加 `sidecar_` 前缀。
新增 PT 作为正式 Static 模式的 required sidecar。

正式配置启用新 source 时：

- 文件缺失：fail-fast；
- schema 错误：fail-fast；
- `canonical_seed_valid=0`：由训练前 manifest 排除或 fail-fast；
- shape/finite/hash 不一致：fail-fast；
- 禁止 silent graph fallback。

### 8.3 Collate

新增 packed 字段：

```text
static_lig_atom_pos_seed           [sumA,3]
static_lig_atom_seed_valid         [B]
static_lig_atom_seed_energy        [B]
static_lig_atom_seed_pool_index    [B]
```

必要的 UID/hash 可作为 list 保留用于审计，不进入模型数值 forward。

### 8.4 模型接口

`SE3TorsionField.forward()` 增加可选 forward 参数：

```python
static_lig_atom_pos_seed: Optional[torch.Tensor] = None
```

仅 `_run_static_trunk()` 使用它。

下列路径继续只使用 legacy：

```text
lig_atom_pos_seed
```

- Dynamic Backbone 当前状态构造；
- Strict Decoder；
- Torsion StateFlow；
- legacy seed-relative/CoFlow 路径。

这是 forward API 扩展，不是新增模型参数，不改变 state_dict shape。

### 8.5 Static-only fast path

Static-only fast path只需保证 Static Trunk 收到：

```text
static_lig_atom_pos_seed
```

不需要为“日志看起来一致”而改写 Dynamic placeholder。保持 placeholder 最小化，
避免无意义地扩大修改面。

---

## 9. 配置契约

建议新增：

```yaml
static_ligand_seed_source: rdkit_min_energy_sidecar
static_ligand_seed_sidecar_name: ligand_rdkit_min_energy_sidecar.pt
static_require_min_energy_seed: 1
```

历史配置默认：

```yaml
static_ligand_seed_source: graph
```

正式 clean Static 训练必须显式写新 source，不能依赖隐式默认。

当：

```text
static_ligand_seed_source = rdkit_min_energy_sidecar
```

时，trainer 必须强制把新 PT 加入 required sidecars；不能因为 Dynamic RDKit
loss 关闭而不加载它。

启动日志至少输出：

```text
[STATIC_SEED] source=rdkit_min_energy_sidecar
[STATIC_SEED] schema=ligand_rdkit_min_energy_seed_v1
[STATIC_SEED] strict=1
[STATIC_SEED] valid/invalid counts
```

---

## 10. 推理合同

Static 推理对一个 ligand 的 canonical seed 必须：

- 使用同一个 `ligand_rdkit_min_energy_seed_v1` 生成协议；
- 一次生成并持久化；
- 后续所有 Static/Dynamic 轨迹共享同一个 canonical file/UID；
- 不允许每条轨迹重新运行 ETKDG；
- 不允许 Dynamic multi-start 参数改变 Static seed。

当前：

```text
tools/infer_usfmdock_upperbound_trace_audit.py
```

是 upper-bound/trace audit 工具，不是已建立的 canonical production inference。
本方案只要求未来正式 blind sampler 使用共享 canonical generator；不要仅修改
该 audit 工具后就宣称 production inference 合同已经完成。

为避免训练/推理复制 RDKit 逻辑，建议后续把 pool 生成与 canonical 选择抽成
共享纯函数，例如：

```text
multiflowdock/chemistry/rdkit_conformer.py
```

cache builder 和未来正式 inference 共同调用。抽取前必须做旧 pool equivalence
测试，避免本次顺手改变 Dynamic pool。

---

## 11. 一键 verifier 与训练前 preflight

### 11.1 `build_coflowdock_all_pt.py`

`rdkit_torsion` stage 验证不能只看文件存在。至少检查：

```text
两个PT都存在
generation_uid一致
pool_signature一致
canonical_conf_uid一致
canonical_seed_valid=1（正式clean样本）
XYZ shape=[A,3]且finite
atom count/order匹配graph.pt
energy finite
```

对 `T>0` 还检查：

```text
canonical_pool_index合法
energy等于对应conf_energy
theta等于对应theta pool row
theta(XYZ)与保存theta wrapped一致
```

### 11.2 训练前全量 preflight

正式 Static run 启动前扫描全部 root，输出：

```text
rdkit_min_energy_seed_audit.json
rdkit_min_energy_seed_invalid_ids.txt
```

训练只能：

1. 要求全部 valid；或
2. 显式使用固定 exclusion manifest。

禁止在 DDP worker 内遇到 invalid 后 silent fallback 或 rank-local skip。

---

## 12. 必做合同测试

### A. 同源双 PT

验证同一个生成调用输出的两个 PT：

```text
generation_uid一致
pool_signature一致
canonical UID一致
XYZ/theta/energy对应同一pool row
```

### B. Dynamic 字段保持

对修改前后同一固定样本，比较：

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

迁移只有在旧、新 pool 通过约定等价门限时才允许提交。

### C. `T=0`

要求：

```text
torsion pool保持empty
canonical XYZ存在且valid
原子顺序正确
```

### D. fallback

要求 crystal fallback 不能得到有效 canonical seed。

### E. Static/Dynamic seed 隔离

构造：

```text
legacy graph seed = A
canonical Static seed = B
```

验证：

```text
Static Trunk收到B
Strict Decoder收到A
Torsion StateFlow收到A
```

### F. 无 crystal selection

改变或移除输入 ligand 的 crystal 坐标，但保持 ligand identity、atom order、
stereo 与生成 protocol 不变，canonical selection 必须不变。

选择条件中禁止出现：

```text
projected RMSD
rigid RMSD
crystal torsion distance
holo pocket/label
```

### G. Static invariance

继续运行现有 Static contract，并对新 canonical seed 做独立刚体变换；Trunk
输出必须满足已有 invariance 契约。

### H. 一键 smoke

使用：

```text
scripts/build_coflowdock_all_pt.py --limit ...
```

验证原 stage 顺序、一键产物、双 PT verifier 和最终 report 全部通过。

---

## 13. 实施文件范围

### 必改

#### `scripts/build_rdkit_torsion_sidecar.py`

- 同一 pool 同步生成两个 PT；
- 保存 canonical XYZ/theta/energy/UID；
- `T=0` 也生成 canonical XYZ；
- fallback 不冒充 minimum；
- 双 PT 临时写入、交叉验证与发布。

#### `scripts/build_coflowdock_all_pt.py`

- 顶层 stage 顺序不变；
- RDKit stage 同时验证两个 PT；
- report 包含 canonical valid/invalid/mismatch 统计。

#### `multiflowdock/data/cache_dataset.py`

- 新 PT required-sidecar 加载；
- 新字段 dtype/shape/schema normalization；
- 缺失/invalid 时严格失败。

#### `multiflowdock/data/collate.py`

- pack 独立 Static seed 与审计字段；
- legacy `lig_atom_pos_seed` 保持不变。

#### `multiflowdock/data/static_trunk_features.py`

- 根据显式 source 选择 Static seed；
- 新正式模式禁止 graph fallback。

#### `multiflowdock/train/trainer_se3torsion_fm.py`

- 解析配置并强制请求新 sidecar；
- 分开传递 legacy seed 与 Static seed；
- 启动日志与训练前 preflight。

#### `multiflowdock/models/se3torsion_field.py`

- 新增 optional `static_lig_atom_pos_seed` forward 参数；
- 仅 Static Trunk 路径使用；
- Dynamic/Decoder legacy seed 不变。

#### Static 配置

- 正式 clean run 显式启用新 source；
- 历史配置默认 graph，保持复现。

### 建议新增

```text
scripts/upgrade_rdkit_min_energy_seed_sidecar_v1.py
tools/audit_rdkit_min_energy_seed_contract.py
tools/check_static_dynamic_seed_isolation.py
```

共享 RDKit 生成器可作为后续硬化项；不要为了本次最小修复先做大规模重构。

---

## 14. 推荐实施顺序

### Phase A：生成与双 PT 合同

1. 同一 pool 同步输出两个 PT。
2. 完成 `T=0`、invalid energy、fallback 处理。
3. 增加 UID/signature 与交叉验证。
4. 保持旧 torsion 数组语义。

### Phase B：小规模一键 PT smoke

固定 100～1000 个样本，覆盖：

```text
T>0
T=0
高torsion
环/宏环
MMFF失败
历史fallback
```

确认一键 stage 顺序不变和双 PT 合同通过。

### Phase C：Static/Dynamic 双 seed 通道

完成 Dataset、Collate、Static inputs、Trainer 与 model optional 参数。

### Phase D：Static-only smoke

检查：

```text
Static-only fast path
loss完全可计算
DDP
Global/PF/Sparse/recycle
Top-1 diagnostics
```

### Phase E：联合 forward isolation smoke

不训练 Dynamic，只验证：

```text
Static收到canonical B
Dynamic/Decoder仍收到legacy A
```

### Phase F：现有 cache 严格迁移

冻结 RDKit 环境，重现旧 pool；只有匹配成功才同步发布两个 PT。不匹配样本
不覆盖并进入 invalid manifest。

### Phase G：正式 clean Static 训练

- 新输出目录；
- 新 cache/seed contract 标识；
- optimizer/scaler 不作为旧 run 的 exact continuation 恢复；
- 当前 V5 保留为 legacy crystal-informed seed baseline；
- 新 run 才可用于严格 blind/no-leak Static promotion。

---

## 15. Checkpoint 与训练边界

模型 state_dict shape 不变，因此旧 checkpoint 技术上可加载。但旧 Static
权重已经在 crystal-informed seed 分布上训练，不能把切换输入后的训练称为：

```text
同分布 exact resume
```

正式实验必须：

```text
新输出目录
新seed contract
明确的checkpoint初始化标签
```

若使用旧 V5 初始化，应标记：

```text
legacy-seed pretrained → min-energy-seed finetune
```

严格无泄露结论最终仍需要 clean-seed 训练/对照证据。

---

## 16. 明确不做

本轮禁止顺手：

1. 修改 Dynamic conformer sampling。
2. 修改 torsion corruption/curriculum。
3. 修改 protein DOF。
4. 修改 Static Trunk 参数量或模块结构。
5. 覆盖 `graph.pt["lig_atom_pos_seed"]`。
6. 重建 CoFlow/protein/energy/interaction PT。
7. 使用 crystal RMSD、target torsion 或 pocket label 选择 canonical seed。
8. 对 invalid 样本 silent fallback。
9. 把 upper-bound/trace audit 工具称为 production inference。
10. 让多个模块分别重新生成所谓最低能量构象。

---

## 17. 最终数据流

```text
ligand identity / atom order
          ↓
fixed RDKit protocol
          ↓
one in-memory conformer pool
          ↓
unique finite-energy minimum conf_id
          ├──────────────────────────────────┐
          ↓                                  ↓
完整XYZ/theta/energy                   原torsion pool
          ↓                                  ↓
ligand_rdkit_min_energy_sidecar.pt   rdkit_torsion_sidecar.pt
          └──────── UID/signature一致 ────────┘
                         │
             ┌───────────┴───────────┐
             ↓                       ↓
      Static canonical seed     Dynamic torsion pool
             ↓                       ↓
        Static Trunk           旧Dynamic逻辑不变
```

联合模型中：

```text
static_lig_atom_pos_seed
→ Static Trunk

lig_atom_pos_seed
→ legacy Dynamic / Decoder / StateFlow / CoFlow
```

---

## 18. 最终验收标准

只有全部满足才算完成：

### 数据

- 每个正式 Static 样本有合法 canonical seed；
- 两个 PT 来自同一次 pool；
- UID/signature 一致；
- XYZ/theta/energy 对应同一个 conf_id；
- `T=0` 有 XYZ、torsion pool 仍为空；
- crystal fallback 不冒充 minimum。

### 兼容

- torsion v0.2 数值语义不变；
- `graph.pt` 不变；
- 下游 CoFlow/protein/energy/interaction PT 不变；
- 旧 checkpoint 可加载；
- Dynamic legacy seed 不变。

### Pipeline

- `build_coflowdock_all_pt.py` 仍是一键入口；
- 顶层 stage 顺序不变；
- RDKit stage 同步写两个 PT；
- verifier 检查内容和交叉身份，而非只检查文件存在。

### 数据流

- Static 只读取 canonical seed；
- Dynamic/Decoder/StateFlow 继续读取 legacy seed；
- 自动测试证明两个通道没有串线。

### 科学语义

- canonical seed 完全 ligand-only；
- crystal/holo 只作为训练 target/loss；
- 训练与未来 blind inference 使用同一个 canonical protocol；
- 当前 V5 作为 legacy seed baseline，不直接晋升为严格 clean blind 版本。

---

## 19. 一句话实施结论

> 保持现有 PT 顶层顺序和一键入口不变，由现有 RDKit torsion stage 在同一次
> 内存 conformer pool 中选出唯一最低 finite-energy conf_id，并同步生成
> `rdkit_torsion_sidecar.pt` 与独立的
> `ligand_rdkit_min_energy_sidecar.pt`；两个 PT 通过 UID、pool signature、
> XYZ/theta/energy 交叉验证锁定为同一个 conformer。Static Trunk 通过新增
> 独立 forward 数据通道读取 canonical XYZ，现有 Dynamic/Decoder/StateFlow
> 继续读取 legacy graph seed。
