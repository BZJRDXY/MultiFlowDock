# MultiFlowDock Static Trunk 正式重训契约修复说明

## 1. 修改目标

本次修改基于 `MultiFlowDock(115).zip`，只处理会阻塞新版 Static Trunk 正确重训或使迁移结果不可控的六项问题，不继续扩展 PairFormer、triangle attention、protein frame geometry 等后续架构能力。

已完成的目标：

1. **Ligand holo endpoint validity / finite / schema 契约**
2. **Architecture-local sparse refinement schedule**
3. **Low mapping coverage guard 与 coverage weighting**
4. **Checkpoint architecture migration 参数复用硬审计**
5. **Anchor oracle DCC 与 top1 selection gap 指标**
6. **apo anchor—holo ligand center 同坐标系契约**

核心原则是：

```text
holo endpoint 只进入 loss
不进入 Static Trunk forward
不参与 route / Top-K / recycle
不作为动态状态输入
```

因此这些修复不会把 holo 坐标泄露给模型前向过程。

---

## 2. 修复一：Ligand holo endpoint validity / finite / schema

### 2.1 原问题

旧实现只验证 endpoint tensor 的形状。混合 batch 中，缺失 endpoint 的 complex 可能由 collate 补成全零，但仍被 Static loss 当作合法 holo ligand：

```text
缺失 endpoint
→ 全零占位
→ shape 合法
→ 产生错误 distogram 与 pocket-center 标签
```

这是稳定学习错误标签，而不是会立即暴露的 NaN。

### 2.2 新实现

新增：

```text
multiflowdock/data/static_endpoint_contract.py
```

对每个 complex 独立选择并验证 ligand endpoint。优先级：

1. `sidecar_target_lig_holo_pos_apo`，且 `v05_schema_version` 必须属于受认可的 v0.5 schema；
2. `sidecar_ligand_holo_pos_apo`，且 legacy alignment/bridge schema 必须受认可；
3. `lig_atom_pos_crystal` 只有在 `meta.json` 明确证明它来自 `coflow_ligand_holo_apo.sdf` 时才允许使用。

新增 batch 字段：

```text
coflow_v05_lig_endpoint_valid_by_complex [B]
coflow_v05_lig_endpoint_valid_by_atom    [A]
coflow_v05_lig_endpoint_frame_contract_valid [B]
coflow_v05_lig_endpoint_source_id        [B]
coflow_v05_lig_endpoint_source/schema/reason
```

严格规则：

- 不再根据坐标绝对值判断有效性；经过对齐后，全零坐标也可能是合法值；
- 必须 shape 完整且所有 ligand endpoint atoms 均 finite；
- present-but-invalid 的高优先级 endpoint **fail closed**，不会静默改用另一种标签语义；
- 非法值会被安全替换为零，但 valid mask 为 false，因此不会进入 loss；
- 默认要求完整 ligand endpoint，部分 ligand endpoint complex 不参加 Static 主训练。

---

## 3. 修复二：holo residue endpoint 与同坐标系契约

### 3.1 防止影响原 Dynamic/CoFlow 语义

原项目的：

```text
coflow_holo_res_pos
coflow_holo_res_valid
```

还被其他 Dynamic/CoFlow loss 使用。因此本次没有改写这两个旧字段，而是新增 Static-loss-only 严格视图：

```text
coflow_static_holo_res_pos
coflow_static_holo_res_valid
coflow_holo_res_frame_contract_valid
coflow_holo_res_endpoint_source/schema/reason
```

### 3.2 Residue contract

只有满足以下条件时，holo residue endpoint 才可用于 Static loss：

- alignment schema 受认可；
- `sidecar_holo_res_pos_aligned` shape 与当前 protein residue 数完全一致；
- `sidecar_holo_res_valid` shape 完全一致；
- 至少有一个有效 residue；
- 所有被标记为 valid 的 residue 坐标均 finite。

Residue 允许部分 mapping，缺失 residue 通过显式 mask 排除。

### 3.3 apo anchor—holo ligand center frame contract

新增：

```text
coflow_static_endpoint_same_frame_contract_valid [B]
```

最终 Static endpoint 标签要求：

```text
ligand endpoint frame valid
AND
holo residue endpoint frame valid
```

只有同一 apo-aligned frame contract 成立，才允许：

- 计算 ligand–holo-residue distogram label；
- 计算 holo ligand center；
- 将 holo ligand center 与 apo anchors 比较；
- 计算 anchor CE、DCC 与 oracle DCC。

新 mapping mode：

```text
explicit_apo_aligned_ligand_residue_contract_v2
```

---

## 4. 修复三：Low mapping coverage guard

### 4.1 原问题

旧 balanced CE 先对每个 complex 归一化，再让各 complex 等权。于是只有少量有效 holo residues 的残缺样本，可能与完整 mapping 样本获得相同权重。

### 4.2 新过滤条件

新增配置：

```yaml
static_require_complete_ligand_endpoint: 1
static_min_holo_res_valid_frac: 0.50
static_min_holo_res_valid_n: 16
static_min_valid_pair_n: 128
static_coverage_full_frac: 0.90
static_coverage_weight_floor: 0.25
```

Complex 必须同时满足：

```text
ligand endpoint contract valid
same-frame contract valid
ligand endpoint complete（默认）
valid holo residue fraction 达标
valid holo residue 数量达标
valid ligand×residue pair 数量达标
```

低于硬下限的 complex 被 drop；达到下限但 mapping 不完整的 complex 按 coverage 软降权。

### 4.3 新监控指标

包括：

```text
static_complex_total_n
static_complex_eligible_n
static_complex_dropped_n
static_complex_drop_invalid_endpoint_n
static_complex_drop_frame_contract_n
static_complex_drop_incomplete_ligand_n
static_complex_drop_low_res_frac_n
static_complex_drop_low_res_n_n
static_complex_drop_low_pair_n
static_holo_res_valid_frac_p10/p50/p90
static_valid_pair_n_mean_by_complex
static_coverage_weight_mean
static_endpoint_source_v05/v04/crystal_verified/invalid_n
```

---

## 5. 修复四：Architecture-local sparse schedule

### 5.1 原问题

从旧 checkpoint 迁移时，新架构局部模块可能冷启动，但原实现使用旧 checkpoint 的 `optimizer_step` 控制 sparse loss：

```text
旧 optimizer_step = 15000
→ 新 sparse branch 第一轮直接使用完整 0.25 权重
```

### 5.2 新局部时钟

新增 checkpoint 字段：

```text
static_architecture_id
static_arch_update_step
```

默认 architecture ID：

```text
global_distogram_v3_broad_pairformer_endpoint_contract_v3
```

Sparse schedule 只读取：

```text
static_arch_update_step
```

不再依赖旧 `optimizer_step`。

`static_arch_update_step` 仅在以下条件同时成立时递增：

- 本次 optimizer update 没有 AMP overflow；
- Static Trunk gradient norm finite 且大于零；
- 当前 optimizer 确实包含可训练 Static Trunk 参数。

它会随 checkpoint 保存和恢复：

```text
旧架构 → 新架构迁移：重置为 0
新架构 → 新架构续训：恢复原值
```

当前默认 schedule：

```text
step < 500:        sparse weight = 0
500–2000:          线性 0 → 0.25
step ≥ 2000:       sparse weight = 0.25
```

### 5.3 一次性迁移行为

迁移 overlay 现在是 architecture-ID-aware：

```text
source architecture != current architecture
→ 执行旧→新迁移、重置 Static local clock、重新开始 epoch 计数

source architecture == current architecture
→ 不再次迁移，按当前架构精确续训
```

`static_arch_migration_reset_epoch_counter: 1` 只在真正的旧→新迁移时生效，不会在新架构 checkpoint 再续训时重复重置。

迁移 overlay 中 optimizer/scaler 现在允许在同架构续训时恢复；第一次旧→新迁移仍由 trainer 强制跳过旧 optimizer/scaler state。

---

## 6. 修复五：Checkpoint migration 参数复用硬审计

### 6.1 声明可复用模块

旧→新迁移只允许复用语义与 shape 均保持一致的模块：

```text
static_trunk.ligand_input.*
static_trunk.protein_edge_init.*
static_trunk.ligand_edge_init.*
static_trunk.protein_blocks.*
static_trunk.ligand_blocks.*
static_trunk.cross_blocks.*
static_trunk.recycle_single.*
static_trunk.recycle_pair.*
```

以下模块按设计冷启动或删除：

```text
新的 global distogram 模块
新的 global/sparse adapters
Static Conditioning Adapter / 新 Fusion
旧 broad/contact/NCI/relevance heads
语义已变化的 cross_init 等模块
```

所有非 Static 模块仍是 exact-load 候选，不能因 Static migration 放宽 Backbone/Decoder/V3 校验。

### 6.2 参数量硬门槛

新增配置：

```yaml
static_arch_migration_min_reuse_ratio: 0.95
static_arch_migration_min_module_reuse_ratio: 1.0
```

复用率按 **parameter numel** 计算，不按 tensor 数量计算：

```text
loaded reusable numel / declared reusable numel
```

同时逐模块报告：

```text
declared_tensors / loaded_tensors
declared_numel / loaded_numel
reuse_ratio
```

任何声明可复用模块低于门槛时直接 `RuntimeError`，防止所谓“迁移训练”静默退化成接近随机初始化。

日志标记：

```text
[STATIC_ARCH_ID]
[STATIC_ARCH_MIGRATION]
[STATIC_ARCH_MIGRATION_AUDIT]
[DETAIL][STATIC_ARCH_MIGRATION_AUDIT]
```

---

## 7. 修复六：Anchor oracle DCC 与 selection gap

Anchor 主标签现在基于有效 holo ligand atoms 的几何中心：

\[
c_{lig}=\frac{1}{N}\sum_a x_a
\]

Anchor soft target：

\[
q_k \propto \exp\left(-\frac{\|c_k-c_{lig}\|^2}{2\sigma^2}\right)
\]

新增指标：

```text
static_anchor_oracle_min_dcc_mean
static_anchor_oracle_dcc_lt4
static_anchor_oracle_dcc_lt6
static_anchor_oracle_dcc_lt8
static_anchor_top1_selection_gap_mean
```

其中：

```text
oracle DCC = 所有 anchors 中离真实 ligand center 最近的距离
selection gap = predicted top1 DCC - oracle DCC
```

解释方式：

```text
oracle DCC 差
→ anchor 集合本身覆盖不足

oracle DCC 好、selection gap 大
→ route 排序能力不足

predicted DCC ≈ oracle DCC
→ locator 已接近当前 anchor representability 上限
```

---

## 8. 新增预训练数据审计工具

新增：

```text
scripts/audit_static_trunk_endpoint_contract.py
```

用法：

```bash
python scripts/audit_static_trunk_endpoint_contract.py \
  --cache_root /path/to/cache_root_A \
  --cache_root /path/to/cache_root_B \
  --output_dir /path/to/static_endpoint_audit
```

输出：

```text
static_endpoint_contract_per_complex.csv
static_endpoint_contract_summary.json
```

报告内容包括：

- 每个 complex 的 ligand endpoint source/schema/reason；
- residue endpoint source/schema/reason；
- same-frame contract；
- valid ligand/residue/pair 数；
- coverage；
- eligibility 与失败原因；
- 每个 cache root 的通过率和失败原因分布。

**正式长训前必须先对所有训练 root 跑该审计。**

---

## 9. 新增 CPU 契约测试

新增：

```text
scripts/check_static_trunk_training_contracts.py
```

运行：

```bash
python scripts/check_static_trunk_training_contracts.py
```

覆盖：

- schema 证明下的全零 endpoint 可合法；
- 错误 schema 必须 invalid；
- NaN/Inf 必须 invalid 且不会传播；
- crystal fallback 只有 metadata 明确证明时可用；
- partial residue mapping；
- same-frame failure 必须使 complex invalid；
- coverage drop / weighting；
- sparse local clock 不受旧 global optimizer step 影响；
- anchor oracle 与 selection gap；
- global/route loss gradient 连通；
- migration filter；
- migration reuse audit pass/fail；
- migration overlay 的 one-shot architecture-ID 行为。

当前测试结果：

```text
[PASS] Static Trunk training contracts: endpoint/schema/frame, coverage,
       local schedule, anchor oracle, migration audit
```

---

## 10. 修改文件

### 新增

```text
multiflowdock/data/static_endpoint_contract.py
scripts/check_static_trunk_training_contracts.py
scripts/audit_static_trunk_endpoint_contract.py
STATIC_TRUNK_RETRAINING_CONTRACT_FIXES.md
```

### 修改

```text
multiflowdock/data/collate.py
multiflowdock/data/static_trunk_labels.py
multiflowdock/train/static_trunk_losses.py
multiflowdock/train/trainer_se3torsion_fm.py
scripts/train_se3torsion_fm.py
configs/train_coflowdock_static_trunk.yaml
configs/train_coflowdock_static_trunk_global_distogram.yaml
configs/train_coflowdock_static_trunk_v2_migration.yaml
```

---

## 11. 推荐 Go / No-Go 顺序

### Step 1：本地代码契约

```bash
python -m compileall -q multiflowdock scripts
python scripts/check_static_trunk_training_contracts.py
```

### Step 2：全训练集 cache 审计

对全部四个 root 执行 endpoint audit。重点检查：

```text
eligible_fraction
invalid_ligand_endpoint
invalid_residue_endpoint
invalid_same_frame_contract
low_residue_fraction
low_residue_count
low_pair_count
```

不要在不知道各 root 实际覆盖分布时盲目修改默认阈值。

### Step 3：正式服务器迁移 preflight

必须在真实 checkpoint 上确认：

```text
非 Static Backbone / Decoder / V3 exact load
STATIC_ARCH_MIGRATION_AUDIT 通过
static_arch_update_step = 0
optimizer/scaler 未从旧架构恢复
新 global distogram 为冷启动
声明可复用模块达到硬门槛
```

### Step 4：32–100 complex overfit

必须同时观察：

```text
global distance loss 下降
anchor CE 下降
predicted top1 DCC 下降
selection gap 缩小
near-pair recall/AUPRC 提升
route 不塌缩为常数
```

仅有 global CE 下降而 selection gap 不缩小时，不应直接进入全量训练。

### Step 5：100–500 optimizer update DDP smoke

确认：

```text
static_arch_update_step 正确递增
前 500 个 Static updates sparse weight 严格为 0
coverage drop 统计各 rank 一致
checkpoint 恢复后 local schedule 连续
无 NaN / AMP overflow / DDP reduction error
最大 complex 显存安全
```

通过后再进行正式 Static-Trunk-only 长训。

---

## 12. 本次没有修改的内容

以下属于后续 `Trunk → Dynamic StateFlow` 联合训练或能力增强，不是本次六项 Static 正确性修复：

```text
pair-condition match masking
dynamic route zero-init gate / temperature calibration
Static cache 与 repeated pair lookup 优化
Affinity/NCI scorer 重新校准
Sparse Cross 完整 row/column attention
protein local-frame orientation features
ligand automorphism-aware loss
adaptive top-m / anchor pooling
```

它们仍需要在联合训练前或第一轮 Static 结果出来后继续处理，但不应重新阻塞当前 Static-only 正确性验证。

---

## 13. 已完成验证与未完成验证

已完成：

```text
python -m compileall -q multiflowdock scripts
CPU Static training contract test
CLI 参数解析
synthetic endpoint cache audit
migration filter/audit 单元测试
```

未在当前容器完成：

```text
真实四 root 全量 cache audit
用户真实旧 checkpoint 的完整迁移报告
含 e3nn 的完整模型实例化
2-GPU DDP forward/backward
A100 最大样本显存测试
正式 32–100 complex overfit
```

这些必须在服务器的 `docking` 环境中执行。本次交付不会声称已经完成真实训练或真实 checkpoint 迁移验证。
