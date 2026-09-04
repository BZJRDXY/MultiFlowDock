# CoFlowDock Full-DOF Local Physics And Conservative-Bias Audit Plan

## 2026-08-03 V2 Architecture Decision: Remove Domain-Like Coarse Response

The project owner has decided that V2 will delete the compatibility-named
`lowrank_res_tr_update` and `lowrank_res_rot_update` path. Current code has not
established this path as a strict low-rank/domain decomposition, and V2 will not
redesign or integrate it.

This deletion is now implemented across active model outputs, configs, losses,
optimizer groups, training metrics and runtime contracts. PT V2 does not build
a lowrank/domain-motion target. Full-residue frame, all-residue chi and Dynamic
anchor remain. The deletion does not affect the current Static-only training
path. Old Dynamic checkpoints permit only shape-safe model-weight migration
with fresh optimizer/scaler; exact resume is forbidden. Historical sections
below remain evidence of the retired design and are not an instruction to
restore the path.

更新时间：2026-06-19  
文档类型：项目 / 工程后续计划  
适用主线：CoFlowDock v05 full-DOF + BRSE3/e3nn TP-lite strict decoder  
当前执行状态：**统一审计计划已登记，诊断代码与训练行为暂不修改**

---

关联审计文档：

```text
CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md
```

本文关注 DOF 幅度、方向、局部物理和 conservative bias。关联文档关注
affinity、interaction、confidence、candidate scoring 和 RL reward 的状态语义边界：
中间状态学如何变好，终态候选结构才用于亲和力和候选评分。

## 0. 当前决策

当前 Stage A3 刚进入 gate-free protein-DOF 稳定化训练，现有日志只能说明部分自由度存在早期幅度偏小迹象，不能证明整个模型已经形成系统性 conservative bias。当前 weak-NCI coverage、局部原子上下文和 energy/clash 路径也需要统一审计，但这些现象同样不能直接证明局部架构不足或能量教师应立即启用。

因此当前决策是：

```text
继续当前 Stage A3 baseline，不中途改变 loss、target、mask、scale 或结构；
积累至少 2-3 个完整 epoch 和足够 active-window 样本；
冻结一个代表性 checkpoint；
先实施无行为变化的 Phase 0 精确诊断；
只有证据满足本文决策门槛时，才进入后续缓解实验。
```

本文不是“立即放大所有自由度”的修改清单。它是一份用于区分以下根因的诊断与决策协议：

```text
target / mask / state mismatch
方向尚未学会
真实幅度不足
basis 无法表达目标方向
basis cancellation / degeneracy
coefficient 或 scale 可达性不足
loss / gradient 驱动不足或冲突
weak-NCI candidate coverage 不足或标签稀疏
现有 ligand-protein atom micro edges 未激活或未被充分利用
soft repulsion / clash 语义、归一化或 gate 不合适
energy teacher 与 FM target 方向冲突
teacher-forced 指标与 closed-loop 行为不一致
```

---

## 1. 当前工程边界

### 1.1 当前训练阶段

当前主运行是 Stage A3 strict-checkpoint continuation，而不是首次 decoder cold-start：

```text
source:
  brse3_e3nn_tplite_stageA2_noCoFlow_noCB_protein_inter_glocal_10ep_4gpu0123/
  ckpt_step95200.pt

output:
  brse3_e3nn_tplite_stageA3_gatefree_noCoFlow_noCB_protein_amp_10ep_4gpu0123
```

当前 active：

```text
FM ligand translation / rotation / torsion
protein residue-frame translation / rotation
all-residue and local chi
K=4 low-rank/domain-like protein motion
weak-NCI interaction pair and geometry losses
gate-free strict protein outputs
weak protein under-amplitude penalty
```

当前 intentionally inactive：

```text
CoFlow online decoy and CoFlow losses
ColdBridge-CoFlow bridge
active energy/clash losses
CoLDDT confidence training
Affinity/ranking training
RL post-training
```

### 1.2 当前 strict decoder 的代码事实

代码已经确认：

```text
vector outputs = invariant coefficients × equivariant bases
protein frame/chi/lowrank learned multiplicative gates are disabled
legacy gate fields are neutral compatibility placeholders
theta_dot comes from Torsion StateFlow V3 in the current generator
the legacy strict torsion head remains only for checkpoint/fallback compatibility
old torsionflow_v2 / torsion_refiner configuration and monitoring are removed
```

当前 scalar heads 已经接收多种幅度线索，包括 distance/RBF、force norm、torque projection、overlap 和 current-state context。因此“unit basis 导致模型完全看不到幅度”是不准确的；需要诊断的是这些 scalar cues 是否被有效利用。

### 1.3 共享 scale 的准确含义

当前 strict decoder 构造时复用了：

```text
protein_frame_max_tr_step
protein_frame_max_rot_deg
allres_chi_max_step_deg
```

它们同时影响 ligand、residue-frame、lowrank 和 torsion/chi 的对应输出尺度。这种配置耦合值得后续拆分。

但这些值不是最终输出 norm 的单一硬上限，因为实际输出还包括：

```text
multiple basis contributions
backbone-vector residual bases
response-basis contributions
```

不能使用：

```text
target q90 > one scalar scale
```

直接判定 scale 不足。必须先检查 target 在实际 basis span 中是否可表达，以及 bounded coefficients 是否可达到所需幅度。

---

## 2. 审查对象与非目标

### 2.1 审查对象

Ligand：

```text
v_trans
omega
theta_dot
```

Protein：

```text
chi_dot
res_chi_update_all
res_tr_update
res_rot_update
lowrank_res_tr_update
lowrank_res_rot_update
```

Local interface / weak-NCI：

```text
ligand-atom / protein-residue candidate coverage
interaction-instance geometry matching coverage
ligand-atom / protein-atom micro-edge activity
local residue / local protein-atom selection coverage
local physchem and force-like context norms
torsion moving-side / chi side-chain context sufficiency hypotheses
```

Energy / clash：

```text
soft near-contact repulsion versus overlap-only clash
site-density and pair-count sensitivity
low-noise, magnitude and local-trust effective gates
energy teacher versus FM target direction
ligand translation / rotation / torsion and protein-chi coverage
pocket retention and trivial-escape risk
```

### 2.2 非目标

本计划不以“让输出普遍变大”为目标。正确目标是：

```text
方向可信且 target 较大时，输出能够达到所需幅度；
方向不可信或 target 很小时，保持稳定和保守；
closed-loop 中改善构象，而不是只改善 teacher-forced norm ratio；
不破坏 blind search、pocket routing、稳定蛋白核心或 checkpoint 兼容性。
```

本计划也不以以下结论为预设：

```text
interaction coverage 低 = interaction 准确率低
interaction coverage 低 = DOF under-amplitude 的根因
direct inter_inst 输出为空 = 没有 instance geometry supervision
缺少显式 atom-pair 输出头 = 模型没有 atom-level local context
energy-gradient alignment = 自动消除 ligand 逃离 pocket 风险
当前表示已经被证明不足以支持未来 CoLDDT / Affinity
```

---

## 3. 何时开始诊断

不要在刚开始训练的短窗口上做结构结论。进入 Phase 0 前至少满足：

```text
1. 当前 Stage A3 完成至少 2-3 个完整 epoch；
2. 无持续 OOM、NaN/Inf、DDP/NCCL 或 catastrophic-step 失控；
3. 各目标路径有足够 active entries，而不是零样本窗口；
4. strict decoder 与目标 head gradient 持续 finite/nonzero；
5. checkpoint 可以稳定保存和恢复；
6. 至少保留一个固定 validation/audit panel。
```

对于稀疏目标，按 active count 判断，不按 wall-clock 或单个 epoch 均值判断。建议最低统计量：

```text
每个主要 DOF 至少 1,000 个有效 target entries；
每个关键 target-magnitude bin 至少 200 个 entries；
weak-NCI 至少 500 个 positive-label active windows；
local atom micro-edge 与 local-force active windows 有足够非零样本；
clean / recovered 根分别保留可解释样本量。
```

如果某个 bin 数量不足，应报告 `insufficient_evidence`，不能强行给出 under-amp 结论。

---

## 4. 精确定义

设预测为 `p`，当前状态对应的监督目标为 `y`。

### 4.1 向量 DOF

方向余弦：

```text
cos = dot(p, y) / (||p|| ||y|| + eps)
```

推荐同时记录两种幅度统计：

```text
ratio_of_means = mean(||p||) / (mean(||y||) + eps)
mean_item_ratio = mean(clamp(||p|| / (||y|| + eps), 0, ratio_cap))
```

正式判断以 `ratio_of_means` 为主，避免 tiny-target 样本把 per-item ratio 放大。

保持预测方向不变时的最佳缩放：

```text
alpha_opt = dot(p, y) / (||p||^2 + eps)
```

解释：

```text
cos high, alpha_opt > 1   -> 方向可用但可能 under-amp
cos low                   -> 方向问题，禁止仅靠放大解决
alpha_opt < 0             -> 方向相反
alpha_opt unstable        -> pred 接近零、target 多解或样本不足
```

### 4.2 Scalar / angular DOF

对 torsion 和 chi 记录：

```text
abs(pred), abs(target)
sign agreement
wrapped error where applicable
alpha_opt = pred * target / (pred^2 + eps)
```

只在 valid mask 且 `|target| > target_eps` 上计算。角度/角速度必须以实际代码单位（rad 或 normalized-time velocity）记录，不能在未确认语义时直接把 velocity 当 endpoint degree。

### 4.3 True under-amplitude 的证据门槛

一个 DOF 只有同时满足以下条件，才暂定为 true under-amp：

```text
1. active target 和 valid mask 足够；
2. target/current-state self-consistency 正确；
3. 方向指标在相应 bin 中稳定为正；
4. ratio_of_means 长期低于目标范围；
5. alpha_opt 在多个窗口中稳定 > 1；
6. counterfactual scaling 或 short rollout 证明适度放大有利；
7. 结果不是由某一 cache root、单一 mode 或 tiny-target 样本主导。
```

建议初始诊断阈值仅作为筛查，不作为论文结论：

```text
direction-good vector subset: cos >= 0.5
suspected underamp: ratio_of_means < 0.70 and median(alpha_opt) > 1.30
direction-uncertain: cos < 0.2
```

阈值最终应由 validation 与 closed-loop 结果校准。

---

## 5. Phase 0：无行为变化的精确诊断

Phase 0 只增加 detached/no-grad diagnostics，不改变：

```text
loss
target
mask
data schema
model output
state_dict
optimizer group
training command semantics
```

### 5.1 已有指标，不重复发明

当前 trainer 已有：

```text
cos_t, cos_r, cos_th
rel_t_err, rel_r_err, rel_th_err
cos_r_large_rot
torsion_pred_abs / target_abs / amp_ratio / sign_acc / hard_n
fullres_res_tr/res_rot/chi target_abs / pred_abs / underamp_frac
lowrank tr/rot target_abs / pred_abs / underamp_frac
strict decoder and selected head gradients
interaction pair/instance coverage
backbone vector and global-to-local residual diagnostics
```

Phase 0 应补充缺失部分，而不是扩大重复日志。

### 5.2 必加的输出分层指标

对每个 DOF 记录：

```text
valid_n
target_nonzero_frac
target_norm q50/q75/q90/q95
pred_norm q50/q75/q90/q95
ratio_of_means
mean_item_ratio
cos mean/median/q25
alpha_opt median/q75/q90
direction_good_underamp_frac
opposite_direction_frac
overshoot_frac
```

必须按以下维度切分：

```text
sample mode
search / refine / hard-refine
nl=(1-t) bins
target-magnitude quantiles
clean / recovered cache root
pocket/contact/non-pocket residue where applicable
```

推荐 noise bins：

```text
nl <= 0.15
0.15 < nl <= 0.30
0.30 < nl <= 0.60
nl > 0.60
```

### 5.3 Coefficient 与 basis 审查

对每个 vector head 记录：

```text
coefficient abs mean/q90
coefficient saturation frac: |c| > 0.8
raw basis norm before unit normalization
basis zero fraction
pre-sum contribution norm = sum_i ||c_i b_i||
post-sum norm = ||sum_i c_i b_i||
cancellation ratio = post_sum / (pre_sum + eps)
```

不要只记录 normalized basis norm；非零 normalized basis 几乎总是 1，信息有限。

### 5.4 Basis-span 可表达性

对采样条目构造实际 basis matrix：

```text
B = [scaled basis_1, ..., scaled basis_K]
```

包括 geometric bases、backbone-vector bases 和 response bases。计算：

```text
c_ls = pinv(B) y
projection_error = ||B c_ls - y|| / (||y|| + eps)
basis_rank
basis_condition_number
required_coeff_abs_q95
bounded_reconstruction_error
```

解释：

```text
projection error high
  -> basis span 无法表达 target 方向

projection error low, required coeff beyond allowed range
  -> coefficient/scale reachable-set 不足

target 可表达、coeff 可行，但 learned coeff 很小
  -> loss/LR/optimization/representation 问题

coeff 不小但 cancellation ratio 很低
  -> basis cancellation
```

该审查比“target q90 是否大于一个 max scale”更可靠。

### 5.5 Gradient 驱动与冲突

普通窗口记录：

```text
head parameter norm
head gradient norm
gradient / parameter norm
lr * gradient_norm / parameter_norm
```

低频 expensive audit 记录：

```text
base DOF loss gradient
amplitude/underamp loss gradient
their cosine on the corresponding head parameters
```

如果 gradient cosine 持续为负，说明 amplitude penalty 正在与方向学习冲突。此时不能简单提高 underamp 权重。

### 5.6 日志频率与成本控制

建议未来实现以下 no-op-default 配置：

```text
dof_conservative_audit=0
dof_audit_every_steps=20
dof_audit_basis_every_steps=200
dof_audit_max_residues=256
dof_audit_max_torsions=256
dof_audit_rank0_only=1
```

输出独立文件：

```text
dof_conservative_audit.jsonl
dof_conservative_summary.json
dof_conservative_by_stage.csv
dof_conservative_by_target_bin.csv
```

要求：

```text
detached/no_grad
不把大型 basis tensor 写入主 metrics.jsonl
DDP 只汇总必要统计
expensive SVD/pinv 低频抽样
缺失目标输出 NA，不输出伪 0
```

---

## 6. Lowrank 专项审查

当前 lowrank supervision 使用 complex 内 residue target 的 weighted mean，再广播回 residue。该实现可能把方向相反的 residue motion 抵消；这是代码事实，但是否构成当前瓶颈仍需测量。

定义 target cancellation：

```text
mean_vector = sum_i w_i y_i / sum_i w_i
mean_norm   = sum_i w_i ||y_i|| / sum_i w_i
target_cancellation = ||mean_vector|| / (mean_norm + eps)
```

解释：

```text
near 1.0 -> residue motion 基本同向，complex mean 较合理
below 0.3 -> 严重抵消，当前 target 丢失大量 domain-like motion
```

还应记录：

```text
fullres target norm
lowrank target norm
lowrank/fullres target ratio
K=4 coefficient activity by mode
mode correlation and effective rank
pocket/contact/core residue stratification
```

只有 target cancellation 被确认后，才进入可选 target-mode 设计。不能在当前 Stage A3 中途直接替换 target。

候选后续 target modes：

```text
complex_mean          current behavior, compatibility baseline
pocket_cluster_mean   pocket/domain cluster means
projected_kmode       project residue target into K shared modes
residual_kmode        low-rank target models residual correlated motion
```

所有新 target mode 必须默认关闭，并先做 target-only audit、unit test 和短 smoke。

---

## 7. Torsion 专项边界

当前正式 `theta_dot` 来自 Torsion StateFlow V3。旧 `torsionflow_v2`、
`torsion_refiner` 配置与伪监控已经物理移除；legacy strict torsion head
只为旧 checkpoint/fallback 保留，不能被误认为当前 active V3 path。

当前计划明确 **不重新接回旧 torsion decoder 路径**，原因：

```text
与当前 decoder replacement 决策冲突；
重新引入双路径和来源歧义；
增加 state_dict 与 optimizer 复杂性；
under-amp 本身不能证明旧路径表达更强。
```

如果未来证据表明 strict torsion context 不足，优先使用：

```text
additive zero-init strict torsion residual
moving-side/fixed-side pooled context
moving-side contact/clash summary
```

新 residual 必须默认 no-op，保留现有 torsion head shape，使旧 strict checkpoint 能完整加载已有主头，新参数仅冷启动。

Torsion 诊断必须同时看：

```text
valid mask and source
hard target count
target bins
sign accuracy
cosine/alignment
alpha_opt
wrapped error
short-rollout conformer response
```

当前已有 torsion amplitude/sign auxiliary；不能在未确认方向质量前仅提高其权重。

---

## 8. Local interface 与 interaction coverage 的因果边界

### 8.1 已确认的代码事实

当前 strict decoder 同时存在两种不同粒度的局部路径，不能混为一个 coverage 指标：

```text
1. ligand atom x protein residue candidate head
   outputs: 14 interaction logits + pair distance + 4 geometry values

2. sparse ligand atom <-> local protein atom micro interaction
   distance top-k/cutoff/cap selection + bidirectional local messages/e3nn TP-lite
```

当前 `inter_inst_*` 公共直接输出在 strict decoder 中为空，但这不等于 instance geometry supervision 为空。Trainer 会在 loss 侧把 sidecar interaction instances 映射到匹配的 candidate pairs，再监督 `inter_pair_geom_dist/angle/angle2/offset`。准确表述是：

```text
没有独立 direct-instance prediction head；
已有 instance labels -> candidate-pair geometry supervision；
forward 不读取 GT interaction labels，保持 no-leak。
```

weak-NCI loss 是辅助监督：

```text
interaction loss
-> pair head/trunk and shared representation gradients
-> potentially helps later DOF learning
```

它不是直接运动闭环：

```text
predicted DOF
-> apply update
-> interaction improves
-> direct movement loss
```

### 8.2 Coverage 的正确解释

低 `inter_pos_pair_coverage` 会减少正 interaction supervision，但它不等于：

```text
interaction prediction accuracy 低
ligand/protein atom micro-edge coverage 低
local protein atom context 不存在
DOF under-amplitude 已找到根因
```

简单相关性还会被以下因素混淆：

```text
noise level / search-refine stage
target magnitude
pocket proximity
ligand size
cache root
number of true contacts
candidate top-k/cutoff/cap
local residue and local protein-atom selection
```

Phase 0 应分别记录：

```text
inter_pos_pair_total / matched / coverage
inter_inst_total / matched / coverage
n_candidate_pairs / n_hardneg_pairs
lp_atom_edges / lp_atom_context_active / e3nn_tp_edges
local_res_count / local_prot_atom_count
local_res_force_norm / lig_atom_force_norm
torsion force/torque projection norm
chi local-force norm
```

并按 `stage/noise/target-size/pocket-distance/cache-root` 分层。Positive misses 必须归因到 top-k、cutoff、local selection 或 cap 后，才允许扩大候选图。

### 8.3 架构升级边界

当前不能仅凭 coverage 低就立刻新增 ligand-atom x protein-atom 输出头。现有 collate schema 没有稳定的 protein-atom instance target index；新增 atom-pair head 可能需要新 sidecar、cache/schema 迁移、新参数冷启动和显存预算。

若未来证据证明局部表征不足，优先顺序是：

```text
1. 修 candidate/local-context coverage，不改变输出 contract；
2. 对 strict torsion 增加 zero-init moving-side/fixed-side pooled residual；
3. 对 chi 增加可审计的 side-chain atom contact summary；
4. 只有标签和收益证据充分时，再设计并行 atom-pair auxiliary head。
```

不能用 GT positive labels 注入 forward candidate construction。任何新增 head 必须默认 no-op 或 shape-safe 冷启动，并重新执行 full-field equivariance 与 checkpoint-load audit。

### 8.4 Current Candidate Interface、路由与缓解顺序

当前 local interface 是从当前 `x_t` 的 ligand 几何构造的候选界面，而不是已知
binding interface。它在 search 状态中落在错误表面或错误 pocket 是预期现象；因此
低 pair coverage 只能说明 target-contact 正样本没有充分进入候选集，不能单独证明
局部 atom path、interaction accuracy 或 DOF 更新已经失效。

应先区分两层：

```text
global routing:
  p_anchor / p_res 的 top-k recall、belief entropy、anchor exploration、
  anchor-to-residue support

local candidate interface:
  current-pose local residue/atom coverage、candidate top-k/cutoff/cap miss、
  local atom micro-edge activity
```

Phase 0 必须按 `search/refine/hard-refine`、noise、pocket distance、cache root
和裁剪原因分层记录这两层。若 global routing 已覆盖目标区域而 local candidate 漏掉
正样本，先仅修 top-k/cutoff/cap 或把模型预测的 global pocket residues 与当前几何
候选做无泄漏并集。若 global routing 本身不可靠，先修 belief/routing，而不是盲目
扩大局部图或新增 atom-pair head。

未来的动态 Route-Interface Coordinator 应优先调制 anchor exploration、global/local
context mixture、候选预算和 refine budget；不要重新引入 `learned_gate * raw_DOF_update`
来压低 ligand 或 protein 的直接输出幅度。任何行为改变仍须在 frozen rollout 中检查
pocket retention、contact recovery、clash、stable-core drift 和 OOM 预算。

---

## 9. Energy/clash 与 passive local physics 的准确状态

### 9.1 当前 active 边界

当前代码已经实现：

```text
passive local physchem / force-like forward context
soft repulsion energy
optional electrostatic/type-attraction/directional terms
negative-energy-gradient translation alignment
energy-torque rotation alignment
torsion pseudo-torque alignment
protein chi energy-torque loss
```

当前 Stage A3 的 `w_energy_clash=0`、`w_energy_chi_torque=0`，所以 active energy loss 关闭。Passive physchem context 在所需 sidecar 字段可用时仍可进入 forward 表征。必须区分：

```text
energy feature requested
energy sidecar available
passive context active
energy loss weight nonzero
energy loss active this step
```

### 9.2 Soft repulsion 不是 overlap-only clash

Active energy block 当前调用的 per-complex repulsion 是：

```text
softplus(beta * (r_i + r_j - d_ij)) / beta
```

它在 `d = r_i + r_j` 时不为零，在略大于半径和时仍有小的排斥梯度，因此更准确的名称是 `soft near-contact repulsion`，不能把 `E_clash = E_rep_mean` 直接解释成严格 overlap clash。

该量只按 ligand atom 数归一化，没有按有效 protein sites 或 pair 数归一化，所以 `energy_gate_e_tau` 还会受口袋 site density 和局部候选规模影响。未来必须分别记录：

```text
E_soft_repulsion
E_overlap_only
overlap_pair_frac
max_overlap
mean_positive_overlap
valid_site_count / local_pair_count
per-ligand-atom and per-pair normalized values
```

若后续需要真正的 clash-only teacher，应新增显式、默认保持旧行为的 `energy_repulsion_mode`，并在独立 smoke 中比较 `softplus_current` 与 `overlap_zeroed`。这属于训练语义变化，不能直接替换当前实现后继续正式主线。

### 9.3 Passive physchem context 也需要审计

当前 passive steric feature 先计算 `overlap=relu(r_sum-d)`，再计算 `softplus(overlap/temp)`；当 overlap 为零时仍有 `ln(2)` 基线。它是有界 pseudo-force/context，不是严格物理力场，也可能在无穿透时提供排斥背景。

因此即使 active energy loss 关闭，也应在 Phase 0 记录 passive context 的：

```text
steric feature baseline and quantiles
local_res_force norm/direction
lig_atom_force norm/direction
zero-overlap versus positive-overlap contributions
search versus refine activation
```

### 9.4 Gradient teacher、gate 与逃离风险

负能量梯度对齐通常比直接最小化 `E(x_{t+1})` 更容易控制，但它仍然沿同一个排斥负梯度提供方向，不能自动消除 ligand 逃离 pocket 的风险。安全性来自 FM 主监督、小权重、阶段 gate、严重 clash gate 和 closed-loop pocket-retention 验证，而不是来自 cosine alignment 本身。

当前实现边界：

```text
ligand trans/rot/torsion repulsion: low-noise gate x batch-scalar magnitude gate
physchem terms: local-trust weighted
protein chi: low-noise internal gate + outer local-trust scalar
residue-frame/lowrank: no direct energy loss
```

`g_mag` 由 batch mean `E_rep_mean` 产生。当前 per-rank batch size 通常为 1，因此跨 complex 串扰不是当前首要问题；若未来 batch>1，应改为 per-complex weighting。当前更紧迫的是 site-density 依赖和 threshold 未校准。

Repulsion 不使用 interaction-derived local trust 不一定是 bug：严重几何 clash 不应被一个尚未校准的 interaction head 完全关闭。若后续引入 trust，优先考虑 deterministic severe-overlap、stage 和 pocket-retention 条件，并为 learned trust 保留 floor，而不是默认把预测 confidence 当真值。

Chi 外层 `g_local_trust if >0 else 1` 的 fallback 语义不清楚，但 sigmoid trust 在正常 batch 中通常严格大于零，所以它不是当前已证明的高频严重 bug。未来应显式拆分 `trust_available` 与 `trust_value`。此外，chi torque 是在应用预测 chi 后的重建状态上求局部梯度，更像 post-update correction teacher，必须与 ligand current-state energy teacher 分开验证。

### 9.5 启用前必须补齐的诊断

```text
energy requested / sidecar available / weight nonzero / active_this_step
E_soft_repulsion and overlap-only statistics
effective g_tr / g_tor / g_mag / g_phys / local trust
vE / omegaE / thetaE / chi-torque norms and nonzero fractions
energy teacher versus model prediction cosine
energy teacher versus FM target cosine
```

Teacher-target cosine必须按 `low-noise bin`、`search/refine`、`clash severity`、`target magnitude` 和有效 mask 分层；单个全局均值不能决定是否启用。

### 9.6 独立 smoke 顺序

只有 Phase 0 诊断完成后，才允许独立 smoke：

```text
1. repulsion-only，低噪声，小权重；
2. 保持 CoFlow/CB 和 attraction/electrostatic/directional terms 关闭；
3. 使用独立 OUTDIR，不与 scale/target/architecture 改动合并；
4. 比较 soft-current 与 overlap-only，但不静默改变默认语义；
5. 单独测试 ligand energy 与 chi torque，不在第一轮同时开启；
6. 检查 clash、pocket retention、RMSD、contact recovery、stable-core 和 trajectory monotonicity。
```

如果 clash 下降但 ligand-pocket 距离增大、contact recovery 下降或 RMSD/trajectory 恶化，应判定为 trivial escape，而不是物理一致性改善。

---

## 10. Frozen-checkpoint counterfactual audit

Teacher-forced 指标不足以证明 conservative bias。冻结代表性 checkpoint，在固定 validation panel 上对每个 DOF 单独缩放：

```text
0.0, 0.5, 1.0, 1.25, 1.5, 2.0
```

每次只缩放一个 DOF，其他输出保持原值。评估：

```text
one-step target error
short-rollout ligand RMSD
pocket distance / pocket retention
contact recovery
clash severity
torsion conformer quality
protein frame/chi error
stable-core drift
trajectory monotonicity
```

真正的幅度瓶颈应表现为：

```text
适度放大在多个样本、多个 stage 和连续 rollout 中稳定改善；
方向指标不下降；
clash、pocket retention 和 stable-core 不恶化；
最优缩放长期大于 1，而不是由少数 outlier 驱动。
```

如果 teacher-forced `alpha_opt > 1`，但 rollout 放大后更差，则不能增加 amplitude loss；应优先检查 integration、state distribution 或 target mismatch。

---

## 11. 决策矩阵

| 证据 | 结论 | 下一步 |
|---|---|---|
| target/mask 不一致 | 监督问题 | 修 target/mask，不改 head |
| cos 低，amp 低 | 方向/表征问题 | 不放大，查 context/basis/teacher |
| cos 高，alpha_opt 高，rollout 放大改善 | true under-amp | 小幅 amplitude/loss 实验 |
| projection error 高 | basis span 不足 | 增强/替换 basis |
| coeff required 超界 | reachable-set/scale 不足 | 拆分 scale 或 amplitude parameterization |
| coeff 小且 gradient/update ratio 小 | 优化驱动不足 | 查 loss weight/LR/gradient conflict |
| coeff 大但 cancellation 低 | basis cancellation | 改 basis geometry/conditioning |
| lowrank target cancellation 低 | target 聚合问题 | 实验新的 lowrank target mode |
| interaction coverage 低但控制变量后无关联 | NCI 稀疏问题 | 修 NCI，不归因 DOF 幅度 |
| pair coverage 低但 atom micro edges 正常 | candidate-supervision 问题 | 查 top-k/cutoff/local selection，不重做 decoder |
| atom micro edges/force context 长期为零 | 局部路径未激活或字段缺失 | 查 sidecar/selection/wiring |
| direct inter_inst 输出为空但 pair geometry loss 非零 | 当前 candidate-pair geometry 模式正常 | 不误判为 instance supervision 缺失 |
| energy teacher 与 FM target 负相关 | 教师冲突 | 不启用或加强 stage/severity 条件 |
| soft repulsion 高但 overlap-only 低 | near-contact 背景主导 | 不把 Ecl 解释为真实 clash |
| energy smoke 降 clash 但损 pocket retention | trivial escape | 停止或加强 stage/trust constraint |

---

## 12. 缓解措施分级

### M0：诊断与配置解耦，不改变行为

优先级最高：

```text
增加 Phase 0 metrics
记录 theta_dot_source=strict_se3_decoder
增加 lowrank target cancellation
拆分 weak-NCI candidate coverage 与 atom micro-edge activity
拆分 soft repulsion、overlap-only clash 与 passive steric context
增加 energy teacher versus FM target/prediction alignment
修正文档/schema 中 requested/available/weight_nonzero/active 的语义
拆分 DOF-specific scale 配置，但默认回退当前值
```

Checkpoint：完全兼容。  
Cache/schema：不变。  
训练行为：默认不变。

### M1：Loss-level 小实验

仅在方向可信并通过 counterfactual audit 后考虑：

```text
large-target rotation amplitude auxiliary
hard-target torsion amplitude/sign reweight
direction-conditioned protein underamp penalty
单个 protein DOF weight 小幅调整
```

每次只修改一个因素，独立 OUTDIR，保留 baseline。

Checkpoint：兼容。  
Optimizer：建议重置。  
Cache/schema：不变。

### M2：Scale 与 schedule 实验

先拆分、后调值：

```text
ligand translation scale
ligand rotation scale
ligand torsion scale
protein frame translation/rotation scale
lowrank translation/rotation scale
protein chi scale
```

只有 basis reachability audit 证明现有范围不足时才调大。不要把 flow velocity scale 直接解释成 endpoint step。

Checkpoint：兼容。  
模型输出语义：改变，需要新实验目录和 closed-loop validation。

### M3：Target-level 实验

重点是 lowrank：

```text
current complex_mean baseline
optional pocket/domain/K-mode target
```

必须保留当前 mode 作为默认和回滚路径。

Checkpoint：模型参数兼容。  
训练语义：显著改变。  
Cache/schema：取决于 target 是否在线构造；必须显式审计。

### M4：Architecture-level 实验

仅在 target/loss/scale/basis 诊断后考虑：

```text
direction-amplitude decomposition
additional stable torque/local-frame bases
zero-init strict torsion moving-side residual
zero-init chi side-chain contact-summary residual
optional atom-pair auxiliary head only after target/schema audit
```

风险：

```text
新增参数或改变 head shape
旧 checkpoint 只能 shape-safe 加载新增/变化部分
新模块冷启动
atom-pair target 可能要求 sidecar/cache/schema 迁移
必须重新跑 full-field equivariance audit
```

不要重新接回旧 torsion decoder 路径。

### M5：Energy/clash smoke

最后单独测试小权重 repulsion alignment。不得与 lowrank target、scale、CoFlow、CB 或局部架构升级同时改变。第一轮只启用 ligand repulsion；chi torque 使用另一个独立 smoke。

Checkpoint：兼容。  
训练行为：改变。  
Cache/schema：不变。  
验证重点：soft-repulsion/overlap 分离、teacher-target alignment、clash、pocket retention、RMSD、contact recovery、trajectory monotonicity。

---

## 13. 推荐实验顺序

```text
Baseline A:
  当前 Stage A3 原命令继续训练，建立长期基线

Audit B:
  同一 checkpoint + 仅诊断代码，500-1000 raw steps
  同时覆盖 DOF、local atom/NCI 与 energy/passive-context 指标

Counterfactual C:
  frozen checkpoint + fixed panel + per-DOF scaling

Loss D:
  仅对已确认 true under-amp 的一个 DOF 做 loss-level 实验

Target E:
  若 lowrank cancellation 被确认，单独测试 target mode

Local F:
  仅在 existing local-path audit 证明不足时，测试一个 zero-init local residual

Energy G:
  单独测试 low-noise repulsion/clash alignment，再单独测试 chi torque

Architecture H:
  仅在前述实验无法解决且 target/schema/representation 证据充分时进行
```

禁止把多个改动合并成一个“增强版”后再用 total loss 判断。

---

## 14. 验收标准

一个缓解实验只有同时满足以下条件才算成功：

```text
目标 DOF 的方向指标不下降；
ratio_of_means / alpha_opt 向合理范围改善；
large-target subset 改善不是由 tiny-target 比例变化造成；
closed-loop pose/contact/clash 指标改善；
protein stable-core 不异常漂移；
其他主要 DOF 没有显著退化；
运行时、OOM、NaN/Inf 和 checkpoint 恢复正常；
结果在 clean/recovered 和不同 stage 上可解释。
```

失败或需要回滚：

```text
方向余弦下降但输出 norm 上升；
clash 下降但 ligand 逃离 pocket；
protein 更新变大但 stable-core drift 增加；
只在单一 root 或少数 outlier 上改善；
训练 loss 改善但 frozen-checkpoint rollout 退化。
```

---

## 15. 实现落点与验证

未来 Phase 0 主要涉及：

```text
multiflowdock/models/strict_se3_decoder.py
multiflowdock/train/trainer_se3torsion_fm.py
scripts/train_se3torsion_fm.py
tools/live_metrics_mega_dashboard.py
new offline audit tool under tools/
```

基础 Phase 0 不需要修改 target、loss、model head、collate 或 cache schema。当前 energy 实现在 trainer 内，不应假设存在独立 `energy_losses.py`。如果未来新增 atom-pair target/head，必须另行审计：

```text
multiflowdock/data/collate.py
interaction sidecar schema and cache compatibility
strict_se3_decoder state_dict additions
candidate-edge memory/OOM budget
no-leak boundary
```

验证顺序：

```text
1. py_compile/import
2. decoder + full-field equivariance audit
3. old strict checkpoint shape-safe/full-load smoke
4. 20-100 step diagnostic smoke
5. 500-1000 step audit run
6. dashboard/JSONL schema validation
7. frozen-checkpoint counterfactual rollout
8. energy/local-interface smoke 的 pocket-retention 与 contact-recovery 对照
```

---

## 16. 项目后续进展记录

### 2026-06-19：统一计划登记

```text
Status:
  planned / not implemented

Action recorded on 2026-06-19:
  continue Stage A3 baseline training without behavior changes

Audit trigger:
  after at least 2-3 complete epochs and adequate active counts

First implementation:
  Phase 0 detached diagnostics only
  cover DOF + weak-NCI/local atom + passive/active energy semantics

Explicitly deferred:
  broad loss-weight increases
  underamp ratio 0.70 -> 0.85
  scale enlargement
  lowrank target replacement
  direction-amplitude architecture
  old torsionflow/torsion_refiner reconnection
  energy/clash activation
  atom-pair head or cache/schema migration
```

### 2026-06-19：Energy/local-interface 审查并入

```text
Code-grounded corrections registered:
  active E_rep is soft near-contact repulsion, not overlap-only clash
  passive steric context also has a nonzero softplus baseline
  energy-gradient alignment does not remove pocket-escape risk
  direct inter_inst outputs are empty while instance labels still supervise candidate-pair geometry
  interaction pair coverage and atom micro-edge coverage are different quantities
  chi trust fallback is semantically ambiguous but not proven to be a frequent current bug

Decision:
  keep Stage A3 unchanged
  add detached diagnostics before any energy or local architecture activation
  do not infer torsion under-amplitude cause from missing moving-side context alone
  do not add atom-pair heads before label/schema/coverage evidence exists
```

后续每次真正执行 Phase 0/M1/M2/M3/M4/M5 时，应在本节和 `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` 记录：

```text
source checkpoint
new OUTDIR
code/config delta
checkpoint compatibility
active metrics and sample counts
closed-loop result
decision: keep / revise / rollback
```

---

## 17. 最终原则

```text
先证明问题存在，再修改；
先区分方向与幅度，再放大；
先检查 target/mask，再归因模型；
先做 basis-span 和 lowrank cancellation，再调 scale；
先区分 pair coverage、instance geometry supervision 与 atom micro-edge activity；
先区分 passive context、soft repulsion 与 overlap-only clash；
先验证 energy teacher 与 FM target 方向，再启用能量损失；
先做 frozen-checkpoint rollout，再看训练 loss；
每次只改变一个因素；
默认保持 checkpoint 与 cache 兼容；
当前 Stage A3 继续作为未改动 baseline。
```
