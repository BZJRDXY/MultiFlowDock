# CoFlowDock：Pocket-guided 推理流程与 Pocket-local 精修训练设计

> 目标：把 CoFlowDock 从“全局随机搜索式 docking”转成 **先找口袋、再在口袋内精修** 的训练/推理闭环。  
> 核心原则：**先理解推理时到底怎么做，再按这个推理流程设计训练分布。训练和推理必须对齐。**

---

## 0. 核心结论

后续 CoFlowDock 的推理不应该再主要依赖：

```text
ligand 从全局随机远处开始
        ↓
模型自己把 ligand 搬入口袋
        ↓
再精修
```

而应该改成：

```text
Static Trunk 预测 top-K pocket
        ↓
把 ligand 初始化到 predicted pocket 附近
        ↓
Backbone 在当前 ligand state 下校准 pocket belief
        ↓
Decoder 在 pocket-local context 内做 full-DOF refinement
        ↓
对多个候选结构排序
```

因此训练也必须对齐：

```text
训练时也要把 ligand 放到 true / good-predicted pocket 内
        ↓
只做口袋内可修正范围的 translation / rotation / torsion / protein-flex noise
        ↓
训练 Trunk + Fusion + Backbone + Decoder 全链路从 pocket-local noisy state 修回 holo-like complex
```

一句话：

> **推理决定训练。推理时 ligand 是从 predicted pocket 附近开始，训练时也必须让模型主要看到 predicted-pocket local refinement，而不是重新回到 global relocation。**

---

## 1. 模块分工

### 1.1 Static Trunk：全局静态口袋先验

Static Trunk 输入：

```text
apo protein + ligand graph / seed conformer
```

Static Trunk 原则上不看当前 noisy ligand pose `x_t`，不看当前 ligand-protein 动态几何边。它负责学习：

```text
1. 这个 apo protein + ligand 可能结合在哪里
2. 哪些 anchor 是 pocket center candidate
3. 哪些 residue 是 pocket residue candidate
4. 哪些 ligand-residue pair 可能形成 contact / NCI
5. 哪些 torsion / chi / residue-frame DOF 可能与 binding 相关
```

主要输出包括：

```text
route_logits_anchor
route_logits_res
contact_logits
distance_logits
nci_logits
torsion_relevance
chi_relevance
resframe_relevance
s_lig / s_res / s_anchor
z_lr
```

Static Trunk 的推理角色：

```text
负责全局 top-K pocket proposal。
```

---

### 1.2 Static Fusion：把静态先验注入动态网络

Static Fusion 负责把 Static Trunk 的静态 pocket prior 转成 Backbone / Decoder 可用的上下文和 bias。

在 locator 阶段，主要使用：

```text
route_res_adapter
route_anchor_adapter
```

在 refinement 阶段，不应该只使用 route adapters，而应该逐步打开更完整的：

```text
token fusion
pair fusion
static constraint projector
route bias
```

它的作用是：

```text
把 Static Trunk 的“哪里可能是口袋”变成 Backbone 当前状态建模可用的条件信息。
```

---

### 1.3 Backbone：当前状态下的 dynamic pocket calibration

Backbone 输入：

```text
apo protein
ligand graph
current ligand pose x_t
time/noise t
Static Trunk / Fusion 提供的 route bias / context
当前 ligand-protein / ligand-anchor / residue-anchor 动态构图
```

Backbone 不只是重新找口袋，而是在当前状态下回答：

```text
1. 当前 ligand start 是否在合理 pocket 附近
2. 当前应该关注哪些 anchor / residue
3. 当前动态几何边可信还是会被 noisy pose 带偏
4. 哪些 pocket residue 应该进入 refinement context
5. Decoder 后续应该读取怎样的 h_lig / h_res / h_anchor 表征
```

Backbone 输出：

```text
h_lig / h_res / h_anchor
p_anchor
p_res
dynamic context features
debug_cross / bb coverage diagnostics
```

推理时 Backbone 的角色：

```text
在 predicted pocket 附近做 dynamic calibration，不负责从任意远处重新全局找口袋。
```

---

### 1.4 Decoder：pocket-local full-DOF refinement

Decoder 负责输出结构更新：

```text
ligand:
  v_trans
  omega
  theta_dot

protein:
  chi_dot
  residue-frame translation / rotation
  lowrank local/domain motion

aux:
  interaction/contact
  clash/energy proxy
  confidence / affinity, later
```

Decoder 应该工作在：

```text
ligand 已经被放到候选 pocket 附近
Backbone context 已经覆盖 pocket residues/contact residues
```

而不是从全局随机 pose 直接做 blind relocation。

---

## 2. 推理时应该怎么做

推理时没有 holo 答案，因此不能使用训练里的 `true-pocket` oracle。真正可用的是：

```text
pred-pocket
```

也就是：

```text
由 Static Trunk 预测 pocket，然后 ligand 放到 predicted pocket 附近。
```

---

### 2.1 推理总流程

推荐推理流程：

```text
Step 1. Static Trunk 全局预测 pocket prior
Step 2. 对 top anchors 做 clustering / NMS，得到 top-K pocket centers
Step 3. 每个 pocket 生成多个 ligand starts
Step 4. Backbone 对每个 start 做 dynamic pocket calibration
Step 5. 可选 recenter 一次
Step 6. Decoder 做 pocket-local full-DOF refinement
Step 7. 所有 candidates 排序，输出 top structures
```

整体图示：

```text
apo protein + ligand
        ↓
Static Trunk
        ↓
route_logits_anchor / route_logits_res / contact-distance prior
        ↓
top-K predicted pockets
        ↓
ligand starts around each pocket
        ↓
Static Fusion + Backbone
        ↓
p_anchor / p_res / h_lig / h_res / h_anchor
        ↓
Decoder refinement
        ↓
candidate complex bank
        ↓
ranking
```

---

### 2.2 Step 1：Static Trunk 产生 top-K pocket proposal

推理时先跑 Static Trunk，得到：

```text
route_logits_anchor
route_logits_res
contact_logits
distance_logits
```

其中 `route_logits_anchor` 用于找 pocket center。

推荐不要直接取 top-K individual anchors，而是：

```text
1. 取 topM anchors，例如 topM = 32 或 64
2. 按空间距离做聚类 / NMS
3. 每个 cluster 计算 score-weighted center
4. 取 topK pocket clusters
```

推荐参数：

```text
topM anchors: 32 ~ 64
cluster_radius: 6 ~ 8 Å
topK pockets: 3 ~ 5
```

每个 pocket center 可以用：

```text
center_k = Σ softmax(score_i within cluster) * anchor_pos_i
```

---

### 2.3 Step 2：为每个 pocket 构造 pocket residue context

对每个候选 pocket，结合：

```text
route_logits_res
anchor-near residues
static ligand-residue route prior
```

构造：

```text
pocket_res_mask_k
```

这个 mask 后续用于：

```text
1. Backbone context selection
2. flexible residue selection
3. interaction candidate construction
4. clash/energy local scope
5. decoder local refinement scope
```

推荐保留：

```text
top_res = 32 ~ 96
```

具体大小视蛋白规模和显存而定。

---

### 2.4 Step 3：每个 pocket 生成多个 ligand starts

推理时不应该只用一个 pocket、一个 start。

推荐：

```text
topK_pockets = 3 ~ 5
starts_per_pocket = 8 ~ 32
total candidates = 24 ~ 160
```

每个 start：

```text
ligand center = predicted_pocket_center + local jitter
ligand orientation = random SO(3) / multi-rotation
ligand torsion = RDKit conformer / seed conformer / torsion perturbation
```

推荐：

```text
center_jitter_std = 1.0 ~ 2.5 Å
center_jitter_max = 3.0 ~ 4.0 Å
```

推理时如果 ligand seed 来自 RDKit conformer，天然对应下一阶段的 `c_rdkit_torsion_fullpose_repair` 训练目标。

---

### 2.5 Step 4：Backbone dynamic calibration

每个 ligand start 放到 predicted pocket 后，跑：

```text
Static Fusion + Backbone
```

得到：

```text
p_anchor
p_res
h_lig / h_res / h_anchor
```

推理时 `p_anchor` 的用途：

```text
1. 动态 pocket center
2. 判断当前 candidate 是否仍然在合理口袋
3. 可选 recenter
4. ranking confidence 特征
```

`p_res` 的用途：

```text
1. 选择 refinement residues
2. 选择 flexible side chains
3. 构造 ligand-residue candidate pairs
4. 限制 interaction / clash / energy 计算范围
```

---

### 2.6 Step 5：可选 recenter 一次

推理时可以模仿训练里的 step2 recenter，但不要过度使用。

流程：

```text
1. 先按 Static Trunk predicted pocket 放置 ligand
2. 跑一次 Backbone 得到 p_anchor
3. 用 p_anchor 计算 dynamic pocket center
4. 如果 dynamic center 没偏离 static center 太远，则把 ligand center 往 dynamic center 移一点
```

公式：

```text
new_center = old_center + alpha * (dynamic_center - old_center)
```

推荐：

```text
alpha = 0.25 ~ 0.50
只 recenter 1 次
```

保护规则：

```text
if distance(dynamic_center, static_center) < 8 Å:
    recenter
else:
    keep static center
```

原因：

```text
如果 dynamic center 跑得离 static pocket 太远，可能说明 Backbone 被当前 pose 带偏，不应该盲目跟随。
```

---

### 2.7 Step 6：Decoder pocket-local refinement

完成 optional recenter 后，进入 refinement steps。

每一步：

```text
current ligand/protein state x_t
        ↓
Static Trunk prior / cached prior
        ↓
Static Fusion + Backbone
        ↓
Decoder
        ↓
v_trans / omega / theta_dot / chi_dot / residue-frame update
        ↓
update state
```

推荐：

```text
num_refine_steps = 20 ~ 50
```

注意：

```text
Decoder refinement 应该发生在 predicted pocket local context 内。
不要让 ligand 从 far-global 随机状态开始。
```

---

### 2.8 Step 7：candidate ranking

推理最终会产生多个 candidates。

排序可以使用：

```text
1. p_anchor confidence / entropy
2. p_res pocket consistency
3. interaction/contact consistency
4. clash penalty
5. ligand strain / torsion plausibility
6. future CoLDDT confidence
7. future affinity prediction
```

在 confidence/affinity 头尚未完善前，可用临时 score：

```text
score =
  + belief_anchor_top_score
  - p_anchor_entropy
  + interaction/contact score
  - clash_penalty
  - ligand strain penalty
```

最终输出 top-N candidates，而不是单一结构。

---

## 3. 训练必须如何对齐推理

推理时的真实分布是：

```text
Static Trunk predicted pocket
        ↓
ligand 放到 predicted pocket 附近
        ↓
Backbone calibration
        ↓
Decoder local refinement
```

所以 refinement 训练时必须主要构造这种状态：

```text
good predicted-pocket local starts
```

而不是大量：

```text
far-global starts
wrong-pocket starts with full-DOF loss
```

否则训练与推理不对齐。

---

## 4. Refinement 训练的总体设计

### 4.1 全链路打开，而不是只训 Decoder

Refinement 训练应该打开：

```text
Static Trunk
Static Fusion
Backbone
Decoder
```

原因：

```text
推理时 Decoder 读到的是 Backbone 融合 Static prior 后的状态表征。
如果只训 Decoder，Backbone 仍停留在 locator 阶段，只知道找 pocket，不一定知道怎么支持 full-DOF refinement。
```

但全打开不等于同等学习率。

推荐 LR 分组：

```text
Decoder:       1.0x
Backbone:      0.5x ~ 1.0x
Static Fusion: 0.5x ~ 1.0x
Static Trunk:  0.1x ~ 0.3x
```

如果基础学习率是：

```text
lr = 1e-5
```

可以使用：

```text
Decoder:       1e-5
Backbone:      5e-6 ~ 1e-5
Static Fusion: 5e-6 ~ 1e-5
Static Trunk:  1e-6 ~ 3e-6
```

目的：

```text
1. Decoder 主学习 full-DOF update
2. Backbone 学 refinement-ready representation
3. Static Fusion 学 prior injection
4. Static Trunk 保持已有 locator 能力，避免被 refinement loss 拉坏
```

---

### 4.2 训练样本类型

Refinement 训练不应该直接照搬 locator 阶段的四类状态。应该改成：

```text
oracle-local
good-pred-local
hard-pred-local
bad/wrong/far rejection
```

#### A. oracle-local

定义：

```text
ligand 放到真实 holo pocket 附近
```

用途：

```text
bootstrap decoder 的 pocket-local refinement 能力
```

训练：

```text
full-DOF loss weight = 1.0
```

#### B. good-pred-local

定义：

```text
ligand 放到 Static Trunk predicted pocket 附近
并且 predicted pocket center 到 holo center 的 DCC < 6 Å
```

用途：

```text
最接近推理分布，是后续训练主体
```

训练：

```text
full-DOF loss weight = 1.0
```

#### C. hard-pred-local

定义：

```text
6 Å <= DCC(pred_center, holo_center) < 8~10 Å
```

用途：

```text
增加 local refinement 鲁棒性
```

训练：

```text
full-DOF loss weight = 0.2 ~ 0.7
```

#### D. bad/wrong/far

定义：

```text
DCC >= 10 Å
或 intentionally wrong/far pocket
```

用途：

```text
训练 rejection / confidence / ranking
```

训练：

```text
full-DOF loss weight = 0
```

不要让 bad/wrong/far 样本训练强 pose/torsion/chi 更新，否则模型会重新学习 global relocation。

---

### 4.3 推荐 curriculum

#### R1：初期，先学会局部精修

```text
oracle-local:        50% ~ 60%
good-pred-local:     30% ~ 40%
hard-pred-local:      5% ~ 10%
bad/wrong/far:        0% ~ 5%
```

#### R2：中期，更接近推理

```text
oracle-local:        30%
good-pred-local:     50%
hard-pred-local:     15%
bad/wrong/far:        5%
```

#### R3：后期，推理匹配 + ranking

```text
oracle-local:        15% ~ 20%
good-pred-local:     60%
hard-pred-local:     10% ~ 15%
bad/wrong/far:        5% ~ 10%
```

注意：

```text
bad/wrong/far 在 refinement 训练中主要用于 confidence/ranking/rejection，
不是用于 full-DOF pose loss。
```

---

## 5. ligand 如何放到口袋内

### 5.1 选择 pocket center

#### oracle-local

```text
chosen_pocket_center = holo_ligand_center
```

#### predicted-local

```text
1. Static Trunk route_logits_anchor
2. top anchors clustering / NMS
3. 得到 predicted_pocket_center
4. 训练时计算 DCC(predicted_pocket_center, holo_ligand_center)
5. 根据 DCC 决定 full-DOF loss 权重
```

---

### 5.2 ligand center placement

给定 ligand conformer 坐标 `x_lig`：

```text
lig_center = mean(x_lig)
x_centered = x_lig - lig_center
```

然后：

```text
x_start = R @ x_centered + chosen_pocket_center + clipped_jitter
```

推荐 jitter：

```text
jitter_std = 1.0 ~ 2.5 Å
jitter_max = 3.0 ~ 4.0 Å
```

局部平移必须限制在口袋内：

```text
distance(mean(x_start), chosen_pocket_center) <= 4 ~ 6 Å
```

不要让 translation noise 把 ligand 推出口袋。

---

### 5.3 口袋内加噪顺序

推荐顺序：

```text
1. 选择 chosen_pocket_center
2. 选择 ligand conformer
3. 应用 c_rdkit_torsion_fullpose_repair / torsion noise
4. torsion 后 recenter 到 chosen_pocket_center
5. 应用 rotation noise
6. 应用 clipped local translation noise
7. containment / coverage check
8. 根据质量决定 full_dof_weight
```

为什么 torsion 后要 recenter：

```text
RDKit torsion / internal conformer change 会改变 ligand atom distribution 和 center。
如果不 recenter，torsion 噪声会间接造成 translation drift，把 ligand 推出口袋。
```

关键点：

```text
如果是 predicted-pocket start，torsion 后应该 recenter 到 predicted_pocket_center，
不是无条件 recenter 到 holo center。
```

---

## 6. 使用 c_rdkit_torsion_fullpose_repair

你决定使用：

```text
c_rdkit_torsion_fullpose_repair
```

这是合理的，尤其适合 pocket-local refinement。

它的语义是：

```text
ligand 已经在 pocket 内
但内部 torsion / conformer 像 RDKit conformer
模型需要修回 holo/crystal torsion
```

因此它应该这样用：

```text
先决定 ligand 放在哪个 pocket
        ↓
把 ligand center 放到 pocket 内
        ↓
用 RDKit C-mode 改 ligand internal torsion
        ↓
torsion 后 recenter
        ↓
再做 rotation/local translation noise
```

不要把 RDKit C-mode 当作“放入口袋”的方法。它只负责 ligand internal conformer repair。

---

### 6.1 推荐 C-mode curriculum

初期不要直接全强度 hard C-mode。

#### R1 early

```text
train_mode: c_rdkit_torsion_fullpose_repair 或 b_rdkit_bias 到 c-mode 过渡
rdkit_bias_beta_max: 0.3 ~ 0.5
rdkit_hard_frac: 0.15 ~ 0.25
torsion cap: 60° ~ 75°
```

#### R1 middle

```text
rdkit_bias_beta_max: 0.5 ~ 0.8
rdkit_hard_frac: 0.25 ~ 0.35
torsion cap: 75° ~ 90°
```

#### R1 hard / later

```text
rdkit_bias_beta_max: 1.0
rdkit_hard_frac: 0.35 ~ 0.45
torsion cap: 90° ~ 105°
```

如果你已经确认 C-mode 运行稳定，可以直接从中等强度开始，但仍建议通过 containment / coverage check 限制坏样本。

---

## 7. Translation / Rotation / Torsion 加噪建议

### 7.1 Translation noise：必须 pocket-local

推荐：

```text
easy:
  sigma_trans = 1.0 ~ 2.0 Å
  max_trans = 3.0 Å

normal:
  sigma_trans = 2.0 ~ 3.0 Å
  max_trans = 5.0 Å

hard-local:
  sigma_trans = 3.0 ~ 4.0 Å
  max_trans = 6.0 Å
```

加完 translation 后做 containment：

```text
if distance(lig_center, chosen_pocket_center) > keep_radius:
    project back to keep_radius
```

推荐：

```text
keep_radius = 5 ~ 6 Å
```

---

### 7.2 Rotation noise：可以比 translation 更强

Rotation 不会直接把 ligand center 推出口袋，因此可以更难：

```text
early:
  rotation_sigma = 0.3 ~ 0.6 rad

middle:
  rotation_sigma = 0.6 ~ 1.0 rad

hard-local:
  rotation_sigma = 1.0 ~ 1.35 rad
```

也可以少量加入 large flip，但比例不要太高。

---

### 7.3 Torsion noise：由 C-mode 主导

下一阶段 torsion 建议由：

```text
c_rdkit_torsion_fullpose_repair
```

主导，同时保留：

```text
safe fallback
resample zero bias
torsion cap
torsion 后 recenter
```

---

## 8. full_dof_weight gating

训练时知道 holo center，可以用 DCC 和 coverage 决定是否给 full-DOF loss。

### 8.1 基于 predicted pocket DCC

```text
oracle:
  full_dof_weight = 1.0

pred DCC < 6 Å:
  full_dof_weight = 1.0

6 Å <= DCC < 8 Å:
  full_dof_weight = 0.5 ~ 0.7

8 Å <= DCC < 10 Å:
  full_dof_weight = 0.2 ~ 0.3

DCC >= 10 Å:
  full_dof_weight = 0.0
```

### 8.2 基于 Backbone coverage / contact coverage

构造完 noisy start 后，记录：

```text
bb_res_cover
bb_contact_res_cover
lig_start_center_d_to_holo
lig_start_center_d_to_chosen_pocket
clash_ratio
```

可进一步调整：

```text
if bb_res_cover < 0.5:
    full_dof_weight *= 0.5

if bb_contact_res_cover < 0.3:
    full_dof_weight *= 0.3

if center_d_to_holo > 10 Å:
    full_dof_weight = 0
```

目标：

```text
只有真正处于 pocket-local 可修正范围内的样本，才训练 full-DOF update。
```

---

## 9. Refinement 阶段 loss 设计

### 9.1 full-DOF 主 loss

打开：

```text
w_trans
w_rot
w_torsion
w_torsion_amp
w_torsion_sign

w_chi
w_res_tr
w_res_rot
w_lowrank_res_tr
w_lowrank_res_rot
```

但每个样本乘：

```text
full_dof_weight
```

bad/wrong/far 样本的 full-DOF loss 应该为 0。

---

### 9.2 保留 locator / belief 辅助 loss

为了防止精修训练破坏已有 pocket locator，保留小权重：

```text
w_static_anchor_route
w_belief_anchor
w_belief_res
w_belief_static_consistency
```

推荐 refinement 阶段权重低于 locator 阶段：

```text
w_static_anchor_route: 0.02 ~ 0.04
w_belief_anchor:       0.03 ~ 0.05
w_belief_res:          0.01 ~ 0.02
w_static_consistency:  0.005 ~ 0.02
```

---

### 9.3 interaction / clash 辅助

精修阶段应逐步打开：

```text
interaction pair/contact
distance/contact geometry
clash/energy proxy
```

但建议一开始不要太强。先让：

```text
pose / torsion / local protein flexibility
```

学起来，再逐步提高 interaction / clash 权重。

---

## 10. 训练-推理对齐表

| 项目 | 推理时 | 训练时应该怎么对齐 |
|---|---|---|
| 口袋来源 | Static Trunk predicted top-K pocket | 训练中大量使用 good predicted-pocket starts |
| ligand 初始 center | predicted pocket center + jitter | 用 Static Trunk predicted center；训练时按 DCC 过滤 |
| ligand orientation | random / multi-start | random rotation / rotation noise |
| ligand torsion | RDKit/seed conformer | `c_rdkit_torsion_fullpose_repair` |
| translation | 小范围局部扰动 | clipped local translation，不把 ligand 推出口袋 |
| Backbone | dynamic calibration | 训练 Backbone + Fusion，不只训 Decoder |
| Decoder | pocket-local refinement | full-DOF loss 只给 local-good samples |
| wrong/far | ranking/reject | 不做强 full-DOF loss，只做 confidence/rejection |
| 输出 | candidate bank + ranking | 训练应包含多 pocket、多 start、ranking/confidence 负样本 |

---

## 11. 推荐实现接口

建议在 batch 构造 / trainer 中显式加入：

```python
pocket_center_override: Optional[Tensor[B, 3]]
pocket_refine_mode: Optional[Tensor[B]]
full_dof_weight: Optional[Tensor[B]]
chosen_pocket_dcc: Optional[Tensor[B]]
```

对于 predicted-pocket start：

```python
target_start_center = predicted_pocket_center + clipped_jitter
dt0 = target_start_center - holo_ligand_center
```

这一步很关键。否则 ligand 仍然只是围绕 holo center 加噪，而没有真正变成 predicted-pocket refinement。

---

## 12. 推理伪代码

```python
def infer_complex(model, apo_protein, ligand):
    # 1. Static global pocket proposal
    static_prior = model.static_trunk(apo_protein, ligand)

    pockets = cluster_top_anchors(
        anchor_pos=apo_protein.anchor_pos,
        anchor_score=static_prior.route_logits_anchor,
        topM=64,
        cluster_radius=6.0,
        topK=5,
    )

    candidates = []

    for pocket in pockets:
        pocket_center = pocket.center

        pocket_res_mask = build_pocket_res_mask(
            route_logits_res=static_prior.route_logits_res,
            pocket_center=pocket_center,
            top_res=64,
        )

        starts = generate_ligand_starts(
            ligand=ligand,
            center=pocket_center,
            n=16,
            center_jitter_std=2.0,
            center_jitter_max=4.0,
            random_rotation=True,
            use_rdkit_conformer=True,
        )

        for x0 in starts:
            # Backbone calibration
            out = model.forward_backbone(
                apo_protein=apo_protein,
                ligand_state=x0,
                static_prior=static_prior,
                pocket_res_mask=pocket_res_mask,
                t=initial_t,
            )

            dynamic_center = weighted_anchor_center(
                anchor_pos=apo_protein.anchor_pos,
                p_anchor=out.p_anchor,
            )

            # optional one-time recenter
            if distance(dynamic_center, pocket_center) < 8.0:
                x0 = recenter_ligand(x0, dynamic_center, alpha=0.3)

            # refinement
            final_state = model.refine_with_decoder(
                x0=x0,
                static_prior=static_prior,
                num_steps=30,
                pocket_res_prior=out.p_res,
            )

            score = rank_candidate(
                final_state,
                p_anchor=out.p_anchor,
                p_res=out.p_res,
                static_prior=static_prior,
            )

            candidates.append((score, final_state))

    candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
    return candidates
```

---

## 13. Refinement 训练伪代码

```python
def build_refinement_training_state(batch, static_prior):
    holo_center = batch.holo_ligand_coords.mean(dim=0)

    mode = sample_mode({
        "oracle_local": 0.50,
        "good_pred_local": 0.35,
        "hard_pred_local": 0.10,
        "bad_reject": 0.05,
    })

    if mode == "oracle_local":
        chosen_center = holo_center
        full_dof_weight = 1.0

    else:
        pred_pockets = cluster_top_anchors(static_prior.route_logits_anchor)
        pocket = sample_predicted_pocket(pred_pockets)
        chosen_center = pocket.center
        dcc = distance(chosen_center, holo_center)

        if dcc < 6.0:
            full_dof_weight = 1.0
        elif dcc < 8.0:
            full_dof_weight = 0.7
        elif dcc < 10.0:
            full_dof_weight = 0.3
        else:
            full_dof_weight = 0.0

    # 1. choose ligand conformer
    lig = batch.seed_or_rdkit_ligand_coords

    # 2. apply c-mode RDKit torsion repair noise
    lig = apply_c_rdkit_torsion_fullpose_repair(lig)

    # 3. recenter after torsion to chosen pocket center
    lig = lig - lig.mean(dim=0) + chosen_center

    # 4. random rotation around chosen center
    R = sample_so3_noise()
    lig = rotate_about_center(lig, chosen_center, R)

    # 5. clipped local translation
    delta = clipped_gaussian_3d(std=2.0, max_norm=4.0)
    lig = lig + delta

    # 6. keep inside pocket
    lig = project_center_within_radius(
        lig,
        center=chosen_center,
        radius=6.0,
    )

    # 7. optional coverage/containment gating
    coverage = compute_backbone_coverage_probe(...)
    if coverage.bb_contact_res_cover < 0.3:
        full_dof_weight *= 0.3

    return lig, full_dof_weight, mode
```

---

## 14. 需要监控的关键指标

### 14.1 推理/训练对齐指标

```text
pocket_refine_mode_oracle_frac
pocket_refine_mode_good_pred_frac
pocket_refine_mode_hard_pred_frac
pocket_refine_mode_bad_frac

pocket_refine_pred_dcc_mean
pocket_refine_pred_dcc_lt6
pocket_refine_pred_dcc_lt8
pocket_refine_full_dof_weight_mean
```

### 14.2 ligand start 是否真的在口袋内

```text
lig_start_center_d_to_chosen_pocket
lig_start_center_d_to_holo
lig_start_dcc_lt4
lig_start_dcc_lt6
lig_start_dcc_lt8
```

### 14.3 Backbone context coverage

```text
bb_anchor_cover6
bb_res_cover
bb_contact_res_cover

bb_mode_oracle_res_cover
bb_mode_good_pred_res_cover
bb_mode_hard_pred_res_cover
bb_mode_bad_res_cover
```

### 14.4 refinement 质量

```text
ligand_rmsd_after_refine
translation_error
rotation_error
torsion_mae
chi_mae
clash_score
interaction_recall
contact_consistency
```

### 14.5 防遗忘

```text
static_anchor_dcc_mean
static_anchor_top5_hit
static_anchor_top10_hit
belief_anchor_dcc_mean
belief_res_recall20
```

如果 refinement 阶段这些快速恶化，说明 Trunk/Backbone 被 full-DOF loss 拉坏，需要降低 Static Trunk LR 或提高 locator auxiliary loss。

---

## 15. 当前项目下一步建议

基于当前 locator 结果：

```text
Static top5/top10 已经较高
Backbone belief 明显优于 Static prior
bb_res_cover 约 78%
bb_contact_res_cover 约 59%
```

下一步不应该继续无限只训 locator，而应该进入：

```text
full-chain pocket-local refinement
```

推荐第一轮：

```text
1. 使用 c_rdkit_torsion_fullpose_repair
2. Trunk / Fusion / Backbone / Decoder 全链路打开
3. Static Trunk 低 LR
4. 训练样本以 oracle-local + good-pred-local 为主
5. predicted pocket 按 DCC 过滤
6. translation 只做 pocket-local clipped noise
7. torsion 后 recenter 到 chosen pocket center
8. bad/wrong/far 不做 full-DOF 强监督
9. 保留小权重 locator/belief auxiliary，防止遗忘
```

---

## 16. 最终总结

推理时：

```text
Static Trunk top-K pocket
        ↓
predicted pocket ligand starts
        ↓
Backbone calibration
        ↓
Decoder pocket-local full-DOF refinement
        ↓
candidate ranking
```

训练时：

```text
用同样的 predicted-pocket start 分布训练
        ↓
辅以 oracle-local bootstrap
        ↓
C-mode RDKit torsion repair
        ↓
translation 限制在 pocket 内
        ↓
只对 local-good samples 加 full-DOF loss
        ↓
bad/wrong/far 只做 rejection/confidence
```

最关键的一句话：

> **训练必须模拟推理：推理从 predicted pocket 附近开始，训练也必须从 predicted pocket 附近开始；推理要全链路 Trunk/Fusion/Backbone/Decoder 协同，训练也必须全链路打开，而不是只训 Decoder。**
---

## 17. 2026-07-05 Implemented R0 Oracle-Pocket Refinement Entry

当前代码已经增加一个和 locator-only 明确分开的 R0 refinement 入口：

```text
configs/train_coflowdock_pocket_refine_R0_oracle.yaml
pocket_refine_joint=1
pocket_refine_mode=oracle
pocket_locator_joint=0
```

这个阶段的目的不是继续找口袋，也不是马上训练 predicted-pocket full-DOF，而是先证明：

```text
给定正确口袋内的 ligand noisy start，
Dynamic Backbone + Strict Decoder 的 local residue / protein atom /
candidate interaction context 是否覆盖了应该参与精修的口袋范围。
```

新增监控字段：

```text
pref_current_center_dcc
pref_res_cover
pref_res_precision
pref_atom_cover
pref_atom_precision
pref_atom_contact_res_cover
pref_inter_pair_coverage
pref_candidate_pairs
pref_full_dof_weight
```

解释：

```text
pref_res_cover:
  true pocket residues 中有多少进入 strict decoder local_res。

pref_atom_cover:
  native ligand-protein atom contacts 中有多少 protein atom 进入 local atom context。

pref_atom_contact_res_cover:
  native atom-contact 的 parent residues 中有多少进入 local_res。

pref_inter_pair_coverage:
  interaction sidecar positive candidate pairs 中有多少被当前 candidate-pair set 覆盖。

pref_full_dof_weight:
  当前样本实际作用到 pose/torsion/protein/inter dynamic losses 的标量。
  R0 oracle 模式默认应该为 1.0。
```

R0 smoke 建议先跑 500-1000 step。判断顺序：

```text
1. 没有 NaN / OOM / catastrophic skip
2. pref_res_cover、pref_atom_cover、pref_atom_contact_res_cover 足够高
3. pref_inter_pair_coverage 不长期接近 0
4. strict_se3_decoder / allres_chi / lowrank head 梯度非零且稳定
5. translation / rotation / torsion / chi / fullres / lowrank loss 没有爆炸
```

如果 R0 coverage 低，先改 local context / atom context / candidate-pair
budget；如果 coverage 高但 loss 或梯度异常，再调 full-DOF 权重和 decoder
学习率。R0 健康后，下一步才是 good-pred-local / hard-pred-local refinement。
bad/wrong/far-global 仍不作为 full-DOF relocation 主目标。

## 18. 2026-07-05 R0a Code-Review Follow-Up

The first pocket-local refinement run is now R0a oracle-local coverage smoke, not a mixed R0/R1 training phase. The implemented config keeps `p_refine=1.0` and sets `dof_schedule_enable=0`, so the base DOF schedule cannot reduce the oracle-local fraction. It also disables hard local corruption, freezes Static Trunk training, zeroes Static auxiliary losses, and leaves fullres / low-rank receptor losses off.

R0a should answer one question: when the ligand starts inside the correct pocket, does the downstream full-DOF path actually see the residues, protein atoms, active chi residues, and candidate interaction pairs that matter for native contacts? The added diagnostics are `pref_native_contact_res_recall_4p5/6A/8A`, `pref_active_chi_contact_res_coverage_*`, `pref_atom_cover`, `pref_atom_contact_res_cover`, `pref_inter_pair_coverage`, and cap-hit flags. If these are weak, tune local context budgets before increasing DOF weights. If these are healthy, proceed to R1 oracle-local ligand-first / receptor-light warmup.
