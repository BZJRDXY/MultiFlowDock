# CoFlowDock PT V2 三个网页 GPT 专项复核提示词

当前版本日期：2026-08-09

这份文件替代 2026-08-03 的旧分工。网页 GPT 现在只负责各自领域的
代码审读、文献调研、证据复核和问题裁决；不再修改项目代码，也不再返回
候选项目 ZIP。主 Codex 负责跨领域统筹、最终编码、测试和服务器命令。

使用方法：将下面三份提示词分别发给数据/PT、配体扭转、蛋白质自由度三个
网页 GPT。每个网页只收到自己的提示词和同一份最新项目 ZIP；不要让任何
一个网页替其他领域作决定，也不要让它宣布 PT V2 已经可以全量生产。

## 三份提示词共同遵守的合同

1. 网页上传时文件名可能自动加数字。文件名不是版本合同；开始工作时计算
   收到项目 ZIP 的 SHA256，并在报告中记录。若用户同时给出预期 SHA256，
   必须先核对；不一致就停止并报告 `BASELINE_MISMATCH`。
2. 必须重新审读当前 ZIP 中的真实代码、测试和规范。旧报告、其他 AI 的文字
   和提示词中的候选问题只能作为线索，不能替代复现。
3. 每项结论必须标成以下之一：

```text
CONFIRMED_CURRENT_CODE
CONFIRMED_SERVER_EVIDENCE
PRIMARY_SOURCE_SUPPORTED
HYPOTHESIS_REQUIRING_EXPERIMENT
STALE_HISTORICAL
NOT_REPRODUCED_ON_CURRENT_BASELINE
```

4. 重要科学或软件合同必须同时对照：当前 MultiFlowDock 代码；官方源码、
   官方规范或原始论文；本项目需要的最小决定性实验。没有服务器真实产物时
   必须写 `NOT_RUN_REQUIRES_SERVER_DATA`，不得用 synthetic 结果冒充全量结果。
5. 本轮不写代码、不改文件、不返回 ZIP、不建立第二套 V2 框架。输出一份
   中文 Markdown 报告即可。报告必须把“PT 制作前硬阻塞”“PT 全量后审计项”
   和“只影响以后 Dynamic/闭环、当前可记录但不阻塞 PT”分开。
6. 已确认的正式 AIDocking V2 根是：

```text
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105
```

APObind 已发布 10,514/10,514；Apo2Mol 已发布 24,590/24,590。不要重新讨论
RAW authority、CCD/mmCIF 下载或重建 AIDocking。当前主线只允许：

```text
正式 AIDocking V2
-> 修紧现有 PT builder
-> 一次混合 PT smoke
-> 两个数据集全量 PT
-> 一次全量只读科学/合同审计
```

---

# 提示词一：数据与 PT 生产合同复核

你只负责 MultiFlowDock 的 **AIDocking V2 -> PT V2** 生产、身份映射、
INPUT/TARGET 所有权、UID、原子/残基顺序、发布、loader/collate、命名兼容、
构建性能和验收流程。不要讨论 RAW/CCD recovery，不要设计 ligand rotor，
不要决定 protein motion，也不要修改模型或 loss。

请审读最新项目 ZIP，重点检查：

```text
multiflowdock/data_v2/contracts.py
multiflowdock/data_v2/aidocking.py
multiflowdock/data_v2/pt_builder.py
multiflowdock/data_v2/loader.py
multiflowdock/chemistry/torsion_v2/identity.py
multiflowdock/chemistry/torsion_v2/schema.py
scripts/build_coflowdock_data_v2.py
scripts/build_coflowdock_pt_v05_sidecars.py
tests/data_v2/
06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md
CoFlowDock_V2_Prebuild_Audit_Ledger.md
```

当前协调者发现了四个候选硬问题。必须逐项在当前代码上复现或否定：

1. AIDocking 已把 `ligand_identity.sdf` 定义为 chemistry authority，把
   `ligand_holo_target.sdf` 定义为坐标 carrier，并提供
   `read_admitted_ligand_pair(..., bind_target_coordinates_to_identity=True)`；
   但 PT builder 似乎再次独立解析和 canonicalize target SDF。判断这是否会让
   模糊 stereo/序列化差异重新改变 target graph，给出唯一最小修复合同。
2. `HeavyIdentity` 内已有 `canonical_to_source` 和
   `source_to_canonical_heavy`，但正式 PT tensor payload 似乎只保存 UID，
   没有保存可逆索引数组。核验 AIDocking artifact 顺序、PT canonical 顺序、
   seed、target、torsion、bond、projection 和模型 token 是否可逐项闭合。
3. 样本/root `build_uid` 是否真正绑定了完整的 resolved torsion protocol、
   reachability protocol、conformer policy、protein mapping/altloc/symmetry/
   frame/chi target protocol、ESM 模型与参数；不能只绑定一个 schema 名称。
4. `build_coflowdock_pt_v05_sidecars.py` 的 `_fix_1d/_fix_2d` 是否会对生产
   必填 target 静默截断、补零或制造默认张量。明确哪些字段必须 fail-closed，
   哪些仅是有明确计数和 provenance 的 legacy compatibility。

还必须回答：

- `generator_training` 是否是两个正式 PT 根的唯一正确 profile；
- 通用框架如何显式表示未来“只有 holo、没有 apo”的数据集：不得把 holo
  静默复制成 apo，也不得制造柔性 target；应明确进入何种 rigid/static profile
  或被 generator-training fail-closed。当前两个正式根的合同不得因此改变；
- V1 的 `raw_sample_id` 目录名、OOM blacklist 和旧模型需要的字段如何兼容，
  哪些错误字段必须有意修正；
- PT-V1 -> PT-V2 应是 exact resume、weights warm start 还是数据迁移新运行；
- input-only 是否保证零次打开 TARGET，strict loader 是否校验 root/sample/hash；
- atomic sample publish、root manifest-last、recover-incomplete 是否闭合；
- 当前 root build 是顺序循环。用户要求数据处理默认 CPU 24 核；请给出最简单、
  可确定复现的并行边界，尤其 ESM GPU 阶段是否应单独串行/批处理，不能为了
  加速破坏 manifest 顺序、hash、原子性或显存边界；
- 一次混合 smoke 应覆盖哪些样本桶：两个数据集、APObind RAW-preserved/
  unique recovery/stereo recovery/repair11、torsion action 数量、蛋白映射和
  缺失区间；
- 全量后哪些指标是合同硬失败，哪些只能报告并人工审查。

不要写实现。请给主 Codex 一份“最小修改规格”：准确文件、函数、输入输出、
必须新增的断言和测试，但不要生成 patch。

输出文件名：

```text
MultiFlowDock_PTV2_Data_Contract_Reaudit_20260809.md
```

---

# 提示词二：配体扭转 V2 复核

你只负责 ligand identity、重原子/显式氢政策、rotor 枚举、bond orientation、
rotating group、quad、parent/depth/apply order、action UID、正负号、canonical
seed、corruption/target、replay/reachability、torsion loader/collate adapter，
以及以后 Dynamic 如何消费它。不要修改通用 Data V2，不要讨论 protein DOF，
不要新增 ligand 自由度，本轮不写代码。

请审读最新项目 ZIP，重点检查：

```text
multiflowdock/chemistry/torsion_v2/
multiflowdock/geometry/torsion_v2.py
multiflowdock/data/torsion_v2_adapter.py
multiflowdock/fm/torsion_v2_contract.py
multiflowdock/data_v2/pt_builder.py
scripts/audit_ligand_torsion_v2.py
tests/data_v2/test_protein_and_torsion_contracts.py
CoFlowDock_FM_Torsion_Target_and_Noise_Semantics.md
```

当前实现声称采用：

```text
schema  = coflowdock_ligand_torsion_v2_schema_v1
protocol = coflowdock_ligand_torsion_v2_protocol_v3
sign = rdkit_signed_dihedral_positive_increment
heavy-only action topology
single heavy fragment
largest rigid fragment / canonical rank root
parent-before-child oriented apply order
positive rotating-group update
temporary AddHs，只用于符合冻结规则的化学判断
```

必须以真实源码重现这些说法，不得照抄。外部核验至少使用：

- RDKit 官方源码和 2025.09.6 release 中 strict rotatable-bond SMARTS 的
  PR #9096；同时说明服务器 RDKit 2025.09.4 与冻结的 post-#9096 规则之间
  需要怎样的 bond-level 审计；
- Torsional Diffusion 原始论文/作者仓库；
- DiffDock 原始论文/作者仓库；
- 如引用 AutoDock rooted torsion tree，只能用原始论文或官方源码。

请回答以下问题并明确证据级别：

1. 当前 action identity 是否完整包含 oriented bond、rotating group、quad、
   fragment/root、parent/depth/order、axis sign、identity/mapping/protocol UID；
   validator 和 collate 是否重新计算并 fail-closed，而不是只检查长度。
2. 物理原子顺序到 PT canonical 顺序的可逆数组缺失，会不会使 torsion action、
   seed XYZ 和 holo target 无法证明同序；最小数据合同是什么。
3. canonical minimum-energy seed 的生成是否只读 ligand identity、不读 crystal
   target；conformer failure/energy tie/多 conformer 的确定性政策是否完整。
4. target 是否始终以晶体坐标为目标；canonical->holo reachability 的优化是否
   只允许现有 rigid pose + 已定义 torsions，不暗中增加 bond length/angle、
   ring puckering 或其他自由度。
5. NumPy/Torch/RDKit 三条 signed update、nested group order、inverse replay、
   degenerate axis/quad、silent no-op、symmetry-aware RMSD 是否都有直接测试；
   当前仓库测试若不足，列出最小新增测试。
6. fixed16 中约 0.593 Å 中位、1.969 Å 最大、9/16 >0.5 Å、2/16 >1 Å 的
   历史报告只能说明什么，不能说明什么；全量审计应按 torsion count、ring、
   stereo、显式氢、分子大小如何分桶。不得自动把高 RMSD 样本排除。
7. PT 中正确保存 torsion target 不等于 Dynamic 已正确使用它。请分开审计：
   PT production blocker；loader/collate blocker；以后 closed-loop blocker。
8. 保持 `coflow_lig_tor_target_mode=current_geom` 的边界是否正确；不得建议
   把 legacy sidecar 重新当成正式 current-state teacher。

输出一份最小合同/测试规格，不写 patch，不设计额外自由度。

输出文件名：

```text
MultiFlowDock_PTV2_Ligand_Torsion_Reaudit_20260809.md
```

---

# 提示词三：蛋白质自由度与 PT target 复核

你只负责 apo/holo 蛋白映射、model/altloc、残基和原子顺序、对称原子、
modified/missing residue、显式 validity mask、residue-frame target、全残基 χ
target、stable-core/gauge、蛋白坐标连续性，以及这些 PT targets 与以后 Dynamic
动作的边界。本轮不写代码，不讨论 ligand rotor，不修改通用 Data V2。

硬边界：low-rank/domain motion 已由项目所有者决定删除，并已从 active
model/config/loss/runtime 删除。PT V2 必须写 `RETIRED_NOT_BUILT`，不得恢复、
重命名或提出替代 low-rank/domain head。保留的候选蛋白自由度只有：

```text
full-residue frame translation/rotation targets
all-residue K=4 chi targets
已有 local chi/frame context
Dynamic p_anchor / p_res（不属于 PT target authority）
```

请审读最新项目 ZIP，重点检查：

```text
multiflowdock/coflowdock/apo2mol.py
scripts/build_coflowdock_pt_v05_sidecars.py
multiflowdock/data_v2/pt_builder.py
multiflowdock/train/trainer_se3torsion_fm.py
tests/data_v2/test_protein_and_torsion_contracts.py
tests/data_v2/test_v05_mask_contract.py
01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md
08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md
CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md
```

外部核验必须优先使用：

- AlphaFold 2 原始论文补充材料和官方源码，或 OpenFold 官方实现，用于 rigid
  group、backbone frame、χ 定义和 ambiguous atom 规则；
- DynamicBind 原始论文和作者仓库，用来比较“它实际允许的蛋白运动”而不是
  根据论文标题类比；
- 用户提供的《Calculation of minimum energy pathways in transport proteins》
  原文，用来核验 ColdBridge/路径先验的适用边界。不得把 endpoint target 或
  插值 sidecar 直接宣称为物理最低能路径。

请逐项裁决：

1. exact-first + injective sequence/Hungarian chain/residue mapping 是否合理；
   重复链、插入码、modified residue、缺失连续区间如何 fail/mask/report。
2. altloc 是否在 residue level 一致选择；model 选择是否冻结；ASP/GLU/PHE/TYR
   对称原子修正是否与 AlphaFold/OpenFold 定义一致，并保存修正计数。
3. target protein atoms 是否严格重排到 apo input physical order；INPUT/TARGET
   atom keys、mask 和 target-valid 必须怎样证明闭合。
4. N-CA-C frame、holo-to-apo alignment、translation/rotation target、χ endpoint
   wrap 和 K=4 mask 的数学定义是否一致；哪些 residue 必须 invalid。
5. `stable_core_mask` 是 holo/target 派生时，只能作为 TARGET_ONLY gauge/audit，
   不能进入 blind forward、route、action selection 或 inference。当前代码是否
   仍有泄漏路径；若有，区分 PT blocker 与 Dynamic blocker。
6. `_fix_1d/_fix_2d` 的静默补零是否会把“字段缺失”伪装成“有效零动作”；
   required target/mask 应怎样 fail-closed。
7. frame+chi oracle replay、peptide C-N 连续性、frame-only 与 frame+chi RMSD、
   stable-core fallback、unmapped/holo-only/frame-invalid/连续缺失区间，哪些是
   PT 发布硬合同，哪些必须等全量分布后由人裁决。
8. 目前 all-residue chi head 未证明有 canonical coordinate consumer，frame 也
   尚未证明满足 frame/chi 顺序、local/allres chi 去重、peptide continuity、
   Euler/Heun 一致性和累积 caps。PT 是否可以把它们保存为明确的 TARGET_ONLY
   endpoint labels，同时禁止声称 full-DOF 已闭环；给出准确边界。
9. fixed16 历史报告的 frame+chi oracle RMSD 均值约 0.222 Å、stable-core
   fallback 0/16，只能作为 bounded evidence。全量审计需要哪些分布和失败分类。
10. ColdBridge/CoFlow endpoint/path artifacts 为兼容旧字段保留时，应如何命名
    和写 provenance，才能既支持旧权重，又不把它们误称为真实动力学轨迹。

输出一份“PT 现在必须冻结的蛋白 target 合同”和“以后 Dynamic 闭环仍未解决
的问题”两张分开的表；不要把后者全部升级为当前 PT blocker，也不要写 patch。

输出文件名：

```text
MultiFlowDock_PTV2_Protein_DOF_Reaudit_20260809.md
```

---

# 返回主 Codex 的文件

本轮三个网页分别只返回以下一个 Markdown 文件：

```text
MultiFlowDock_PTV2_Data_Contract_Reaudit_20260809.md
MultiFlowDock_PTV2_Ligand_Torsion_Reaudit_20260809.md
MultiFlowDock_PTV2_Protein_DOF_Reaudit_20260809.md
```

不需要 ZIP、SHA256 sidecar、diff、测试缓存或代码。主 Codex 收齐三份报告后，
将按当前代码与一手证据复核；确认的问题由主 Codex 一次性修入现有 PT 路径，
再给出一次混合 smoke、两个全量 PT 构建和一次全量审计的服务器命令。
