# MultiFlowDock / CoFlowDock

Structure-conditioned flexible protein–ligand docking: Static Trunk provides
pocket information; Dynamic learns joint ligand and receptor refinement with
Flow Matching. Training and evaluation status must be checked in the current
project record before making capability claims.

The project and its experimental Atlas use **ligand** in the broader molecular
sense: ordinary small molecules are one subset. Chemical class and size do not
establish kinematic reachability or model support. See
[ligand complexity and reachability](../MultiFlowDock_file/research/ligand_complexity_and_reachability.md).

## Code and operation

### 项目图谱与三个目录

- **核心目录只收长期维护代码**：`multiflowdock/`、`usfmdock/`、正式或通用的 `scripts/`、`tools/`、配置和回归测试。保留的旧命名 helper 可能仍被生产或回归检查引用，不按名字删除。
- **项目资料与试验代码**：[`../MultiFlowDock_file/`](../MultiFlowDock_file/README.md)，收纳一次性测试／短训／子集拟合脚本、未定稿研究代码、设计与实验复现证据。[归位与 A100 同步规则](AGENTS.md#permanent-file-placement)。
- **临时交付**：[`../临时文件/`](../临时文件/README.md)，外发审查包、桌面导出及展示副本，不作为训练数据/权重/当前状态的唯一来源。
- [完整项目图谱：模块→代码→资料→实验资产](../MultiFlowDock_file/project/PROJECT_OVERVIEW.md#项目图谱2026-11-15导航版)。它是导航，不替代00的实时状态。

旧 `scripts/...`、`tools/...` 路径不存在时，先查 [2026-11-19 增量归位与复现](../MultiFlowDock_file/archive/本地代码整理_20261119/README.md) 或 [2026-11-15 历史源码归档](../MultiFlowDock_file/archive/本地代码清理_20261115/README.md)。归档试验不作为主线入口，历史命令在相应冻结工作区复现。

### Agent接手入口（不需要完整聊天）

从[项目规则](AGENTS.md)和[项目 Skill](.agents/skills/coflowdock-project/SKILL.md)选实际入口。接手运行时，按[00 顶部任务索引](../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md#task-entry)找到对应训练或评测回执。查询训练名单直接读[06 名单维护处](../MultiFlowDock_file/project/06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md#training-population)。分析一个已有结果时，可从该实验的源码、合同和原始记录入手。

跨机器交接须同时提供代码和兄弟资料目录；模型/数据仍在服务器时按00中路径定位。资料或运行证据缺失就指出缺项，不能凭聊天记忆补造状态。本文仅导航，不复制指标和checkpoint注册表。

A100 生成器的 FM 或 RL 改善方案须保持架构、六类自由度并完整继承指定模型参数。Trunk 专项和 PT 制作各依自己的合同执行。[生成器硬合同](../MultiFlowDock_file/project/coflowdock_training_guidance.md#a100-continuation-hard-contract)

- `multiflowdock/`, `usfmdock/`: implementation.
- `scripts/`, `tools/`: training, evaluation and data utilities.
- `configs/`, `tests/`: configurations and tests.
- [AGENTS.md](AGENTS.md) and `.agents/`: persistent agent instructions.

## Project material

Documents live in the sibling directory **`../MultiFlowDock_file/`**.
Keep this directory alongside the code when sharing a complete project workspace.
Training code does not require the documentation checkout.

- [Material index](../MultiFlowDock_file/README.md)
- [Current state](../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md)
- [Training guidance](../MultiFlowDock_file/project/coflowdock_training_guidance.md)
- [PT pipeline](../MultiFlowDock_file/project/MultiFlowDock_PT_Pipeline_README.md)
- [Experimental apo → AIDocking → PT technical record](../MultiFlowDock_file/project/MultiFlowDock_Experimental_Apo_to_AIDocking_PT_Technical_Record.md)
- [项目图谱与历史项目说明](../MultiFlowDock_file/project/PROJECT_OVERVIEW.md)
- [Server raw-data inventory](../MultiFlowDock_file/inventory/DATASETS_RAW_INVENTORY.txt)

Use the current source, run configuration and runtime evidence to resolve stale
statements in historical documentation. See AGENTS.md for storage rules.
