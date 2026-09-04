#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "PROJECT_PARAMETER_DICTIONARY_FULL.md"


@dataclass
class ArgSpec:
    opts: list[str]
    dest: str
    kwargs: dict[str, Any]


@dataclass
class FieldSpec:
    name: str
    annotation: str
    default: Any


def literal(node: ast.AST | None) -> Any:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [literal(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return [literal(elt) for elt in node.elts]
    if isinstance(node, ast.Set):
        return [literal(elt) for elt in node.elts]
    if isinstance(node, ast.Dict):
        return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Name):
        return {"__name__": node.id}
    if isinstance(node, ast.Attribute):
        base = literal(node.value)
        if isinstance(base, dict) and "__name__" in base:
            return {"__name__": f"{base['__name__']}.{node.attr}"}
        return {"__name__": ast.unparse(node)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = literal(node.operand)
        if isinstance(val, (int, float)):
            return -val
    try:
        return ast.literal_eval(node)
    except Exception:
        try:
            return ast.unparse(node)
        except Exception:
            return repr(node)


def derive_dest(opts: list[Any], kwargs: dict[str, Any]) -> str:
    if "dest" in kwargs and isinstance(kwargs["dest"], str):
        return kwargs["dest"]
    str_opts = [o for o in opts if isinstance(o, str)]
    for opt in str_opts:
        if opt.startswith("--"):
            return opt[2:].replace("-", "_")
    if str_opts:
        return str_opts[0].lstrip("-").replace("-", "_")
    return "unknown"


def parse_argparse_args(path: Path) -> list[ArgSpec]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[ArgSpec] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "add_argument":
            continue
        opts = [literal(arg) for arg in node.args]
        kwargs = {kw.arg: literal(kw.value) for kw in node.keywords if kw.arg}
        dest = derive_dest(opts, kwargs)
        out.append(ArgSpec(opts=[str(o) for o in opts], dest=dest, kwargs=kwargs))
    return out


def parse_train_config(path: Path) -> list[FieldSpec]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TrainConfig":
            out: list[FieldSpec] = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    ann = ast.unparse(item.annotation) if item.annotation is not None else ""
                    default = literal(item.value) if item.value is not None else None
                    out.append(FieldSpec(name=item.target.id, annotation=ann, default=default))
            return out
    raise RuntimeError(f"TrainConfig not found in {path}")


def fmt_default(value: Any) -> str:
    if isinstance(value, str):
        return "''" if value == "" else repr(value)
    if value is None:
        return "None"
    if isinstance(value, list):
        return "[" + ", ".join(fmt_default(v) for v in value) + "]"
    if isinstance(value, dict):
        if "__name__" in value:
            return value["__name__"]
        items = ", ".join(f"{k}: {fmt_default(v)}" for k, v in value.items())
        return "{" + items + "}"
    return str(value)


def fmt_type(kwargs: dict[str, Any]) -> str:
    action = kwargs.get("action")
    if action:
        return f"action={action}"
    t = kwargs.get("type")
    if isinstance(t, dict) and "__name__" in t:
        return t["__name__"]
    if t is not None:
        return str(t)
    nargs = kwargs.get("nargs")
    if nargs is not None:
        return f"nargs={nargs}"
    choices = kwargs.get("choices")
    if choices is not None:
        return "choices=" + fmt_default(choices)
    return "-"


def effective_default(kwargs: dict[str, Any]) -> Any:
    if "default" in kwargs:
        return kwargs.get("default")
    action = kwargs.get("action")
    if action == "store_true":
        return False
    if action == "store_false":
        return True
    if kwargs.get("required"):
        return "<required>"
    return None


def md_escape(text: Any) -> str:
    s = str(text)
    s = s.replace("|", "\\|")
    s = s.replace("\n", "<br>")
    return s


def arg_help(arg: ArgSpec) -> str:
    help_v = arg.kwargs.get("help", "")
    if isinstance(help_v, dict) and help_v.get("__name__") == "argparse.SUPPRESS":
        return ""
    if help_v == "argparse.SUPPRESS":
        return ""
    return str(help_v or "").strip()


def build_train_category(arg: ArgSpec) -> str:
    d = arg.dest
    if d in {"cache_root", "cache_roots", "outdir", "device", "seed", "epochs", "steps_per_epoch", "batch_size", "num_workers", "overfit"}:
        return "训练入口 / 数据 / 基本节奏"
    if d in {"log_every", "save_every_epoch", "save_every_steps", "resume", "resume_auto", "resume_strict"} or d.startswith(("resume", "save_", "log_", "amp", "ema", "memory_probe", "empty_cache", "cpu_offload", "optimizer_state_cpu_offload")):
        return "恢复训练 / 精度 / 显存 / 日志"
    if d in {"lr", "weight_decay", "grad_clip", "grad_accum_steps"} or d.startswith("lr_mult_"):
        return "优化器 / 学习率"
    if d in {"train_mode"} or d.startswith(("proj_", "rdkit_", "a_mix_")) or d in {
        "use_esm_sidecar",
        "use_protein_atom_sidecar",
        "use_protein_flex",
        "use_protein_flex_sidecar",
        "use_interaction_sidecar",
        "use_rdkit_torsion_sidecar",
        "strip_interaction_from_forward",
        "strip_flex_label_masks_from_forward",
        "use_current_pose_flex_masks_forward",
        "allow_label_interaction_forward",
    }:
        return "监督模式 / RDKit 偏置 / Sidecar 策略"
    if d.startswith(("t_", "p_", "trans_", "rot_", "torsion_", "recenter_")) and not d.startswith(("train_", "torsion_head_", "torsion_residual_")):
        return "Flow Matching / 扰动课程 / 采样"
    if d.startswith("field_") or d in {"prot_atom_feat_dim"}:
        return "主模型容量 / 图构造 / 特征维度"
    if d.startswith(("current_pose_", "flex_", "inter_", "pose_", "torsion_head_", "torsion_residual_", "flex_pose_")):
        return "柔性口袋 / 交互分支 / 局部 refine"
    if d.startswith("belief_"):
        return "Belief / Pocket 监督"
    if d.startswith("generated_pose_repair_"):
        return "Generated Pose Repair"
    if d.startswith("w_"):
        return "Loss 权重"
    if d.startswith(("energy_", "use_energy_")):
        return "Energy / Clash / 物理正则"
    if d.startswith("sample_"):
        return "样本选择 / 课程数据策略"
    if d.startswith(("oom_", "hard_sample_", "debug_", "detail_", "catastrophic_")) or d in {"skip_oom", "skip_catastrophic_step"}:
        return "OOM / 稳定性 / 调试"
    return "其他 / 兼容保留"


def build_prepare_category(arg: ArgSpec) -> str:
    d = arg.dest
    if d in {"mode", "cache_root", "input_root", "csv_path", "id_col", "protein_pdb_col", "protein_seq_col", "lig_path_col", "lig_smiles_col", "start_row", "limit_rows", "stages", "link_inputs", "require_graph_ok"}:
        return "prepare_cache 总控 / 数据入口"
    if d.startswith(("fold_",)):
        return "prepare_cache 蛋白折叠阶段"
    if d.startswith(("lig_",)):
        return "prepare_cache 配体构象阶段"
    if d in {"build_cache_script", "build_cache_args"} or d.startswith(("gpus", "max_gpus", "wait_for_gpu", "gpu_poll_sec")):
        return "prepare_cache build_cache 调度"
    if d.startswith(("esm_",)):
        return "prepare_cache ESM sidecar"
    if d.startswith(("energy_",)):
        return "prepare_cache energy sidecar"
    if d.startswith(("interaction_",)):
        return "prepare_cache interaction sidecar"
    if d.startswith(("protatom_",)):
        return "prepare_cache protein atom static sidecar"
    if d.startswith(("protflex_",)):
        return "prepare_cache protein flex sidecar"
    if d.startswith(("rdkittorsion_",)):
        return "prepare_cache RDKit torsion sidecar"
    if d == "cpu_workers":
        return "prepare_cache 通用并行度"
    return "prepare_cache 其他"


def build_cache_category(arg: ArgSpec) -> str:
    d = arg.dest
    if d in {"config", "input_root", "output_root", "n_jobs", "limit"}:
        return "build_cache 基础入口"
    if d.startswith("seed_") or d == "seed":
        return "build_cache 种子构象生成"
    if d.startswith("inter_"):
        return "build_cache 配体初始姿态 / 对接扰动"
    if d.startswith("anchor_"):
        return "build_cache pocket anchor 构建"
    return "build_cache 其他"


def generic_category(_: ArgSpec) -> str:
    return "参数"


SPECIAL_NOTES = {
    "steps_per_epoch": "当值 <= 0 时，trainer 会自动改成当前 dataloader 的长度。",
    "train_mode": "核心监督模式开关；`a_proj`/`a_crystal`/`a_mix`/`b_rdkit_bias`/`c_rdkit_torsion_fullpose_repair` 会改变 GT 选择与偏置策略。",
    "use_energy_chi_local_loss": "兼容别名；归一化后映射到 `use_energy_chi_torque_loss`。",
    "w_energy_chi_local": "兼容别名；归一化后映射到 `w_energy_chi_torque`。",
    "rdkit_bias_beta_max": "若 `train_mode` 为 `b_rdkit_bias` 且该值为 0，脚本会自动设为 0.5；若为 `c_rdkit_torsion_fullpose_repair`，自动设为 1.0。",
    "generated_pose_repair_enable": "置 1 后必须提供 `generated_pose_repair_index`；训练脚本会额外校验相关模式和取值范围。",
    "generated_pose_repair_index": "generated pose repair 样本索引文件；仅在启用 repair 时必填。",
    "use_esm_sidecar": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_protein_atom_sidecar": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_protein_flex": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_protein_flex_sidecar": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_interaction_sidecar": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_rdkit_torsion_sidecar": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_energy_clash_loss": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_energy_physchem_loss": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "use_energy_chi_torque_loss": "trainer 启动时会被 `_force_required_sidecar_policy()` 强制为 True。",
    "strip_interaction_from_forward": "trainer 启动时会被强制为 True，避免标签泄漏到 forward。",
    "strip_flex_label_masks_from_forward": "trainer 启动时会被强制为 True，避免标签泄漏到 forward。",
    "use_current_pose_flex_masks_forward": "trainer 启动时会被强制为 True。",
    "allow_label_interaction_forward": "trainer 启动时会被强制为 False。",
    "build_cache_args": "位置参数；`prepare_cache.py -- ...` 后面的内容会原样透传给 `scripts/build_cache.py`。",
}


TRAINCFG_ONLY_NOTES = OrderedDict(
    [
        ("anchor_feat_dim", "首个 batch 运行时自动探测的 anchor 特征维度，不建议手工传入。"),
        ("atom_feat_dim", "首个 batch 运行时自动探测的 ligand atom 特征维度，不建议手工传入。"),
        ("emergency_ckpt", "收到 SIGTERM / SIGINT 或遭遇 OOM 时，是否尝试额外写一份应急 checkpoint。"),
        ("oom_shrink_energy_ligand_atom_chunk", "OOM 重试时，是否收缩 `energy_ligand_atom_chunk`、`energy_chi_ligand_chunk`、`energy_chi_flex_atom_chunk`。"),
    ]
)


HIDDEN_RUNTIME_KNOBS = OrderedDict(
    [
        ("debug_recent_loss_window", ("100", "recent loss 滑动窗口长度，仅通过 `getattr(cfg, ...)` 读取。")),
        ("flex_max_candidate_pairs", ("512", "interaction / flex 分支候选 pair 总预算；在部分路径上通过 `field_cfg.flex_max_candidate_pairs` 使用。")),
        ("sample_energy_safe_min_filtered", ("384", "样本筛选里 energy-safe 模式的最小过滤后样本数。")),
        ("sample_strict_dedup_bucket_cap", ("256", "严格去重时单 bucket 的并集上限。")),
        ("sample_strict_dedup_pair_cap", ("1500000", "严格去重时 pairwise 检查总预算。")),
        ("sample_strict_dedup_pairwise_group_cap", ("96", "严格去重时 pairwise group 上限。")),
        ("hidden", ("fallback alias", "旧版 `field_hidden` 别名。")),
        ("time_dim", ("fallback alias", "旧版 `field_time_dim` 别名。")),
        ("n_message_steps", ("fallback alias", "旧版 `field_n_message_steps` 别名。")),
        ("k_nearest_anchors", ("fallback alias", "旧版 `field_k_nearest_anchors` 别名。")),
        ("k_la_min", ("fallback alias", "旧版 `field_k_la_min` 别名。")),
        ("k_la_max", ("fallback alias", "旧版 `field_k_la_max` 别名。")),
        ("k_lr_min", ("fallback alias", "旧版 `field_k_lr_min` 别名。")),
        ("k_lr_max", ("fallback alias", "旧版 `field_k_lr_max` 别名。")),
    ]
)


FORCE_OVERRIDES = OrderedDict(
    [
        ("use_esm_sidecar", "True"),
        ("use_protein_atom_sidecar", "True"),
        ("use_protein_flex", "True"),
        ("use_protein_flex_sidecar", "True"),
        ("use_interaction_sidecar", "True"),
        ("use_rdkit_torsion_sidecar", "True"),
        ("energy_sidecar_name", "'energy_sidecar.pt'"),
        ("use_energy_clash_loss", "True"),
        ("use_energy_physchem_loss", "True"),
        ("use_energy_chi_torque_loss", "True"),
        ("strip_interaction_from_forward", "True"),
        ("strip_flex_label_masks_from_forward", "True"),
        ("use_current_pose_flex_masks_forward", "True"),
        ("allow_label_interaction_forward", "False"),
    ]
)


NORMALIZATION_RULES = [
    "`use_energy_chi_local_loss` -> `use_energy_chi_torque_loss`。",
    "`w_energy_chi_local` -> `w_energy_chi_torque`。",
    "`generated_pose_repair_enable=1` 时会强制校验 `generated_pose_repair_index`、`generated_pose_repair_context_mode`、`generated_pose_repair_target_mode` 以及相关概率/区间参数。",
    "`train_mode=b_rdkit_bias` 且 `rdkit_bias_beta_max=0` 时会自动补成 `0.5`。",
    "`train_mode=c_rdkit_torsion_fullpose_repair` 且 `rdkit_bias_beta_max=0` 时会自动补成 `1.0`。",
]


def render_table(rows: list[tuple[str, str, str, str]]) -> str:
    if not rows:
        return "_无_"
    lines = [
        "| 参数 | 默认值 | 类型/动作 | 说明 / 补充 |",
        "| --- | --- | --- | --- |",
    ]
    for name, default, type_s, note in rows:
        lines.append(
            f"| `{md_escape(name)}` | `{md_escape(default)}` | `{md_escape(type_s)}` | {md_escape(note)} |"
        )
    return "\n".join(lines)


def render_grouped_args(title: str, args: list[ArgSpec], categorizer) -> list[str]:
    groups: OrderedDict[str, list[ArgSpec]] = OrderedDict()
    for arg in args:
        groups.setdefault(categorizer(arg), []).append(arg)
    parts = [f"## {title}"]
    for group_name, group_args in groups.items():
        parts.append(f"### {group_name}")
        rows = []
        for arg in group_args:
            note = arg_help(arg)
            extra = SPECIAL_NOTES.get(arg.dest)
            if extra:
                note = f"{note} {extra}".strip()
            rows.append((arg.dest, fmt_default(effective_default(arg.kwargs)), fmt_type(arg.kwargs), note or "-"))
        parts.append(render_table(rows))
        parts.append("")
    return parts


def render_traincfg_only(train_args: list[ArgSpec], cfg_fields: list[FieldSpec]) -> list[str]:
    arg_names = {a.dest for a in train_args}
    cfg_map = {f.name: f for f in cfg_fields}
    only_names = [name for name in cfg_map if name not in arg_names]
    parts = ["## Trainer 内部专用 TrainConfig 字段", ""]
    rows = []
    for name in only_names:
        field = cfg_map[name]
        rows.append((name, fmt_default(field.default), field.annotation or "-", TRAINCFG_ONLY_NOTES.get(name, "仅存在于 TrainConfig，不是公开 CLI 参数。")))
    parts.append(render_table(rows))
    parts.append("")
    return parts


def render_cli_only(train_args: list[ArgSpec], cfg_fields: list[FieldSpec]) -> list[str]:
    cfg_names = {f.name for f in cfg_fields}
    only_args = [a for a in train_args if a.dest not in cfg_names]
    parts = ["## 仅存在于 CLI 的兼容/别名参数", ""]
    rows = []
    for arg in only_args:
        note = SPECIAL_NOTES.get(arg.dest) or arg_help(arg) or "仅在 CLI 归一化阶段使用。"
        rows.append((arg.dest, fmt_default(effective_default(arg.kwargs)), fmt_type(arg.kwargs), note))
    parts.append(render_table(rows))
    parts.append("")
    return parts


def render_hidden_runtime() -> list[str]:
    parts = ["## 代码里通过 `getattr(cfg, ...)` 读取、但不在公开 CLI / TrainConfig 中声明的隐含参数", ""]
    rows = []
    for name, (default, note) in HIDDEN_RUNTIME_KNOBS.items():
        rows.append((name, default, "hidden/runtime", note))
    parts.append(render_table(rows))
    parts.append("")
    return parts


def render_normalization_and_overrides() -> list[str]:
    parts = [
        "## 参数归一化与强制覆盖",
        "",
        "### 训练脚本启动前的归一化规则",
    ]
    for item in NORMALIZATION_RULES:
        parts.append(f"- {item}")
    parts.extend(["", "### trainer 启动后的强制覆盖项", ""])
    rows = [(k, v, "forced", "由 `_force_required_sidecar_policy()` 统一覆盖。") for k, v in FORCE_OVERRIDES.items()]
    parts.append(render_table(rows))
    parts.append("")
    return parts


def render_config_notes() -> list[str]:
    return [
        "## 现有配置文件的实际作用",
        "",
        "- `configs/train_minimal.yaml`：`scripts/train_se3torsion_fm.py` 当前支持 `--config` 读取；正式训练仍以 `configs/train_coflowdock_apo2mol.yaml` 和命令行覆盖为权威来源，这份 minimal 文件只适合作为轻量示例。",
        "- `configs/dataset.yaml`：供 `scripts/build_cache.py --config` 使用，影响缓存构建而不是训练器本身。",
        "",
    ]


def main() -> None:
    train_args = parse_argparse_args(ROOT / "scripts" / "train_se3torsion_fm.py")
    launch_args = parse_argparse_args(ROOT / "scripts" / "launch_train_ddp.py")
    prepare_args = parse_argparse_args(ROOT / "scripts" / "prepare_cache.py")
    build_args = parse_argparse_args(ROOT / "scripts" / "build_cache.py")
    genrep_args = parse_argparse_args(ROOT / "tools" / "build_generated_pose_repair_index.py")
    cfg_fields = parse_train_config(ROOT / "multiflowdock" / "train" / "trainer_se3torsion_fm.py")

    sidecar_files = OrderedDict(
        [
            ("scripts/build_protein_esmembedding_sidecar_v2.py", "ESM embedding sidecar builder"),
            ("scripts/build_energy_sidecar_v2.py", "energy sidecar builder"),
            ("scripts/build_interaction_sidecar_v1_preparecache_compatible_v1_2.py", "interaction sidecar builder"),
            ("scripts/build_protein_atom_static.py", "protein atom static sidecar builder"),
            ("scripts/build_protein_flex_topology_sidecar.py", "protein flex topology sidecar builder"),
            ("scripts/build_rdkit_torsion_sidecar.py", "RDKit torsion sidecar builder"),
        ]
    )
    sidecar_args = [(label, parse_argparse_args(ROOT / rel), rel) for rel, label in sidecar_files.items()]

    lines: list[str] = []
    lines.append("# MultiFlowDock 训练参数全量字典")
    lines.append("")
    lines.append("这份文档按当前代码自动抽取与人工补注混合生成，目标是把**训练本体、DDP launcher、缓存构建、prepare_cache、各类 sidecar builder、generated pose repair index builder**里与训练链路有关的参数一次性列全。")
    lines.append("")
    lines.append("## 范围与完整性")
    lines.append("")
    lines.append(f"- `scripts/train_se3torsion_fm.py`：{len(train_args)} 个 CLI 参数。")
    lines.append(f"- `multiflowdock/train/trainer_se3torsion_fm.py::TrainConfig`：{len(cfg_fields)} 个 dataclass 字段。")
    lines.append(f"- `scripts/launch_train_ddp.py`：{len(launch_args)} 个 launcher 参数（不含 `--` 后透传给训练脚本的部分）。")
    lines.append(f"- `scripts/prepare_cache.py`：{len(prepare_args)} 个参数。")
    lines.append(f"- `scripts/build_cache.py`：{len(build_args)} 个参数。")
    lines.append(f"- `tools/build_generated_pose_repair_index.py`：{len(genrep_args)} 个参数。")
    sidecar_total = sum(len(args) for _, args, _ in sidecar_args)
    lines.append(f"- 6 个 sidecar builder 合计：{sidecar_total} 个参数。")
    lines.append("")
    lines.append("## 生效优先级")
    lines.append("")
    lines.append("`CLI 显式传参 -> 训练脚本归一化/校验 -> TrainConfig 默认值 -> trainer 运行时强制覆盖/自动探测`")
    lines.append("")

    lines.extend(render_normalization_and_overrides())
    lines.extend(render_grouped_args("DDP Launcher 参数（scripts/launch_train_ddp.py）", launch_args, generic_category))
    lines.extend(render_grouped_args("训练主入口参数（scripts/train_se3torsion_fm.py）", train_args, build_train_category))
    lines.extend(render_traincfg_only(train_args, cfg_fields))
    lines.extend(render_cli_only(train_args, cfg_fields))
    lines.extend(render_hidden_runtime())
    lines.extend(render_grouped_args("缓存准备参数（scripts/prepare_cache.py）", prepare_args, build_prepare_category))
    lines.extend(render_grouped_args("缓存构建参数（scripts/build_cache.py）", build_args, build_cache_category))
    for label, args, rel in sidecar_args:
        lines.extend(render_grouped_args(f"{label}（{rel}）", args, generic_category))
    lines.extend(render_grouped_args("Generated Pose Repair Index Builder（tools/build_generated_pose_repair_index.py）", genrep_args, generic_category))
    lines.extend(render_config_notes())

    OUT_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
