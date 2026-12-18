"""保留 Spearman、Kendall 和 Top-K 交集思路，分析 runner 已保存的 CSV。

仅在明确调用时读取结果；不加载模型、不执行 PCA，也不自动启动实验。
"""

import json
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


def _read_completed_csv(path, required_columns):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"请传入实际存在的 CSV 文件：{path}")
    # 已有部分 CSV 不代表整个实验通过，必须检查同目录的最终运行状态。
    with (path.parent / "run_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("status") != "completed":
        raise ValueError("run_manifest.json 不是 completed，拒绝把中断结果当作完整实验。")
    df = pd.read_csv(path, dtype={
        name: "string" for name in ("module_name", "checkpoint_id", "fit_split", "eval_split",
                                    "token_scope", "input_hash", "ablation_application_status", "checkpoint_sha256")
    })
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少真实输出字段：{sorted(missing)}")
    if df.empty or df[list(required_columns)].isna().any().any():
        raise ValueError("结果为空或必要字段缺失；不会静默删除这些 PC。")
    if not df["module_name"].isin(["attention", "mlp"]).all():
        raise ValueError("module_name 必须是 attention 或 mlp。")
    actual_hash = manifest.get("checkpoint_sha256")
    if actual_hash is not None:
        if "checkpoint_sha256" not in df or df["checkpoint_sha256"].isna().any() or not df["checkpoint_sha256"].eq(actual_hash).all():
            raise ValueError("CSV 与 manifest 的实际 checkpoint SHA256 不一致。")
    return df, manifest


def _numeric_columns(df, columns, integers=()):
    for name in columns:
        df[name] = pd.to_numeric(df[name], errors="raise")
        values = df[name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} 包含 NaN/Inf，不能用于统计。")
        if name in integers:
            if (values < 0).any() or (values != np.floor(values)).any():
                raise ValueError(f"{name} 必须是非负整数。")
            df[name] = df[name].astype("int64")


def _check_component_keys(df, manifest):
    if df.duplicated(["module_name", "component_index"]).any():
        raise ValueError("同一模块存在重复 PC；不能把重复行当独立观察。")
    if not (df["component_number"] == df["component_index"] + 1).all():
        raise ValueError("component_number 必须等于 component_index + 1。")
    if not (df["layer_index"] == manifest["layer_index"]).all():
        raise ValueError("CSV 层索引与 manifest 不一致。")
    for name in ("individual_ratio", "cumulative_ratio"):
        if ((df[name] < 0) | (df[name] > 1 + 1e-8)).any():
            raise ValueError(f"{name} 必须是 0–1 的解释比例。")


def load_component_losses(x: Union[str, Path]) -> pd.DataFrame:
    """读真实 component_losses.csv，并核对 PC、输入、来源及完成数量。

    返回按 module_name/component_index 排序的表；不把 Attention/MLP 混合。
    要求保留同目录的 run_manifest.json，支持移动整个实验目录后读取。
    """
    integers = ["layer_index", "component_index", "component_number", "num_samples",
                "num_batches", "hook_applications", "hook_samples"]
    numbers = integers + ["individual_ratio", "cumulative_ratio", "baseline_ce", "ablated_ce", "delta_ce"]
    sources = ["checkpoint_id", "fit_split", "eval_split", "token_scope"]
    required = numbers + sources + ["module_name", "input_hash", "ablation_application_status"]
    df, manifest = _read_completed_csv(x, required)
    _numeric_columns(df, numbers, integers)
    _check_component_keys(df, manifest)
    if manifest["token_scope"] not in ("cls", "all_tokens"):
        raise ValueError("未知的 token_scope，不能确定消融对象。")
    for name in sources:
        if not (df[name].astype(str) == str(manifest[name])).all():
            raise ValueError(f"{name} 与 manifest 不一致，不能合并不同实验。")
    if df["input_hash"].nunique() != 1 or df["num_samples"].nunique() != 1 or df["num_batches"].nunique() != 1:
        raise ValueError("不同 PC 的评估输入或样本/Batch 数不同。")
    if (df[["num_samples", "num_batches"]] < 1).any().any():
        raise ValueError("评估样本数与 Batch 数必须为正。")
    if not (df["ablation_application_status"] == "applied").all():
        raise ValueError("存在未实际应用消融的记录。")
    if not (df["hook_applications"] == df["num_batches"]).all() or not (df["hook_samples"] == df["num_samples"]).all():
        raise ValueError("Hook 计数与评估数量不对应。")
    if (df[["baseline_ce", "ablated_ce"]] < 0).any().any():
        raise ValueError("CE 不能为负。")
    if not np.allclose(df["baseline_ce"], df["baseline_ce"].iloc[0], rtol=1e-9, atol=1e-12):
        raise ValueError("不同 PC 没有共用同一 Baseline CE。")
    if not np.allclose(df["delta_ce"], df["ablated_ce"] - df["baseline_ce"], rtol=1e-7, atol=1e-12):
        raise ValueError("delta_ce 不等于 ablated_ce - baseline_ce。")
    expected = {(name, j) for name, indices in manifest["component_indices"].items() for j in indices}
    actual = set(zip(df["module_name"], df["component_index"]))
    if actual != expected or len(df) != manifest["completed_components"]:
        raise ValueError("CSV 的 PC 清单或行数与 manifest 不一致。")
    return df.sort_values(["module_name", "component_index"]).reset_index(drop=True)


def load_pca_ratios(x: Union[str, Path]) -> pd.DataFrame:
    """供累计曲线读取完整 D 行；不能只读消融 CSV 的前 R 项后重新归一化。"""
    integers = ["layer_index", "component_index", "component_number", "N", "D", "selected_R"]
    numbers = integers + ["individual_ratio", "cumulative_ratio"]
    df, manifest = _read_completed_csv(x, numbers + ["module_name", "basis_retained"])
    _numeric_columns(df, numbers, integers)
    _check_component_keys(df, manifest)
    flags = df["basis_retained"].astype(str).str.lower()
    if not flags.isin(["true", "false"]).all():
        raise ValueError("basis_retained 必须是 True/False。")
    df["basis_retained"] = flags == "true"
    if set(df["module_name"]) != {"attention", "mlp"}:
        raise ValueError("完整 PCA 比例表应分别包含 Attention 和 MLP。")
    df = df.sort_values(["module_name", "component_index"]).reset_index(drop=True)
    for name, group in df.groupby("module_name", sort=False):
        if any(group[key].nunique() != 1 for key in ("N", "D", "selected_R")):
            raise ValueError(f"{name} 的 PCA 尺寸在同一表中不一致。")
        N, D, R = (int(group[key].iloc[0]) for key in ("N", "D", "selected_R"))
        if not 1 <= R <= min(N - 1, D) or not np.array_equal(group["component_index"], np.arange(D)):
            raise ValueError(f"{name} 不是完整、有效的 D 行 PCA 结果。")
        if not (group["basis_retained"] == (group["component_index"] < R)).all():
            raise ValueError(f"{name} 的 basis_retained 与 selected_R 不一致。")
        cumulative = np.cumsum(group["individual_ratio"].to_numpy())
        if not np.allclose(cumulative, group["cumulative_ratio"], rtol=1e-7, atol=1e-8) or not np.isclose(cumulative[-1], 1.0, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{name} 的累计解释率与独立解释率不对应。")
    return df


def _top_k(group, scores, k):
    # 降序取最大 K 项；并列用真实 component_index 升序，结果不依赖 CSV 行顺序。
    indices = group["component_index"].to_numpy()
    order = np.lexsort((indices, -scores))
    cutoff = scores[order[k - 1]]
    tied_at_boundary = int(np.count_nonzero(scores == cutoff)) > int(np.count_nonzero(scores[order[:k]] == cutoff))
    return indices[order[:k]].tolist(), bool(tied_at_boundary)


def statistical_analysis(
    x: Union[str, Path], *, top_k_metric: str, top_k: int = 90,
    output_path: Union[str, Path, None] = None,
):
    """保留原来的三个指标，返回按模块区分的结果字典，可另存新 JSON。

    top_k_metric 必须明确选择 'delta_ce' 或 'abs_delta_ce'：前者按有符号
    损失增量降序，后者按变化幅度降序。前者并不自动筛掉负值，如果不足 K
    个正值，仍会包含零/负值；结果中的 positive_in_delta_top_k 会如实记录。
    保留原设定 K=90；小规模实验应主动减小 K，不会静默改成 min(K,n)。

    两种相关系数始终比较 individual_ratio 和有符号 delta_ce。
    Spearman 平均秩、Kendall tau-b 处理并列；p 值只作探索性原始输出，
    不把来自同一模型和同一评估集的 PC 当独立重复实验，不自动判显著。
    """
    if top_k_metric not in ("delta_ce", "abs_delta_ce"):
        raise ValueError("请明确选择 top_k_metric='delta_ce' 或 'abs_delta_ce'。")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k 必须是正整数。")
    df = load_component_losses(x)
    if any(len(group) < top_k for _, group in df.groupby("module_name")):
        raise ValueError("top_k 大于某模块实际分析的 PC 数；请显式减小 top_k。")
    # 绘图只复用本文件的 CSV 校验，不应因此强制导入 SciPy。
    from scipy.stats import kendalltau, spearmanr

    result = {
        "source_csv": str(Path(x).expanduser().resolve()),
        "checkpoint_id": str(df["checkpoint_id"].iloc[0]),
        "checkpoint_sha256": str(df["checkpoint_sha256"].iloc[0]) if "checkpoint_sha256" in df and df["checkpoint_sha256"].notna().all() else None,
        "fit_split": str(df["fit_split"].iloc[0]), "eval_split": str(df["eval_split"].iloc[0]),
        "layer_index": int(df["layer_index"].iloc[0]), "token_scope": str(df["token_scope"].iloc[0]),
        "correlation_response": "signed_delta_ce", "top_k_metric": top_k_metric,
        "top_k": top_k, "component_index_base": 0, "tie_breaking": "component_index_ascending",
        "p_value_note": "Exploratory raw p-values; shared model/samples do not provide independent experimental replicates. No CI or significance decision.",
        "modules": {},
    }
    for name, group in df.groupby("module_name", sort=False):
        individual_ratio = group["individual_ratio"].to_numpy()
        delta_ce_loss = group["delta_ce"].to_numpy()
        if len(group) < 3:
            status = "insufficient_components"
        elif np.unique(individual_ratio).size < 2 or np.unique(delta_ce_loss).size < 2:
            status = "constant_input"
        else:
            status = "ok"
        spearman_corr = spearman_p = kendall_corr = kendall_p = None
        if status == "ok":
            spearman_corr, spearman_p = spearmanr(individual_ratio, delta_ce_loss)
            kendall_corr, kendall_p = kendalltau(individual_ratio, delta_ce_loss, variant="b", method="asymptotic")
        # 不把未定义的 NaN 系数写成 0，也不输出非法 JSON NaN。
        def finite_or_none(value):
            return float(value) if value is not None and np.isfinite(value) else None

        Rank_indi_ratio, variance_tie = _top_k(group, individual_ratio, top_k)
        loss_scores = np.abs(delta_ce_loss) if top_k_metric == "abs_delta_ce" else delta_ce_loss
        Rank_delta_loss, loss_tie = _top_k(group, loss_scores, top_k)
        Rank_insc = sorted(set(Rank_indi_ratio).intersection(Rank_delta_loss))
        result["modules"][name] = {
            "num_components": len(group), "correlation_status": status,
            "spearman_corr": finite_or_none(spearman_corr), "spearman_p_raw": finite_or_none(spearman_p),
            "kendall_tau_b": finite_or_none(kendall_corr), "kendall_p_raw": finite_or_none(kendall_p),
            "variance_top_k": Rank_indi_ratio, "delta_top_k": Rank_delta_loss,
            "intersection_components": Rank_insc, "intersection_count": len(Rank_insc),
            "intersection_ratio": len(Rank_insc) / top_k,
            "variance_cutoff_tie": variance_tie, "delta_cutoff_tie": loss_tie,
            "positive_in_delta_top_k": int(group.set_index("component_index").loc[Rank_delta_loss, "delta_ce"].gt(0).sum()),
        }
    if output_path is not None:
        destination = Path(output_path).expanduser().resolve()
        if destination.suffix.lower() != ".json":
            raise ValueError("统计结果 output_path 应为新的 .json 文件。")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    for name, values in result["modules"].items():
        print(f"{name}: Spearman={values['spearman_corr']}, Kendall tau-b={values['kendall_tau_b']}, Top-{top_k} overlap={values['intersection_ratio']:.4f}")
    return result
