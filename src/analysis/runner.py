"""把固定 Baseline、独立逐 PC 消融和结果保存串起来。

这里只定义接口，不加载 checkpoint、不挑选数据、不在 import 时执行实验。
实际调用留在 Host C；statistics.py 和 plots.py 可以直接读取输出 CSV。
"""

import csv
import hashlib
import json
import math
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import torch

from src.analysis.hooks import SingleComponentAblation
from src.analysis.loss_evaluation import _frozen_device, _hash_tensor, evaluate_ce
from src.models.modeling import CLIPEncoder, ClassificationHead


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    """仅替换本次运行自己的 JSON；CSV 则逐行追加并刷盘。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _state_hash(encoder, head) -> str:
    """检查实验前后参数和 buffer 的数值；不保存另一份大模型。"""
    hasher = hashlib.sha256()
    for prefix, module in (("encoder", encoder), ("head", head)):
        for kind, values in (("parameter", module.named_parameters()), ("buffer", module.named_buffers())):
            for name, tensor in values:
                label = f"{prefix}.{kind}.{name}|{tuple(tensor.shape)}"
                # logit_scale 等参数可以是标量，展开后再按原始字节查看。
                _hash_tensor(hasher, label, tensor.detach().reshape(-1))
    return hasher.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_pca(pca_results, checkpoint_id):
    """核对两个模块的数据契约，并复制到 CPU，固定本次使用的基底。"""
    if not isinstance(pca_results, dict) or set(pca_results) != {"attention", "mlp"}:
        raise ValueError("pca_results 必须包含独立的 attention 和 mlp 两份结果。")
    prepared = {}
    for name in ("attention", "mlp"):
        result = dict(pca_results[name])
        if result.get("module_name") != name:
            raise ValueError(f"{name} 的 module_name 与字典键不对应。")
        recorded_id = result.get("checkpoint_id")
        if recorded_id is not None and recorded_id != checkpoint_id:
            raise ValueError(f"{name} PCA 的 checkpoint_id 与本次声明不一致。")
        N, D, R = (result.get(key) for key in ("N", "D", "selected_R"))
        if any(type(value) is not int for value in (N, D, R)) or not 1 <= R <= min(N - 1, D):
            raise ValueError(f"{name} 的 N、D、selected_R 不符合中心化 PCA 的尺寸约束。")
        mean, basis = result.get("mean"), result.get("basis")
        if not isinstance(mean, torch.Tensor) or tuple(mean.shape) != (D,):
            raise ValueError(f"{name} mean 应为 [D]。")
        if not isinstance(basis, torch.Tensor) or tuple(basis.shape) != (D, R):
            raise ValueError(f"{name} basis 应为 [D,selected_R]。")
        if not mean.is_floating_point() or not basis.is_floating_point():
            raise TypeError(f"{name} mean/basis 必须是浮点 Tensor。")
        if not torch.isfinite(mean).all() or not torch.isfinite(basis).all():
            raise ValueError(f"{name} mean/basis 包含 NaN/Inf。")
        result["mean"] = mean.detach().to(device="cpu", copy=True)
        result["basis"] = basis.detach().to(device="cpu", copy=True)
        for key in ("individual_ratio", "cumulative_ratio"):
            values = [float(value) for value in result[key]]
            if len(values) != D or any(not math.isfinite(value) or not 0 <= value <= 1 + 1e-8 for value in values):
                raise ValueError(f"{name} 的 {key} 必须是长度 D 的有限比例列表。")
            result[key] = values
        running = 0.0
        for individual, cumulative in zip(result["individual_ratio"], result["cumulative_ratio"]):
            running += individual
            if not math.isclose(running, cumulative, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError(f"{name} cumulative_ratio 不是 individual_ratio 的累计和。")
        if not math.isclose(running, 1.0, rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"{name} 的解释率未按全部奇异值能量归一化。")
        prepared[name] = result
    if prepared["attention"].get("layer_index") != prepared["mlp"].get("layer_index"):
        raise ValueError("本次对照要求 Attention 和 MLP 来自同一个 Transformer Block。")
    return prepared


def run_component_ablation(
    encoder: CLIPEncoder,
    classification_head: ClassificationHead,
    pca_results: Dict[str, Dict[str, Any]],
    dataloader: Iterable,
    *,
    output_dir: Union[str, Path],
    checkpoint_id: str,
    fit_split: str,
    eval_split: str,
    token_scope: str,
    component_indices: Optional[Mapping[str, Sequence[int]]] = None,
    max_batches: Optional[int] = None,
    baseline_rtol: float = 1e-5,
    baseline_atol: float = 1e-7,
    experiment_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Baseline -> Attention 各 PC -> MLP 各 PC -> 恢复后 Baseline。

    encoder/head 由 checkpoint.py 提前准备，pca_results 由 pca.py 拟合。
    dataloader 必须可重复遍历、shuffle=False，并使用确定性的评估预处理。
    token_scope 必须显式指定 'cls' 或 'all_tokens'；两个选择含义不同。
    output_dir 必须不存在，避免覆盖旧结果；失败后换新目录重跑，不自动续跑。
    checkpoint_id、fit_split、eval_split 是调用者提供的来源声明，不是数据
    无泄漏或 checkpoint 身份的独立证明；推荐用 checkpoint 的 SHA256。

    默认消融两个模块所有已保留方向；小规模检查可显式传入
    component_indices={'attention': [0, 1], 'mlp': [0, 1]} 和 max_batches=1。
    这两个参数都是分析函数参数，不是原训练程序的 argparse 参数。

    返回 baseline、restored_baseline、component_results 和 output_paths。
    不计算统计相关系数，不绘图；不保存逐样本损失或实现 Bootstrap CI。
    """
    for name, value in (("checkpoint_id", checkpoint_id), ("fit_split", fit_split), ("eval_split", eval_split)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} 必须由调用者明确提供。")
    if type(encoder) is not CLIPEncoder or type(classification_head) is not ClassificationHead:
        raise TypeError("请传入冻结的普通 CLIPEncoder 和独立 ClassificationHead。")
    if _frozen_device(encoder, "encoder") != _frozen_device(classification_head, "classification_head"):
        raise ValueError("encoder 与分类头必须位于同一设备。")
    if token_scope not in ("cls", "all_tokens"):
        raise ValueError("token_scope 必须显式选择 'cls' 或 'all_tokens'。")
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_batches 必须为正整数或 None。")
    for tolerance in (baseline_rtol, baseline_atol):
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Baseline 比较容差必须是非负有限值。")
    if isinstance(dataloader, Iterator):
        raise ValueError("不能传单次 iterator/generator；请传可重复遍历的 DataLoader。")
    results = _prepare_pca(pca_results, checkpoint_id)
    identity = dict(getattr(encoder, "_analysis_checkpoint_identity", {}))
    checkpoint_sha256 = identity.get("sha256")
    for name, result in results.items():
        if result.get("encoder_object_id", id(encoder)) != id(encoder):
            raise ValueError(f"{name} PCA 并非由当前内存中的 encoder 对象采集。")
        if checkpoint_sha256 is not None and result.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError(f"{name} PCA 与实际加载 checkpoint 的 SHA256 不一致。")
    metadata = dict(experiment_metadata or {})
    json.dumps(metadata, allow_nan=False)  # 在创建目录之前检查可序列化性。
    if component_indices is not None and (
        not isinstance(component_indices, Mapping) or not component_indices
        or set(component_indices) - set(results)
    ):
        raise ValueError("component_indices 应按 attention/mlp 映射到非空索引列表。")
    selection = {}
    for name in ("attention", "mlp"):
        if component_indices is not None and name not in component_indices:
            continue
        indices = list(range(results[name]["selected_R"])) if component_indices is None else list(component_indices[name])
        if not indices or any(type(j) is not int for j in indices) or len(set(indices)) != len(indices):
            raise ValueError(f"{name} 的 PC 索引必须是非空、无重复的整数列表。")
        # 同时提前核查目标模块、索引和单位向量；此处不会注册 Hook。
        for j in indices:
            SingleComponentAblation(encoder, results[name], j, token_scope=token_scope)
        selection[name] = indices
    for label, model in (("encoder", encoder), ("head", classification_head)):
        for name, module in model.named_modules():
            if module._forward_hooks or module._forward_pre_hooks:
                raise ValueError(f"{label}.{name} 已有前向 Hook，拒绝污染 Baseline。")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    paths = {name: destination / filename for name, filename in (
        ("manifest", "run_manifest.json"), ("baseline", "baseline.json"),
        ("losses", "component_losses.csv"), ("ratios", "pca_ratios.csv"),
        ("artifacts", "pca_artifacts.pt"),
    )}
    manifest = {
        "schema_version": 1, "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_id": checkpoint_id, "fit_split": fit_split, "eval_split": eval_split,
        "checkpoint_sha256": checkpoint_sha256, "checkpoint_file": identity,
        "source_identifiers": "loader_computed_sha256" if checkpoint_sha256 else "caller_declared_not_independently_verified",
        "experiment_metadata": metadata,
        "pca_usage": "in_memory_results; saved artifact is an export, not reloaded for ablation",
        "token_scope": token_scope, "layer_index": results["attention"]["layer_index"],
        "component_indices": selection, "max_batches": max_batches,
        "expected_evaluation_passes": 2 + sum(len(indices) for indices in selection.values()),
        "completed_components": 0, "baseline_rtol": baseline_rtol, "baseline_atol": baseline_atol,
        "torch_version": str(torch.__version__),
        "device": str(next(encoder.parameters()).device),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    rows = []
    try:
        _write_json(paths["manifest"], manifest)
        manifest["state_hash_before"] = _state_hash(encoder, classification_head)
        # 保存的是 PCA 工件和固定分类头 state_dict，不是另一个模型 checkpoint。
        torch.save({
            "pca_results": {
                name: {key: value for key, value in result.items() if key != "encoder_object_id"}
                for name, result in results.items()
            }, "checkpoint_id": checkpoint_id,
            "checkpoint_sha256": checkpoint_sha256, "experiment_metadata": metadata,
            "runtime_encoder_object_id": id(encoder),
            "classification_head_state_dict": {
                key: value.detach().to(device="cpu", copy=True)
                for key, value in classification_head.state_dict().items()
            },
            "classification_head_normalize": classification_head.normalize,
        }, paths["artifacts"])
        manifest["pca_artifact_sha256"] = _file_sha256(paths["artifacts"])
        _write_json(paths["manifest"], manifest)
        with paths["ratios"].open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "module_name", "layer_index", "component_index", "component_number",
                "individual_ratio", "cumulative_ratio", "basis_retained", "N", "D", "selected_R", "checkpoint_sha256",
            ])
            writer.writeheader()
            for name, result in results.items():
                for j in range(result["D"]):
                    writer.writerow({
                        "module_name": name, "layer_index": result["layer_index"],
                        "component_index": j, "component_number": j + 1,
                        "individual_ratio": result["individual_ratio"][j],
                        "cumulative_ratio": result["cumulative_ratio"][j],
                        "basis_retained": j < result["selected_R"],
                        "N": result["N"], "D": result["D"], "selected_R": result["selected_R"],
                        "checkpoint_sha256": checkpoint_sha256,
                    })
        baseline = evaluate_ce(encoder, classification_head, dataloader, max_batches=max_batches)
        _write_json(paths["baseline"], {"initial": baseline, "restored": None})
        fieldnames = [
            "module_name", "layer_index", "component_index", "component_number", "token_scope",
            "individual_ratio", "cumulative_ratio", "baseline_ce", "ablated_ce", "delta_ce",
            "num_samples", "num_batches", "input_hash", "hook_applications", "hook_samples",
            "ablation_application_status", "checkpoint_id", "fit_split", "eval_split", "checkpoint_sha256",
        ]
        with paths["losses"].open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            stream.flush()
            for name, indices in selection.items():
                for j in indices:
                    with SingleComponentAblation(encoder, results[name], j, token_scope=token_scope) as hook:
                        ablated = evaluate_ce(
                            encoder, classification_head, dataloader, max_batches=max_batches,
                            expected_input_hash=baseline["input_hash"],
                        )
                    if hook.application_count != ablated["num_batches"] or hook.applied_sample_count != ablated["num_samples"]:
                        raise RuntimeError("Hook 应用次数/样本数与 CE 评估不匹配。")
                    row = {
                        "module_name": name, "layer_index": results[name]["layer_index"],
                        "component_index": j, "component_number": j + 1, "token_scope": token_scope,
                        "individual_ratio": results[name]["individual_ratio"][j],
                        "cumulative_ratio": results[name]["cumulative_ratio"][j],
                        "baseline_ce": baseline["mean_ce"], "ablated_ce": ablated["mean_ce"],
                        "delta_ce": ablated["mean_ce"] - baseline["mean_ce"],
                        "num_samples": ablated["num_samples"], "num_batches": ablated["num_batches"],
                        "input_hash": ablated["input_hash"], "hook_applications": hook.application_count,
                        "hook_samples": hook.applied_sample_count, "ablation_application_status": "applied",
                        "checkpoint_id": checkpoint_id, "fit_split": fit_split, "eval_split": eval_split,
                        "checkpoint_sha256": checkpoint_sha256,
                    }
                    writer.writerow(row)
                    stream.flush()
                    os.fsync(stream.fileno())
                    rows.append(row)
                    manifest["completed_components"] = len(rows)
                    _write_json(paths["manifest"], manifest)
                    print(f"[{len(rows)}/{sum(map(len, selection.values()))}] {name} PC{j + 1}: delta_ce={row['delta_ce']:.8g}", flush=True)
        # 所有消融 Hook 已移除；确认输入、CE 和模型数值恢复。
        restored = evaluate_ce(
            encoder, classification_head, dataloader, max_batches=max_batches,
            expected_input_hash=baseline["input_hash"],
        )
        _write_json(paths["baseline"], {"initial": baseline, "restored": restored})
        if not math.isclose(restored["mean_ce"], baseline["mean_ce"], rel_tol=baseline_rtol, abs_tol=baseline_atol):
            raise RuntimeError("移除 Hook 后 Baseline CE 未恢复；结果不可直接使用。")
        manifest["state_hash_after"] = _state_hash(encoder, classification_head)
        if manifest["state_hash_after"] != manifest["state_hash_before"]:
            raise RuntimeError("分析前后模型参数或 buffer 发生变化；结果不可直接使用。")
        manifest["status"] = "completed"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(paths["manifest"], manifest)
    except BaseException as error:
        # 包括 Ctrl+C；已刷盘的完整 CSV 行保留，with 会清除当前消融 Hook。
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_json(paths["manifest"], manifest)
        except OSError:
            pass  # 磁盘不可写时保留最初异常，不用日志错误覆盖它。
        raise
    return {
        "baseline": baseline, "restored_baseline": restored, "component_results": rows,
        "output_paths": {name: str(path) for name, path in paths.items()},
    }
