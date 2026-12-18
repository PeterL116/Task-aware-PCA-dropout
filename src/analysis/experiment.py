"""显式运行的冻结 checkpoint 分析入口；不进入 main.py 的训练分支。

Host C: python -m src.analysis.experiment --help
--mode smoke 仅做一个真实评估 Batch 的结构验收；experiment 才拟合/逐 PC 评估。
本入口始终使用一次加载的 encoder、一次构建的 head 及固定评估 loader。
"""

import argparse
import importlib.metadata
import json
import os
import platform
import random
import socket
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ExperimentConfig:
    checkpoint: Path
    data_location: Path
    output_dir: Path
    mode: str
    token_scope: str
    fit_split: str
    eval_split: str
    checkpoint_role: str
    device: str = "cuda:0"
    layer_index: int = 8
    R: int = 384
    batch_size: int = 64
    workers: int = 0
    seed: int = 0
    fit_samples: Optional[int] = None
    eval_samples: Optional[int] = None
    component_count: int = 384
    top_k: int = 90
    include_absolute_top_k: bool = False

    def validate(self):
        if self.mode not in ("smoke", "experiment") or self.token_scope not in ("cls", "all_tokens"):
            raise ValueError("必须明确选择 mode 和 token_scope。")
        if self.checkpoint_role != "no-pca-dropout":
            raise ValueError("本阶段仅接受声明为 no-pca-dropout 的 checkpoint。")
        if self.layer_index != 8 or self.R != 384:
            raise ValueError("第一轮协议固定为零基 layer_index=8、R=384；其他协议需另行设计。")
        if self.fit_split != "train" or self.eval_split not in ("id_val", "val", "id_test", "test"):
            raise ValueError("第一轮只在 train 拟合 PCA；CE split 必须显式选择且与拟合集分开。")
        for name, minimum in (("batch_size", 1), ("workers", 0), ("seed", 0), ("component_count", 1), ("top_k", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} 必须是 >= {minimum} 的整数。")
        if self.component_count > self.R or self.top_k > self.component_count:
            raise ValueError("要求 top_k <= component_count <= R=384；小规模检查请同时减小 Top-K。")
        for name in ("fit_samples", "eval_samples"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} 必须是正整数或 None。")
        if self.mode == "experiment" and self.fit_samples is not None and self.fit_samples <= self.R:
            raise ValueError("中心化 R=384 PCA 至少需要 385 个拟合样本。")
        if self.mode == "smoke" and self.eval_samples is not None and self.eval_samples > self.batch_size:
            raise ValueError("smoke 的 eval_samples 不能超过一个 Batch。")
        if not Path(self.checkpoint).is_file() or Path(self.checkpoint).stat().st_size == 0:
            raise ValueError("checkpoint 必须是实际存在的非空文件。")
        if not Path(self.data_location).is_dir():
            raise ValueError("data_location 必须是本地已经准备好的远程数据根目录。")
        if Path(self.output_dir).exists():
            raise FileExistsError("output_dir 必须是尚不存在的独立实验目录。")


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "data-location", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "experiment"), required=True)
    parser.add_argument("--token-scope", choices=("cls", "all_tokens"), required=True)
    parser.add_argument("--checkpoint-role", choices=("no-pca-dropout",), required=True,
                        help="训练来源声明；文件 SHA256 自动计算，但不证明训练历史。")
    parser.add_argument("--fit-split", choices=("train",), required=True)
    parser.add_argument("--eval-split", choices=("id_val", "val", "id_test", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layer-index", type=int, choices=(8,), default=8)
    parser.add_argument("--rank", dest="R", type=int, choices=(384,), default=384)
    for flag, default in (("batch-size", 64), ("workers", 0), ("seed", 0), ("component-count", 384), ("top-k", 90)):
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument("--fit-samples", type=int, default=None, help="固定 split 原始顺序前 N 项，不随机抽样。")
    parser.add_argument("--eval-samples", type=int, default=None, help="固定 CE 子集；smoke 默认为一个 Batch。")
    parser.add_argument("--include-absolute-top-k", action="store_true", help="额外保存 |Delta CE| 排序，主结果仍为有符号 Delta CE。")
    config = ExperimentConfig(**vars(parser.parse_args(argv)))
    config.validate()
    return config


def _json_config(config):
    return {key: str(value.expanduser().resolve()) if isinstance(value, Path) else value
            for key, value in asdict(config).items()}


def _validate_backbone(encoder):
    visual = encoder.model.visual
    conv = visual.conv1
    blocks = visual.transformer.resblocks
    if tuple(conv.kernel_size) != (16, 16) or conv.out_channels != 768 or len(blocks) != 12:
        raise ValueError("checkpoint 的实际结构不符合本轮 ViT-B/16 (patch16/width768/12 blocks)。")
    return {"patch_size": list(conv.kernel_size), "width": conv.out_channels, "num_blocks": len(blocks),
            "visual_class": f"{type(visual).__module__}.{type(visual).__name__}",
            "pretrained_training_origin": "NOT VERIFIED from architecture or file SHA alone"}


def _validate_pca_rank(results, config):
    """复用已有全谱比例作秩验收，不重新计算或替换 SVD。"""
    import torch

    for name, result in results.items():
        if result["layer_index"] != 8 or result["selected_R"] != 384 or result["D"] != 768:
            raise ValueError(f"{name} 的实际层/基底尺寸不符合第一轮协议。")
        # sigma > max(N,D)*eps*sigma_max；平方后直接比较已有全谱能量比例。
        ratios = result["individual_ratio"]
        rtol = max(result["N"], result["D"]) * torch.finfo(result["basis"].dtype).eps
        cutoff = max(ratios) * rtol ** 2
        numerical_rank = sum(ratio > cutoff for ratio in ratios)
        result["rank_validation"] = {
            "available_centered_rank_bound": min(result["N"] - 1, result["D"]),
            "numerical_rank": numerical_rank, "singular_value_relative_tolerance": rtol,
            "method": "sigma > max(N,D)*eps(input_precision)*sigma_max; derived from full-spectrum ratios",
        }
        if config.R > numerical_rank:
            raise ValueError(f"{name}: R=384 超过按已记录容差得到的数值秩 {numerical_rank}，不能继续正式消融。")


def run_experiment(config):
    """只有显式调用才读取 checkpoint/数据或运行前向；从不创建优化器。"""
    config.validate()
    if platform.system() != "Linux":
        raise RuntimeError("本项目约定在 Host C Linux 执行模型/PCA；Windows 仅编辑与查看结果。")

    # 必须在首次 CUDA 初始化之前设置；Host C 命令同样显式 export 此值。
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
        raise ValueError("确定性 CUDA 评估要求 CUBLAS_WORKSPACE_CONFIG=:4096:8 或 :16:8。")
    import numpy as np
    import torch
    from src.analysis.checkpoint import load_frozen_checkpoint, build_frozen_classifier, sha256_file
    from src.analysis.data import prepare_iwildcam_data, write_sample_records
    from src.analysis.runner import _state_hash, _write_json, run_component_ablation
    from src.analysis.smoke import run_smoke

    # experiment 在 PCA 前先确认后处理依赖可导入，避免数百次前向后才发现缺包。
    if config.mode == "experiment":
        from src.analysis.pca import collect_and_fit_pca
        from src.analysis.statistics import statistical_analysis
        from src.analysis.plots import plot_results
        import scipy.stats
        import matplotlib.backends.backend_agg

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    destination = config.output_dir.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = destination / "experiment_manifest.json"
    config_payload = _json_config(config)
    _write_json(destination / "experiment_config.json", config_payload)
    manifest = {
        "status": "preparing", "mode": config.mode, "started_at": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
        "configuration": _json_config(config), "training_executed": False, "optimizer_updates": 0,
        "checkpoint_role": "caller_declared_no_pca_dropout; training history requires original run evidence",
        "pca_usage": "in-memory PCA objects used directly; pca_artifacts.pt is export only, no reload",
        "primary_top_k_metric": "delta_ce descending (signed); zero/negative values may enter if fewer than K positives",
        "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "full_384_component_analysis": config.component_count == 384,
        "token_scope_note": "PCA always fits CLS outputs; all_tokens applies that CLS-fitted basis to every token",
    }
    _write_json(manifest_path, manifest)
    try:
        manifest["versions"] = {}
        for package in ("torch", "torchvision", "open_clip_torch", "wilds", "numpy", "pandas", "scipy", "matplotlib"):
            try:
                manifest["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                manifest["versions"][package] = "NOT AVAILABLE"
        manifest["analysis_source_sha256"] = {
            str(path.relative_to(Path(__file__).resolve().parent)): sha256_file(path)
            for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        }
        # 唯一加载点；后面不新建、不重新加载 encoder。
        encoder = load_frozen_checkpoint(config.checkpoint, config.device)
        identity = dict(encoder._analysis_checkpoint_identity)
        checkpoint_id = "sha256:" + identity["sha256"]
        config_payload["checkpoint_sha256"] = identity["sha256"]
        _write_json(destination / "experiment_config.json", config_payload)
        manifest["checkpoint"] = identity
        manifest["backbone"] = _validate_backbone(encoder)
        eval_limit = (config.eval_samples or config.batch_size) if config.mode == "smoke" else config.eval_samples
        fit_limit = (config.fit_samples or 1) if config.mode == "smoke" else config.fit_samples
        data = prepare_iwildcam_data(
            encoder, data_location=config.data_location, fit_split=config.fit_split, eval_split=config.eval_split,
            batch_size=config.batch_size, workers=config.workers, seed=config.seed,
            fit_samples=fit_limit, eval_samples=eval_limit,
        )
        if data["provenance"]["fit_eval_overlap_count"]:
            raise ValueError("本轮拟合与 CE 评估样本存在重叠。")
        if config.mode == "experiment" and len(data["fit_records"]) <= config.R:
            raise ValueError("R=384 至少需要 385 个实际拟合样本。")
        manifest["data"] = data["provenance"]
        write_sample_records(destination / "fit_samples.csv", data["fit_records"])
        write_sample_records(destination / "eval_samples.csv", data["eval_records"])
        _write_json(destination / "class_mapping.json", {"classes": data["class_mapping"], "validation": data["provenance"]["label_mapping"]})
        manifest["sample_files"] = {name: {"path": name, "sha256": sha256_file(destination / name)}
                                    for name in ("fit_samples.csv", "eval_samples.csv", "class_mapping.json")}
        # 复用原分类头算法。其类别来源与 data.py 相同，按 y 排序的 labels.csv。
        args = argparse.Namespace(template="iwildcam_template", train_dataset="IWildCam",
                                  data_location=str(config.data_location.expanduser().resolve()), batch_size=config.batch_size)
        head = build_frozen_classifier(args, encoder, classnames=data["classnames"])
        mapping = data["provenance"]["label_mapping"]
        if sha256_file(mapping["labels_path"]) != mapping["labels_sha256"] or head.out_features != len(data["classnames"]):
            raise ValueError("分类头构建期间类别映射发生变化，或输出类别数不对应。")
        initial_state = _state_hash(encoder, head)
        manifest["state_hash_after_head_construction"] = initial_state
        manifest["data"]["fit_records_consumed"] = False
        _write_json(manifest_path, manifest)

        if config.mode == "smoke":
            report = run_smoke(encoder, head, data["eval_loader"], layer_index=config.layer_index,
                               expected_num_classes=len(data["classnames"]), class_mapping_status=mapping)
            report["checkpoint_sha256"] = identity["sha256"]
            _write_json(destination / "smoke_report.json", report)
            manifest["result"] = {
                "smoke_report": "smoke_report.json",
                "files_sha256": {"smoke_report.json": sha256_file(destination / "smoke_report.json")},
            }
        else:
            manifest["status"] = "collecting_pca"
            _write_json(manifest_path, manifest)
            pca_results = collect_and_fit_pca(
                encoder, data["fit_loader"], layer_index=config.layer_index, R=config.R, checkpoint_id=checkpoint_id,
            )
            _validate_pca_rank(pca_results, config)
            if not data["fit_loader"].last_pass or not data["fit_loader"].last_pass["complete"]:
                raise RuntimeError("未完整采集约定拟合集。")
            if _state_hash(encoder, head) != initial_state:
                raise RuntimeError("PCA 采集/拟合后模型或分类头数值发生变化。")
            manifest["data"]["fit_records_consumed"] = True
            manifest["fit_input"] = data["fit_loader"].last_pass
            for result in pca_results.values():
                result["fit_data"] = {"split": config.fit_split, **data["fit_loader"].last_pass,
                                      "sample_file": manifest["sample_files"]["fit_samples.csv"]}
            manifest["pca"] = {name: {key: result[key] for key in ("N", "D", "selected_R", "rank_validation", "checkpoint_sha256")}
                               for name, result in pca_results.items()}
            manifest["status"] = "running_ablation"
            _write_json(manifest_path, manifest)
            result = run_component_ablation(
                encoder, head, pca_results, data["eval_loader"], output_dir=destination / "ablation",
                checkpoint_id=checkpoint_id, fit_split=config.fit_split, eval_split=config.eval_split,
                token_scope=config.token_scope,
                component_indices={name: list(range(config.component_count)) for name in ("attention", "mlp")},
                experiment_metadata={"checkpoint": identity, "config": _json_config(config), "data": data["provenance"],
                                     "fit_input": manifest["fit_input"], "sample_files": manifest["sample_files"]},
            )
            manifest["eval_input"] = data["eval_loader"].last_pass
            if result["baseline"]["input_hash"] != data["eval_loader"].last_pass["input_hash"]:
                raise RuntimeError("评估来源哈希与加权 CE 模块的输入哈希不一致。")
            manifest["status"] = "postprocessing"
            _write_json(manifest_path, manifest)
            losses, ratios = result["output_paths"]["losses"], result["output_paths"]["ratios"]
            statistical_analysis(losses, top_k_metric="delta_ce", top_k=config.top_k,
                                 output_path=destination / "statistics_signed.json")
            if config.include_absolute_top_k:
                statistical_analysis(losses, top_k_metric="abs_delta_ce", top_k=config.top_k,
                                     output_path=destination / "statistics_absolute_supplement.json")
            images = plot_results(losses, ratios, destination / "figures", y_metric="delta_ce")
            manifest["result"] = {"ablation": result["output_paths"], "figures": images,
                                  "primary_statistics": "statistics_signed.json"}
            result_files = {
                "experiment_config.json": destination / "experiment_config.json",
                "statistics_signed.json": destination / "statistics_signed.json",
                "ablation/baseline.json": Path(result["output_paths"]["baseline"]),
                "ablation/run_manifest.json": Path(result["output_paths"]["manifest"]),
                "ablation/component_losses.csv": Path(losses), "ablation/pca_ratios.csv": Path(ratios),
                "ablation/pca_artifacts.pt": Path(result["output_paths"]["artifacts"]),
            }
            if config.include_absolute_top_k:
                result_files["statistics_absolute_supplement.json"] = destination / "statistics_absolute_supplement.json"
            result_files.update({relative: Path(path) for module_paths in images.values() for path in module_paths.values() for relative in [str(Path(path).relative_to(destination))]})
            manifest["result"]["files_sha256"] = {
                relative: sha256_file(path) for relative, path in result_files.items()
            }

        manifest["state_hash_final"] = _state_hash(encoder, head)
        if manifest["state_hash_final"] != initial_state or sha256_file(config.checkpoint) != identity["sha256"]:
            raise RuntimeError("实验前后模型/头数值或原 checkpoint 文件变化，结果不可使用。")
        manifest["checkpoint_sha256_rechecked"] = True
        manifest["eval_loader_completed_passes"] = data["eval_loader"].completed_passes
        manifest["status"] = "completed"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(manifest_path, manifest)
        print(f"{config.mode} completed: {destination}", flush=True)
        return manifest
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_json(manifest_path, manifest)
        except OSError:
            pass
        raise


if __name__ == "__main__":
    run_experiment(parse_config())
