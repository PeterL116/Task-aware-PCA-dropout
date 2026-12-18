"""为冻结 checkpoint 分析准备可追溯、固定顺序的 iWildCam v2.0 数据。

仅在显式调用时读取数据。这里不下载数据、不使用训练增强，也不启动训练。
拟合和评估数据均由 WILDS 原始索引选择固定前缀；完整有序清单由入口写盘。
"""

import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler, Subset

from src.analysis.loss_evaluation import _hash_tensor


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 缺少字段 {sorted(set(required) - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV 没有数据：{path}")
    return rows


def validate_eval_preprocess(transform):
    """只接受已知确定性 CLIP/torchvision 变换，未知或随机变换立即拒绝。"""
    from torchvision import transforms

    permitted = {
        transforms.Resize, transforms.CenterCrop, transforms.ToTensor,
        transforms.Normalize, transforms.ConvertImageDtype, transforms.PILToTensor,
    }
    rgb_functions = {
        ("clip.clip", "_convert_image_to_rgb"),
        ("open_clip.transform", "_convert_to_rgb"),
        ("open_clip.transform", "_convert_image_to_rgb"),
    }

    def visit(node):
        if type(node) is transforms.Compose:
            if not node.transforms:
                raise ValueError("评估 Compose 不得为空。")
            return {"type": "Compose", "children": [visit(child) for child in node.transforms]}
        if type(node) in permitted:
            return {"type": type(node).__name__, "repr": repr(node)}
        identity = (getattr(node, "__module__", None), getattr(node, "__name__", None))
        if identity in rgb_functions:
            return {"type": "rgb_conversion", "function": ".".join(identity)}
        raise ValueError(
            "val_preprocess 包含未经确认的变换，拒绝猜测其确定性："
            f"{type(node).__module__}.{type(node).__name__}: {node!r}"
        )

    return visit(transform)


def _seed_worker(worker_id):
    # DataLoader 的 generator 决定 initial_seed；每个 worker 的 Python/NumPy 同步。
    import numpy as np

    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class _RecordedSubset(Dataset):
    """给 WILDSSubset 的每个实际样本附上原始全局索引和稳定 ID。"""

    def __init__(self, dataset, records):
        self.dataset = dataset
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        value = self.dataset[index]
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError("WILDS 样本必须为 (image, label, metadata)。")
        image, label, metadata = value
        record = self.records[index]
        if isinstance(label, torch.Tensor):
            if label.ndim != 0 or label.dtype != torch.int64:
                raise ValueError("WILDS 单样本标签必须是 int64 标量。")
            actual_label = label.item()
        elif type(label) is int:
            actual_label = label
        else:
            raise TypeError("WILDS 标签类型未知，不能猜测类别索引。")
        if actual_label != record["y"]:
            raise ValueError("实际 WILDS 标签与 metadata.csv/样本清单不一致。")
        return {
            "images": image, "labels": label, "metadata": metadata,
            "sample_ids": record["sample_id"], "global_indices": record["global_index"],
        }


class VerifiedSequentialLoader:
    """可重复遍历；核对每批 ID/标签，并逐遍核对实际图像与标签哈希。

    只有读完所选样本才建立/核对完整 pass 哈希。若调用者提前停止，last_pass
    会标 complete=False；入口必须完整使用固定子集，不能把部分遍历当完整来源。
    """

    def __init__(self, loader, records, split):
        self.loader = loader
        self.dataset = loader.dataset
        self.records = records
        self.split = split
        self.first_pass = None
        self.last_pass = None
        self.completed_passes = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        hasher = hashlib.sha256()
        offset = batches = 0
        self.last_pass = {"complete": False, "num_samples": 0, "num_batches": 0, "input_hash": None}
        for batch in self.loader:
            images, labels = batch["images"], batch["labels"]
            if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
                raise ValueError("实际图像 batch 必须是非空 [B,C,H,W] Tensor。")
            if not images.is_floating_point() or not torch.isfinite(images).all():
                raise ValueError("实际图像 batch 必须是有限值浮点 Tensor。")
            if not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64 or tuple(labels.shape) != (images.shape[0],):
                raise ValueError("实际标签 batch 必须是与图像对应的 int64 [B] Tensor。")
            count = images.shape[0]
            expected = self.records[offset:offset + count]
            if len(expected) != count:
                raise ValueError("DataLoader 返回了样本清单以外的数据。")
            if list(batch["sample_ids"]) != [record["sample_id"] for record in expected]:
                raise ValueError("实际样本 ID 或顺序与固定清单不一致。")
            if batch["global_indices"].tolist() != [record["global_index"] for record in expected]:
                raise ValueError("实际 WILDS 全局索引与固定清单不一致。")
            if labels.cpu().tolist() != [record["y"] for record in expected]:
                raise ValueError("实际标签与固定样本清单不一致。")
            _hash_tensor(hasher, "images", images)
            _hash_tensor(hasher, "labels", labels)
            offset += count
            batches += 1
            complete = offset == len(self.records)
            self.last_pass = {
                "complete": complete, "num_samples": offset, "num_batches": batches,
                "input_hash": hasher.hexdigest() if complete else None,
            }
            if complete:
                if self.first_pass is not None and self.last_pass != self.first_pass:
                    raise ValueError(f"{self.split} 的实际图像/标签/顺序/批次边界与首次完整遍历不一致。")
                if self.first_pass is None:
                    self.first_pass = dict(self.last_pass)
                self.completed_passes += 1
            yield batch
        if offset != len(self.records):
            raise ValueError("DataLoader 未返回固定清单中的全部样本。")


def _label_mapping(dataset, metadata, data_dir):
    labels_path = Path(__file__).resolve().parents[1] / "datasets" / "iwildcam_metadata" / "labels.csv"
    rows = _read_csv(labels_path, {"y", "category_id", "name", "english"})
    mapping = []
    for row in rows:
        y = int(row["y"])
        if y >= 99999:  # 与仓库当前 IWildCam.classnames 的筛选规则保持一致。
            continue
        if not row["name"].strip() or not row["english"].strip():
            raise ValueError("labels.csv 的科学名/英文名不得为空。")
        mapping.append({"y": y, "category_id": int(row["category_id"]),
                        "name": row["name"], "english": row["english"]})
    mapping.sort(key=lambda row: row["y"])
    n_classes = int(dataset.n_classes)
    if [row["y"] for row in mapping] != list(range(n_classes)):
        raise ValueError("labels.csv 的类别索引并非与 WILDS n_classes 一致的连续 0..C-1。")
    if len({row["category_id"] for row in mapping}) != n_classes:
        raise ValueError("labels.csv 的 category_id 重复。")
    expected = {row["y"]: row["category_id"] for row in mapping}
    status = {"status": "NOT VERIFIED", "reason": "实际数据未提供可独立验证 y/category_id 的明确字段。"}
    if "category_id" in metadata[0]:
        for row in metadata:
            if int(row["y"]) not in expected or expected[int(row["y"])] != int(row["category_id"]):
                raise ValueError("metadata.csv 的 y/category_id 与分类头 labels.csv 不一致。")
        status = {"status": "PASS", "reason": "metadata.csv 中所有 y/category_id 对应关系匹配 labels.csv。"}
    categories_path = data_dir / "categories.csv"
    category_source = None
    if categories_path.is_file():
        categories = _read_csv(categories_path, set())
        category_source = {"path": str(categories_path), "sha256": _sha256_file(categories_path)}
        if {"y", "category_id"}.issubset(categories[0]):
            pairs = {int(row["y"]): int(row["category_id"]) for row in categories if int(row["y"]) < 99999}
            if pairs != expected:
                raise ValueError("categories.csv 的显式 y/category_id 映射与 labels.csv 不一致。")
            status = {"status": "PASS", "reason": "categories.csv 的显式 y/category_id 完整映射匹配 labels.csv。"}
    return mapping, {
        **status, "labels_path": str(labels_path), "labels_sha256": _sha256_file(labels_path),
        "n_classes": n_classes, "categories_source": category_source,
        "classname_rule": "labels.csv: y<99999; sort y; english.lower() (matches repository IWildCam)",
    }


def prepare_iwildcam_data(
    encoder, *, data_location, fit_split, eval_split, batch_size, workers, seed,
    fit_samples=None, eval_samples=None,
):
    """返回固定 fit/eval loader、类别顺序、来源说明及两份完整有序样本记录。

    不随机子采样：样本上限明确选取 WILDS 对应 split 原始顺序的前 n 项。
    fit/eval split 由调用者明确指定；本函数不会暗中替换 split 或启用下载。
    """
    import wilds

    for name, value, minimum in (("batch_size", batch_size, 1), ("workers", workers, 0), ("seed", seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} 必须是 >= {minimum} 的整数。")
    for name, value in (("fit_samples", fit_samples), ("eval_samples", eval_samples)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} 必须是正整数或 None。")
    root = Path(data_location).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在：{root}")
    preprocess = getattr(encoder, "val_preprocess", None)
    transform_description = validate_eval_preprocess(preprocess)
    dataset = wilds.get_dataset(dataset="iwildcam", version="2.0", root_dir=str(root), download=False)
    data_dir = Path(dataset._data_dir).resolve()
    metadata_path = data_dir / "metadata.csv"
    metadata = _read_csv(metadata_path, {"filename", "y", "split"})
    inputs, targets = dataset._input_array, dataset.y_array
    if len(metadata) != len(dataset) or len(inputs) != len(metadata) or len(targets) != len(metadata):
        raise ValueError("WILDS 数组和 metadata.csv 行数不同，不能按行号关联样本。")
    for index, row in enumerate(metadata):
        if str(inputs[index]) != row["filename"] or int(targets[index]) != int(row["y"]):
            raise ValueError(f"metadata.csv 第 {index} 个样本与实际 WILDS 输入/标签数组不对应。")
    mapping, label_mapping = _label_mapping(dataset, metadata, data_dir)
    valid_labels = set(range(len(mapping)))
    if any(int(row["y"]) not in valid_labels for row in metadata):
        raise ValueError("metadata.csv 包含不在分类头类别空间中的 y。")

    def prepare(split, limit):
        if not isinstance(split, str) or split not in dataset.split_dict:
            raise ValueError(f"未知 WILDS split {split!r}；可用值为 {list(dataset.split_dict)}。")
        subset = dataset.get_subset(split, transform=preprocess)
        indices = [int(index) for index in subset.indices]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("WILDS split 为空或包含重复全局索引。")
        if limit is not None:
            if limit > len(indices):
                raise ValueError(f"请求 {limit} 个 {split} 样本，但只存在 {len(indices)} 个。")
            indices = indices[:limit]
            subset = Subset(subset, range(limit))
        records = []
        for index in indices:
            row = metadata[index]
            if int(dataset.split_array[index]) != int(dataset.split_dict[split]):
                raise ValueError("WILDS subset.indices 与 split_array 不一致。")
            if row["split"] not in (split, str(dataset.split_dict[split])):
                raise ValueError("metadata.csv 的 split 与 WILDS 实际 split 不一致。")
            image_id = row.get("image_id", "").strip()
            records.append({"sample_id": image_id or row["filename"], "global_index": index,
                            "y": int(row["y"]), "split": split, "filename": row["filename"]})
        if len({record["sample_id"] for record in records}) != len(records):
            raise ValueError("所选 split 的 image_id/filename 不能唯一标识样本。")
        recorded = _RecordedSubset(subset, records)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            recorded, batch_size=batch_size, shuffle=False, sampler=SequentialSampler(recorded),
            num_workers=workers, drop_last=False, worker_init_fn=_seed_worker, generator=generator,
            persistent_workers=False,
        )
        return VerifiedSequentialLoader(loader, records, split), records

    fit_loader, fit_records = prepare(fit_split, fit_samples)
    eval_loader, eval_records = prepare(eval_split, eval_samples)
    fit_indices = {row["global_index"] for row in fit_records}
    eval_indices = {row["global_index"] for row in eval_records}
    provenance = {
        "dataset": "iwildcam", "requested_version": "2.0", "download": False,
        "data_location": str(root), "actual_data_dir": str(data_dir),
        "metadata_path": str(metadata_path), "metadata_sha256": _sha256_file(metadata_path),
        "fit_split": fit_split, "eval_split": eval_split,
        "fit_num_samples": len(fit_records), "eval_num_samples": len(eval_records),
        "fit_eval_overlap_count": len(fit_indices & eval_indices),
        "sample_selection": "fixed prefix of WILDS subset.indices; no random subsampling",
        "fit_record_sha256": hashlib.sha256(json.dumps(fit_records, sort_keys=True).encode("utf-8")).hexdigest(),
        "eval_record_sha256": hashlib.sha256(json.dumps(eval_records, sort_keys=True).encode("utf-8")).hexdigest(),
        "preprocess": transform_description, "preprocess_repr": repr(preprocess),
        "shuffle": False, "drop_last": False, "sampler": "SequentialSampler",
        "batch_size": batch_size, "workers": workers, "seed": seed,
        "label_mapping": label_mapping,
        "class_mapping_status": {
            "status": "verified" if label_mapping["status"] == "PASS" else "NOT VERIFIED",
            "reason": label_mapping["reason"],
            "evidence": {
                "labels_csv": label_mapping["labels_path"],
                "labels_sha256": label_mapping["labels_sha256"],
                "metadata_sha256": _sha256_file(metadata_path),
                "categories_source": label_mapping["categories_source"],
            },
        },
        "input_hash_scope": "actual image/label dtype, shape, bytes and batch boundaries; per complete traversal",
    }
    fit_loader.provenance = {
        "split": fit_split, "num_samples": len(fit_records),
        "record_sha256": provenance["fit_record_sha256"], "metadata_sha256": provenance["metadata_sha256"],
    }
    eval_loader.provenance = {
        "split": eval_split, "num_samples": len(eval_records),
        "record_sha256": provenance["eval_record_sha256"], "metadata_sha256": provenance["metadata_sha256"],
    }
    return {"fit_loader": fit_loader, "eval_loader": eval_loader,
            "classnames": [row["english"].lower() for row in mapping], "class_mapping": mapping,
            "provenance": provenance, "fit_records": fit_records, "eval_records": eval_records}


def write_sample_records(path, records):
    """仅创建新的 CSV；保留实际消费顺序，不覆盖已有实验清单。"""
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "global_index", "y", "split", "filename"])
        writer.writeheader()
        writer.writerows(records)
