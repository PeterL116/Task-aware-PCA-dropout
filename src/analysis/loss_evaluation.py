"""Baseline 和逐 PC 消融共用的、按实际样本数加权的 CE 评估。

本文件只定义函数。实际调用在 Host C 进行；不会创建优化器或更新模型。
"""

import hashlib
from itertools import islice
from typing import Any, Dict, Iterable, Optional

import torch
from torch.nn import functional as F

from src.models.modeling import CLIPEncoder, ClassificationHead
from src.models.utils import get_logits


def _frozen_device(module: torch.nn.Module, name: str) -> torch.device:
    """只检查状态，不替调用者切换 train/eval、迁移设备或修改参数。"""
    if any(child.training for child in module.modules()):
        raise ValueError(f"{name} 及全部子模块必须处于 eval 模式。")
    parameters = list(module.parameters())
    if not parameters or any(parameter.requires_grad for parameter in parameters):
        raise ValueError(f"{name} 必须具有参数，且所有参数都已冻结。")
    device = parameters[0].device
    if any(parameter.device != device for parameter in parameters):
        raise ValueError(f"{name} 的参数必须位于同一设备。")
    if any(buffer.device != device for buffer in module.buffers()):
        raise ValueError(f"{name} 的 buffer 与参数不在同一设备。")
    return device


def _hash_tensor(hasher, name: str, tensor: torch.Tensor) -> None:
    """哈希实际输入的 dtype、shape 和字节，不能用 metadata 冒充样本 ID。"""
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    descriptor = f"{name}|{cpu_tensor.dtype}|{tuple(cpu_tensor.shape)}|".encode("utf-8")
    hasher.update(len(descriptor).to_bytes(8, "little"))
    hasher.update(descriptor)
    # 先按原始字节查看，因此也支持 numpy 本身不能直接表示的 bfloat16。
    raw = cpu_tensor.view(torch.uint8).numpy().tobytes()
    hasher.update(len(raw).to_bytes(8, "little"))
    hasher.update(raw)


def evaluate_ce(
    encoder: CLIPEncoder,
    classification_head: ClassificationHead,
    dataloader: Iterable,
    *,
    max_batches: Optional[int] = None,
    return_per_sample: bool = False,
    expected_input_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """计算普通、无 class weight/label smoothing 的多分类平均 CE。

    输入：冻结且 eval 的 encoder/head，以及图像 [B,C,H,W]、标签 [B]。
    支持 dict Batch，或 WILDS 的 (images, labels, metadata) 三元组。
    标签必须是 int64 且在 [0,num_classes) 内，不把 -100 当作有效样本。
    本接口用于当前 iWildCam 类别空间，不自动做额外的类别投影。

    输出：mean_ce、loss_sum、num_samples、num_batches、input_hash；另有
    per_sample_loss 和 labels，return_per_sample=False 时为 None，否则为
    评估顺序对应的 Python 列表。列表位置不是 WILDS image_id。

    每次都对实际图像及标签计算 SHA256，覆盖顺序、数值、dtype、shape 和
    Batch 边界。传入 Baseline 的 expected_input_hash 时，不一致就报错。
    因此 shuffle、随机增强或样本变化不会被悄悄当成 PC 消融效果。
    哈希增加 CPU 复制/读取成本，但不缓存整份图像；不会保存全部 logits。
    max_batches 只是函数参数，不是现有训练 CLI 参数。
    """
    if type(encoder) is not CLIPEncoder:
        raise TypeError("encoder 必须是 checkpoint.py 加载的普通 CLIPEncoder。")
    if type(classification_head) is not ClassificationHead:
        raise TypeError("请传入独立的 ClassificationHead，不能重复套用完整分类器。")
    device = _frozen_device(encoder, "encoder")
    if _frozen_device(classification_head, "classification_head") != device:
        raise ValueError("encoder 和 classification_head 必须位于同一设备。")
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_batches 必须是正整数或 None。")
    if expected_input_hash is not None and (
        not isinstance(expected_input_hash, str) or not expected_input_hash
    ):
        raise TypeError("expected_input_hash 必须是非空 SHA256 字符串或 None。")

    from src.datasets.common import maybe_dictionarize

    hasher = hashlib.sha256()
    loss_sum = 0.0
    num_samples = 0
    num_batches = 0
    per_sample_loss = [] if return_per_sample else None
    labels = [] if return_per_sample else None
    batches = dataloader if max_batches is None else islice(dataloader, max_batches)

    # inference_mode 不关闭前向 Hook，合法的逐 PC 消融 Hook 仍然会运行。
    with torch.inference_mode():
        for batch in batches:
            data = maybe_dictionarize(batch)
            images, targets = data["images"], data["labels"]
            if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
                raise ValueError("images 必须是非空 [B,C,H,W] Tensor。")
            if not images.is_floating_point() or not torch.isfinite(images).all():
                raise ValueError("images 必须是有限值的浮点 Tensor。")
            if not isinstance(targets, torch.Tensor) or targets.dtype != torch.int64:
                raise TypeError("labels 必须是 int64 Tensor，不能直接传 one-hot 或浮点标签。")
            if targets.ndim != 1 or targets.shape[0] != images.shape[0]:
                raise ValueError("labels 必须为 [B]，且与图像一一对应。")

            _hash_tensor(hasher, "images", images)
            _hash_tensor(hasher, "labels", targets)
            images = images.to(device=device)  # 保留原图像 dtype。
            targets = targets.to(device=device)
            logits = get_logits(images, encoder, classification_head)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise ValueError("分类 logits 必须是 [B,num_classes] Tensor。")
            if logits.shape[0] != targets.shape[0] or logits.shape[1] < 1:
                raise ValueError("logits 的样本数或类别数不正确。")
            if not logits.is_floating_point() or not torch.isfinite(logits).all():
                raise ValueError("logits 必须是有限值的浮点 Tensor。")
            if (targets < 0).any() or (targets >= logits.shape[1]).any():
                raise ValueError("标签超出 logits 的类别索引范围。")

            # 半精度 logits 先转 float32 计算 CE；float64 保留。
            logits = logits.to(dtype=torch.float64 if logits.dtype == torch.float64 else torch.float32)
            losses = F.cross_entropy(logits, targets, reduction="none")
            if not torch.isfinite(losses).all():
                raise ValueError("逐样本 CE 出现 NaN 或 Inf。")
            loss_sum += losses.double().sum().item()
            num_samples += targets.numel()
            num_batches += 1
            if return_per_sample:
                per_sample_loss.extend(losses.detach().double().cpu().tolist())
                labels.extend(targets.detach().cpu().tolist())

    if num_samples == 0:
        raise ValueError("评估没有读到样本，无法计算平均 CE。")
    input_hash = hasher.hexdigest()
    if expected_input_hash is not None and input_hash != expected_input_hash:
        raise ValueError("当前图像/标签/顺序/Batch 边界与 Baseline 不一致，拒绝比较 ΔCE。")

    return {
        "mean_ce": loss_sum / num_samples,
        "loss_sum": loss_sum,
        "num_samples": num_samples,
        "num_batches": num_batches,
        "input_hash": input_hash,
        "per_sample_loss": per_sample_loss,
        "labels": labels,
    }
