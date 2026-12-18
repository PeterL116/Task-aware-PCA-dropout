"""Host C 上的一次真实 Batch 结构验收；不拟合 PCA、不消融、不训练。

模型、固定分类头和确定性 DataLoader 由 experiment.py 准备。本模块只执行
一次图像前向，观察两个目标模块，再用同一个图像特征计算分类 logits/CE。
标签范围和类别数量检查不能独立证明类别名称的语义映射正确；报告会保留
数据准备阶段提供的 class_mapping_status，且不会把它改写成已验证。
"""

import hashlib
import json
from typing import Any, Dict, Iterable

import torch
from torch.nn import functional as F

from src.analysis.loss_evaluation import _frozen_device, _hash_tensor
from src.models.modeling import CLIPEncoder, ClassificationHead


def _describe_output(value: Any) -> Dict[str, Any]:
    """只记录结构，不把图像、特征数值或注意力权重写进报告。"""
    if isinstance(value, torch.Tensor):
        return {
            "type": "Tensor", "shape": list(value.shape),
            "dtype": str(value.dtype), "device": str(value.device),
        }
    if isinstance(value, tuple):
        return {"type": "tuple", "elements": [_describe_output(item) for item in value]}
    return {"type": type(value).__name__}


def run_smoke(
    encoder: CLIPEncoder,
    head: ClassificationHead,
    dataloader: Iterable,
    *,
    layer_index: int = 8,
    expected_num_classes: int,
    class_mapping_status: Any,
    expected_width: int = 768,
) -> Dict[str, Any]:
    """检验一个真实评估 Batch 的模块、CLS、类别轴和 CE 数据契约。

    返回 JSON 可序列化诊断，不创建文件。观察 Hook 返回 None，绝不替换
    输出；正常或异常退出都清除自己的 Hook。只读取 DataLoader 第一个
    Batch，Attention/MLP 必须各触发一次，且 CLS 为 [B,expected_width]。
    这里不证明逐 PC 消融的数值效果，也不把单 Batch 结果当作正式实验。
    """
    if type(encoder) is not CLIPEncoder or type(head) is not ClassificationHead:
        raise TypeError("请传入加载后冻结的 CLIPEncoder 和同一固定 ClassificationHead。")
    if type(expected_num_classes) is not int or expected_num_classes < 2:
        raise ValueError("expected_num_classes 必须是大于一的整数。")
    if type(expected_width) is not int or expected_width < 1:
        raise ValueError("expected_width 必须是正整数。")
    if class_mapping_status is None or class_mapping_status == "":
        raise ValueError("必须明确提供 class_mapping_status，未知时应记录 NOT VERIFIED。")
    # 不擅自解释外部声明，也不允许不可序列化对象或 NaN 进入最终报告。
    json.dumps(class_mapping_status, ensure_ascii=False, allow_nan=False)
    device = _frozen_device(encoder, "encoder")
    if _frozen_device(head, "head") != device:
        raise ValueError("encoder 和 head 必须位于同一设备。")
    if head.out_features != expected_num_classes or head.weight.shape[0] != expected_num_classes:
        raise ValueError("分类头输出数量与数据集类别数量不一致。")

    visual = getattr(encoder.model, "visual", None)
    transformer = getattr(visual, "transformer", None)
    blocks = getattr(transformer, "resblocks", None)
    if blocks is None or type(layer_index) is not int or not 0 <= layer_index < len(blocks):
        raise ValueError("无法定位指定的、从 0 开始的 Visual Transformer Block。")
    block = blocks[layer_index]
    attention, mlp = getattr(block, "attn", None), getattr(block, "mlp", None)
    if not isinstance(attention, torch.nn.Module) or not isinstance(mlp, torch.nn.Module):
        raise ValueError("目标 Block 没有可注册 Hook 的 attn/mlp 模块。")
    if attention is mlp:
        raise ValueError("Attention 和 MLP 不能指向同一个模块对象。")
    batch_first = getattr(attention, "batch_first", None)
    if not isinstance(batch_first, bool):
        raise ValueError("Attention.batch_first 不是明确布尔值，拒绝猜测 token Tensor 轴。")
    for label, model in (("encoder", encoder), ("head", head)):
        for name, module in model.named_modules():
            if module._forward_hooks or module._forward_pre_hooks:
                raise ValueError(f"{label}.{name or '<root>'} 已有前向 Hook，拒绝污染验收。")

    from src.datasets.common import maybe_dictionarize

    try:
        batch = next(iter(dataloader))
    except StopIteration as error:
        raise ValueError("评估 DataLoader 为空。") from error
    data = maybe_dictionarize(batch)
    images, labels = data["images"], data["labels"]
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
        raise ValueError("images 必须是非空 [B,C,H,W] Tensor。")
    if not images.is_floating_point() or not torch.isfinite(images).all():
        raise ValueError("images 必须是有限值的浮点 Tensor。")
    if not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64:
        raise TypeError("labels 必须为 int64 Tensor。")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels 必须为与图像逐项对应的 [B]。")
    if (labels < 0).any() or (labels >= expected_num_classes).any():
        raise ValueError("真实 Batch 标签超出分类头类别轴。")
    hasher = hashlib.sha256()
    _hash_tensor(hasher, "images", images)
    _hash_tensor(hasher, "labels", labels)

    observations: Dict[str, Dict[str, Any]] = {}
    counts = {"attention": 0, "mlp": 0}
    modules = {"attention": attention, "mlp": mlp}
    named_modules = dict(encoder.named_modules())
    batch_size = images.shape[0]
    batch_axis, token_axis = (0, 1) if batch_first else (1, 0)

    def make_observer(module_name):
        def observe(module, inputs, output):
            counts[module_name] += 1
            tensor = output[0] if isinstance(output, tuple) and output else output
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or not tensor.is_floating_point():
                raise ValueError(f"{module_name} 输出必须包含三维浮点 token Tensor。")
            if tensor.shape[batch_axis] != batch_size or tensor.shape[token_axis] < 1:
                raise ValueError(f"{module_name} 的 Batch/Token 轴与实际图像 Batch 不一致。")
            cls = tensor[:, 0, :] if batch_first else tensor[0, :, :]
            if tuple(cls.shape) != (batch_size, expected_width):
                raise ValueError(f"{module_name} CLS 为 {tuple(cls.shape)}，预期 {(batch_size, expected_width)}。")
            if tensor.device != device or not torch.isfinite(tensor).all():
                raise ValueError(f"{module_name} 输出设备不一致，或存在 NaN/Inf。")
            observations[module_name] = {
                "module_path": (
                    f"model.visual.transformer.resblocks.{layer_index}."
                    + ("attn" if module_name == "attention" else "mlp")
                ),
                "module_class": f"{type(module).__module__}.{type(module).__name__}",
                "output": _describe_output(output), "activation": _describe_output(tensor),
                "cls": _describe_output(cls), "batch_first": batch_first,
                "batch_axis": batch_axis, "token_axis": token_axis,
                "hook_kind": "forward_observer", "replaces_output": False,
            }
            return None
        return observe

    handles = []
    try:
        for name, module in modules.items():
            path = f"model.visual.transformer.resblocks.{layer_index}." + ("attn" if name == "attention" else "mlp")
            if named_modules.get(path) is not module:
                raise ValueError(f"实际 named_modules 路径不对应目标模块：{path}")
            handles.append(module.register_forward_hook(make_observer(name)))
        with torch.inference_mode():
            encoded = encoder(images.to(device=device))
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 2:
                raise ValueError("encoder 图像输出必须是 [B,head_input_dim] Tensor。")
            if tuple(encoded.shape) != (batch_size, head.in_features):
                raise ValueError("encoder 输出样本数或特征维度与固定分类头不匹配。")
            if not encoded.is_floating_point() or not torch.isfinite(encoded).all():
                raise ValueError("encoder 输出必须为有限浮点值。")
            logits = head(encoded)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (batch_size, expected_num_classes):
                raise ValueError("logits 必须为 [B,expected_num_classes] Tensor。")
            if not logits.is_floating_point() or not torch.isfinite(logits).all():
                raise ValueError("logits 必须为有限浮点值。")
            loss_logits = logits.to(dtype=torch.float64 if logits.dtype == torch.float64 else torch.float32)
            loss_sum = F.cross_entropy(loss_logits, labels.to(device=device), reduction="none").double().sum()
            if not torch.isfinite(loss_sum):
                raise ValueError("单 Batch CE 不是有限值。")
            if counts != {"attention": 1, "mlp": 1}:
                raise RuntimeError(f"一次图像前向应各触发一次观察 Hook，实际为 {counts}。")
    finally:
        for handle in handles:
            handle.remove()
    # 上面已拒绝所有旧 Hook，所以任何剩余 Hook 都意味着清理不完整。
    remaining = [name for name, module in encoder.named_modules() if module._forward_hooks or module._forward_pre_hooks]
    if remaining:
        raise RuntimeError("观察 Hook 清理不完整：" + ", ".join(remaining))
    for name in observations:
        observations[name]["hook_triggers"] = counts[name]

    return {
        "status": "single_batch_structure_and_ce_passed", "mode": "smoke",
        "layer_index": layer_index, "human_layer": layer_index + 1,
        "num_batches": 1, "num_samples": batch_size,
        "images": _describe_output(images), "labels": _describe_output(labels),
        "input_hash": hasher.hexdigest(), "modules": observations,
        "encoder_output": _describe_output(encoded), "logits": _describe_output(logits),
        "head_input_features": head.in_features, "head_output_classes": head.out_features,
        "expected_num_classes": expected_num_classes,
        "batch_label_min": int(labels.min().item()), "batch_label_max": int(labels.max().item()),
        "label_range_and_class_count_status": "PASS",
        "class_mapping_status": class_mapping_status,
        "semantic_mapping_independently_checked_by_smoke": False,
        "loss_sum": loss_sum.item(), "mean_ce": loss_sum.item() / batch_size,
        "observer_hooks_removed": True, "pca_fitted": False,
        "ablation_hook_numerically_tested": False, "optimizer_updates": 0,
    }
