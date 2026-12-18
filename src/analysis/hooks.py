"""临时移除一个 PCA 主成分；只改变前向激活，不改变模型参数。

每个 PC 使用独立的 with SingleComponentAblation(...) 上下文。
退出上下文（包括异常退出）后移除自己的 Hook，下一次从正常模型重新前向。
本文件不会自动加载模型或执行消融；实际运行应在 Host C。
"""

from typing import Any, Dict

import torch

from src.models.modeling import CLIPEncoder


class SingleComponentAblation:
    """在指定模块输出中，将一个中心化 PCA 系数置零。

    encoder: checkpoint.py 加载并冻结的普通 CLIPEncoder。
    pca_result: pca.collect_and_fit_pca 返回的一模块结果，至少含
        mean[D]、basis[D,R]、module_name、layer_index。
    component_index: 从 0 开始；0 对应图表上通常标为 PC1 的方向。
    token_scope: 必须显式选择 'cls' 或 'all_tokens'，由研究者决定。

    对原始激活 h，仅计算 h' = h - ((h-mean) @ v_j) * v_j。
    其余 PCA 方向和前 R 维以外的残差全部保留；不进行截断重建。
    application_count 记录 Hook 应用次数，applied_sample_count 记录图像数。
    这些计数表明已执行投影消融，不保证被移除系数非零或 CE 必然变化。
    """

    def __init__(
        self,
        encoder: CLIPEncoder,
        pca_result: Dict[str, Any],
        component_index: int,
        *,
        token_scope: str,
    ):
        if type(encoder) is not CLIPEncoder:
            raise TypeError("消融仅支持普通 CE CLIPEncoder，不支持会改写参数的模型子类。")
        if token_scope not in ("cls", "all_tokens"):
            raise ValueError("token_scope 必须显式选择 'cls' 或 'all_tokens'。")
        if not isinstance(pca_result, dict):
            raise TypeError("pca_result 必须是一个模块的 PCA 结果字典。")
        module_name = pca_result.get("module_name")
        if module_name not in ("attention", "mlp"):
            raise ValueError("module_name 必须是 'attention' 或 'mlp'。")
        layer_index = pca_result.get("layer_index")
        visual = getattr(encoder.model, "visual", None)
        transformer = getattr(visual, "transformer", None)
        blocks = getattr(transformer, "resblocks", None)
        if blocks is None or type(layer_index) is not int or not 0 <= layer_index < len(blocks):
            raise ValueError("PCA 结果的 layer_index 无法对应实际 Visual Transformer Block。")
        block = blocks[layer_index]
        batch_first = getattr(block.attn, "batch_first", None)
        if not isinstance(batch_first, bool):
            raise ValueError("无法确认 token Tensor 的 batch_first，拒绝猜测维度。")
        module_path = (
            f"model.visual.transformer.resblocks.{layer_index}."
            + ("attn" if module_name == "attention" else "mlp")
        )
        if pca_result.get("module_path", module_path) != module_path:
            raise ValueError("PCA 的 module_path 与 module_name/layer_index 不一致。")
        if pca_result.get("feature_source", "cls_module_output") != "cls_module_output":
            raise ValueError("本接口只接收以模块 CLS 输出拟合的 PCA。")

        mean, basis = pca_result.get("mean"), pca_result.get("basis")
        if not isinstance(mean, torch.Tensor) or mean.ndim != 1:
            raise ValueError("PCA mean 必须是 [D] Tensor。")
        if not isinstance(basis, torch.Tensor) or basis.ndim != 2 or basis.shape[0] != mean.numel():
            raise ValueError("PCA basis 必须是与 mean 对应的 [D,R] Tensor。")
        if not mean.is_floating_point() or not basis.is_floating_point():
            raise TypeError("PCA mean/basis 必须是浮点 Tensor。")
        if type(component_index) is not int or not 0 <= component_index < basis.shape[1]:
            raise ValueError("component_index 超出已保留 PCA 方向的范围。")
        # 克隆而非持有可变视图；不会原地修改调用者保存的 PCA 结果。
        dtype = torch.float64 if basis.dtype == torch.float64 else torch.float32
        self.mean = mean.detach().to(device="cpu", dtype=dtype, copy=True)
        self.direction = basis[:, component_index].detach().to(device="cpu", dtype=dtype, copy=True)
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.direction).all():
            raise ValueError("PCA 均值或选定方向包含 NaN/Inf。")
        norm = torch.linalg.vector_norm(self.direction).item()
        if abs(norm - 1.0) > 1e-4:
            raise ValueError("选定 PCA 方向必须为单位向量；请检查基底来源。")

        self.encoder = encoder
        self.module = block.attn if module_name == "attention" else block.mlp
        self.module_name = module_name
        self.component_index = component_index
        self.token_scope = token_scope
        self.batch_first = batch_first
        self.application_count = 0
        self.applied_sample_count = 0
        self._handle = None

    def __enter__(self):
        if self._handle is not None:
            raise RuntimeError("同一个消融上下文不能重复嵌套进入。")
        if any(module.training for module in self.encoder.modules()):
            raise ValueError("消融前 encoder 及全部子模块必须处于 eval。")
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise ValueError("消融前必须冻结所有 encoder 参数。")
        # 完整对象可能带旧 Hook；只检查注册表，绝不清除他人的句柄。
        for name, module in self.encoder.named_modules():
            if module._forward_hooks or module._forward_pre_hooks:
                raise ValueError(f"模块 {name or '<encoder>'} 已有前向 Hook，请先核实。")
        self.application_count = 0
        self.applied_sample_count = 0
        self._handle = self.module.register_forward_hook(self._replace_output)
        return self

    def _replace_output(self, module, inputs, output):
        if module.training:
            raise RuntimeError("消融期间模块被切换为 train，已停止。")
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or not tensor.is_floating_point():
            raise ValueError("目标输出必须包含三维浮点 token Tensor。")
        batch_axis, token_axis = (0, 1) if self.batch_first else (1, 0)
        if tensor.shape[batch_axis] < 1 or tensor.shape[token_axis] < 1:
            raise ValueError("目标输出的 Batch 或 Token 轴为空。")
        if tensor.shape[-1] != self.mean.numel():
            raise ValueError("目标激活通道数与 PCA 基底维度不一致。")
        # 半精度激活用 float32 完成投影，之后恢复原 dtype/device/shape。
        dtype = torch.float64 if tensor.dtype == torch.float64 else torch.float32
        mean = self.mean.to(device=tensor.device, dtype=dtype)
        direction = self.direction.to(device=tensor.device, dtype=dtype)
        selected = (
            tensor if self.token_scope == "all_tokens"
            else (tensor[:, 0:1, :] if self.batch_first else tensor[0:1, :, :])
        )
        values = selected.to(dtype=dtype)
        coefficient = (values - mean) @ direction
        modified = (values - coefficient.unsqueeze(-1) * direction).to(dtype=tensor.dtype)
        if not torch.isfinite(modified).all():
            raise ValueError("消融结果包含 NaN/Inf。")
        if self.token_scope == "all_tokens":
            replacement = modified
        else:
            # cat 创建新 Tensor，patch tokens 直接保留原数值；不原地改原输出。
            remaining = tensor[:, 1:, :] if self.batch_first else tensor[1:, :, :]
            replacement = torch.cat((modified, remaining), dim=token_axis)
        self.application_count += 1
        self.applied_sample_count += tensor.shape[batch_axis]
        # Attention 保留 weights 等其余 tuple 成员；MLP 直接返回 Tensor。
        return (replacement,) + output[1:] if isinstance(output, tuple) else replacement

    def __exit__(self, exc_type, exc_value, traceback):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False  # 不吞掉模型前向或损失评估抛出的异常。
