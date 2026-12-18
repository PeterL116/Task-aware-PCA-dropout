"""在冻结 checkpoint 上，分别拟合 Attention 和 MLP 的 CLS 特征 PCA。

使用顺序：checkpoint.py 加载冻结模型 -> 本文件采集特征 -> 分别拟合 PCA。
分类头用于后续计算 CE，不是 PCA 的输入，本文件不建立分类头。
import 本文件不会加载 checkpoint、访问数据集或启动 PCA；实际调用留在 Host C。
"""

from itertools import islice
from typing import Any, Dict, Iterable, Optional

import torch

from src.models.modeling import CLIPEncoder
from src.models.utils import PCA_svd


def collect_features(
    encoder: CLIPEncoder,
    dataloader: Iterable,
    layer_index: int = 8,
    max_batches: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """一次遍历，分别收集指定 Block 的 Attention/MLP 输出的 CLS 特征。

    输入：
        encoder: load_frozen_checkpoint 返回的冻结模型，必须保持 eval。
        dataloader: 产出 images/labels 字典或 WILDS 的 (images, labels, metadata)。
            图像为 [B,3,H,W]。调用者负责选择拟合 split、固定样本及使用
            encoder.val_preprocess；本函数不会自行选择数据或设置随机种子。
        layer_index: 从 0 开始，8 对应人类编号第 9 层。
        max_batches: 可选的函数级小规模检查上限，不是现有训练 CLI 参数。

    输出：
        {"attention": [N,D_attn], "mlp": [N,D_mlp]}，均为独立的 CPU Tensor。
        float16/bfloat16 转成 float32；float64 保留。N 是实际处理的图像数。
        当前 ViT-B/16 的预期 D 为 768；这里读实际输出，不把 768 写死。

    Hook 只观察输出并返回 None，不替换输出；它在 eval/inference_mode 下
    仍会执行。MLP 指整个 block.mlp 的输出，不是内部扩展层的隐藏激活。
    """
    if type(encoder) is not CLIPEncoder:
        raise TypeError("请传入 checkpoint.py 加载的普通 CLIPEncoder。")
    if any(module.training for module in encoder.modules()):
        raise ValueError("收集特征前，encoder 及其子模块必须全部处于 eval 模式。")
    parameters = list(encoder.parameters())
    if not parameters or any(parameter.requires_grad for parameter in parameters):
        raise ValueError("encoder 必须具有参数，且所有参数都已冻结。")
    device = parameters[0].device
    if any(parameter.device != device for parameter in parameters):
        raise ValueError("当前特征采集要求 encoder 的参数位于同一设备。")
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_batches 必须是正整数或 None。")

    visual = getattr(encoder.model, "visual", None)
    transformer = getattr(visual, "transformer", None)
    blocks = getattr(transformer, "resblocks", None)
    if blocks is None:
        raise ValueError("encoder 没有可定位的 visual.transformer.resblocks。")
    if type(layer_index) is not int or not 0 <= layer_index < len(blocks):
        raise ValueError("layer_index 必须是有效的、从 0 开始的 Transformer Block 索引。")
    block = blocks[layer_index]
    modules = {"attention": block.attn, "mlp": block.mlp}
    batch_first = getattr(block.attn, "batch_first", None)
    if not isinstance(batch_first, bool):
        raise ValueError("无法确认 Attention 的 batch_first，不能猜测 token Tensor 的轴。")

    # 避免已有消融/训练 Hook 污染 Bank；只检查，不删除别人注册的 Hook。
    for name, module in encoder.named_modules():
        if module._forward_hooks or module._forward_pre_hooks:
            raise ValueError(f"模块 {name or '<encoder>'} 已有前向 Hook，请先确认其用途。")

    from src.datasets.common import maybe_dictionarize

    banks = {name: [] for name in modules}
    expected_batch_size = 0

    def make_hook(module_name):
        def capture_cls(module, inputs, output):
            # MultiheadAttention 通常返回 (activation, weights)，MLP 返回 Tensor。
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
                raise ValueError(f"{module_name} 输出必须包含三维 token Tensor。")
            batch_axis, token_axis = (0, 1) if batch_first else (1, 0)
            if tensor.shape[batch_axis] != expected_batch_size or tensor.shape[token_axis] < 1:
                raise ValueError(f"{module_name} 输出 shape 与当前图像 Batch 不对应。")
            cls = tensor[:, 0, :] if batch_first else tensor[0, :, :]
            dtype = torch.float64 if cls.dtype == torch.float64 else torch.float32
            banks[module_name].append(cls.detach().to(device="cpu", dtype=dtype, copy=True))
            # 返回 None 表示保留原输出；与训练 dropout_hook 返回替换输出不同。
            return None

        return capture_cls

    handles = []
    sample_count = 0
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        batches = dataloader if max_batches is None else islice(dataloader, max_batches)
        with torch.inference_mode():
            for batch in batches:
                images = maybe_dictionarize(batch)["images"]
                if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
                    raise ValueError("DataLoader 的 images 必须是非空 [B,C,H,W] Tensor。")
                expected_batch_size = images.shape[0]
                before = {name: len(bank) for name, bank in banks.items()}
                encoder(images.to(device=device))  # 只需图像前向，不需要分类头或标签。
                for name, bank in banks.items():
                    if len(bank) != before[name] + 1:
                        raise RuntimeError(f"{name} Hook 在一次图像前向中未恰好触发一次。")
                sample_count += expected_batch_size
    finally:
        # 正常结束和异常退出都只移除本函数自己的 Hook。
        for handle in handles:
            handle.remove()

    if sample_count == 0:
        raise ValueError("DataLoader 没有提供任何图像，无法拟合 PCA。")
    features = {name: torch.cat(bank, dim=0) for name, bank in banks.items()}
    if any(matrix.shape[0] != sample_count for matrix in features.values()):
        raise RuntimeError("Feature Bank 行数与实际图像数不一致。")
    return features


def fit_pca(features: torch.Tensor, R: int = 384) -> Dict[str, Any]:
    """对一个模块的 [N,D] 特征矩阵拟合一次中心化 PCA。

    保留原有 individual_ratio/cumulative_ratio 命名，二者都是长度 D 的
    Python float 列表，与现有 PCA_svd 的 info 一致。分母是完整经济型 SVD
    返回的全部奇异值平方和，不是仅对前 R 项求和，也不对前 R 项重新归一化。

    额外返回 mean[D]、basis[D,R]，均为 CPU Tensor，供逐 PC 消融使用。
    basis[:,j] 对应 individual_ratio[j]。只分析前 R 项时读取 ratio[:R]；
    cumulative_ratio[R-1] 是保留前 R 项的累计比例，不是第 R 项独立比例。
    N<D 时列表尾部可能是补零；那里不代表额外计算出了可用的 PCA 方向。

    要求 N>=2，且 R<=min(N-1,D)，避免样本不足却宣称获得 384 个主成分。
    这个条件只是中心化秩的上界，不保证实际数值秩达到 R；退化或近似重复
    的主成分方向可能不唯一，不能据此把 selected_R 当成数值秩。
    """
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise TypeError("PCA 输入必须是二维 [N,D] 特征 Tensor，不是模型或分类头。")
    N, D = features.shape
    if N < 2 or D < 1:
        raise ValueError("中心化 PCA 至少需要两个样本和一个特征维度。")
    if not features.is_floating_point():
        raise TypeError("特征必须是浮点 Tensor。")
    if type(R) is not int or not 1 <= R <= min(N - 1, D):
        raise ValueError(
            f"当前 [N,D]=[{N},{D}] 要求 1<=R<=min(N-1,D)={min(N-1,D)}；"
            "请增加拟合样本或在小规模检查时显式减小 R。"
        )

    # Bank 位于 CPU；若调用者另传 GPU Tensor，也明确转到 CPU 进行这次 PCA。
    # 均值与原 PCA_svd 使用相同精度；没有按通道标准化，也没有 whitening。
    dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    X = features.detach().to(device="cpu", dtype=dtype)
    with torch.no_grad():
        if not torch.isfinite(X).all():
            raise ValueError("PCA 特征包含 NaN 或 Inf。")
        mean = X.mean(dim=0)
        reduced, W, info = PCA_svd(X, R, center=True, return_info=True)
        # 原函数为零方差返回全零比例；本研究无法据此定义解释率，应明确报错。
        if info["zero_total_variance"]:
            raise ValueError("特征总方差为零，无法定义 PCA 方差解释比例。")
        individual_ratio = info["explained_variance_ratio"]
        cumulative_ratio = info["cumulative_explained_variance"]
        # reduced 为 [N,R] 拟合样本系数，后续分析只需固定均值和基底，不长期保存它。
        del reduced

    return {
        "mean": mean,
        "basis": W.contiguous(),
        "individual_ratio": individual_ratio,
        "cumulative_ratio": cumulative_ratio,
        "N": N,
        "D": D,
        "requested_R": R,
        "selected_R": W.shape[1],
        "info": info,  # 包括 q384 和 min_R_999；不包含原始 singular_values。
    }


def collect_and_fit_pca(
    encoder: CLIPEncoder,
    dataloader: Iterable,
    layer_index: int = 8,
    R: int = 384,
    max_batches: Optional[int] = None,
    checkpoint_id: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """便捷入口：采集一次，分别返回 results['attention'] 和 results['mlp']。

    checkpoint_id 由调用者提供，可使用 checkpoint 路径或 SHA256；本函数
    不猜测 checkpoint 来源。拟合 split/样本清单应由调用入口另行记录。
    本函数仅返回内存中的结果，不写文件、不覆盖训练模块的 pca_info。

    Host C 的调用形式（模型和 fit_loader 由调用者提前准备）：
        results = collect_and_fit_pca(encoder, fit_loader, layer_index=8, R=384)
        attention_ratio = results['attention']['individual_ratio']
        attention_cumulative = results['attention']['cumulative_ratio']
        mlp_basis = results['mlp']['basis']

    未来消融单个 PC 时应仅移除该方向，保留其余子空间：
        h_new = h - ((h - mean) @ basis[:, j:j+1]) @ basis[:, j:j+1].T
    此处只记录公式，不实现消融；不能直接用截断重建替代未消融输出。
    """
    banks = collect_features(encoder, dataloader, layer_index, max_batches)
    results = {}
    for name in ("attention", "mlp"):
        # 两个 Bank 分别拟合，不能合并成 [N,2D] 或共用一份 384 维基底。
        result = fit_pca(banks.pop(name), R)
        result["module_name"] = name
        result["module_path"] = (
            f"model.visual.transformer.resblocks.{layer_index}."
            + ("attn" if name == "attention" else "mlp")
        )
        result["layer_index"] = layer_index
        result["feature_source"] = "cls_module_output"
        result["checkpoint_id"] = checkpoint_id
        identity = getattr(encoder, "_analysis_checkpoint_identity", {})
        result["checkpoint_sha256"] = identity.get("sha256")
        # 仅用于同一进程中的对象身份核对；此 ID 不能用于跨进程恢复。
        result["encoder_object_id"] = id(encoder)
        results[name] = result
    return results
