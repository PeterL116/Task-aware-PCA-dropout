"""为逐主成分消融准备固定的模型和分类头。

本文件只定义函数；import 或直接运行本文件都不会自动加载模型。
实际调用应放在 Host C：模型只加载一次，分类头只建立一次，随后重复使用。
这里不加载 optimizer、不更新权重、不拟合 PCA，也不保存 checkpoint。
"""

from argparse import Namespace
from copy import copy
import hashlib
from pathlib import Path
from typing import Union

import torch

from src.models.modeling import CLIPEncoder, ClassificationHead
from src.models.zeroshot import get_zeroshot_classifier

def sha256_file(path: Union[str, Path]) -> str:
    """流式读取实际文件；不将手写 checkpoint_id 当作文件身份。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> CLIPEncoder:
    """加载本仓库 CE 训练保存的 encoder，并返回冻结后的同一个对象。

    参数：
        checkpoint_path: checkpoint_*.pt 的路径，不是 optim_*.pt。
        device: 明确指定 "cpu"、"cuda" 或 "cuda:0"，不自动选择设备。

    返回：
        CLIPEncoder，已移动到目标设备、切换到 eval、关闭参数梯度。
        保留原来的数值精度及 val_preprocess，供后续数据模块使用。

    注意：
        CLIPEncoder.save 使用 pickle 保存完整对象，因此必须传入可信文件。
        这里复用配套的 CLIPEncoder.load，而不是 torch.load/load_state_dict。
        不先调用 CLIPEncoder(args)，避免重新构建或下载预训练模型。
    """
    # 1. 路径只用于读取；目录、不存在的文件和空文件都应立即报错。
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint 文件：{path}")
    if path.stat().st_size == 0:
        raise ValueError(f"checkpoint 文件为空：{path}")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 Python 环境无法使用 CUDA。")

    # 2. load 内部是 pickle.load，返回保存时的完整 encoder 对象。
    before_hash = sha256_file(path)
    encoder = CLIPEncoder.load(str(path))
    if sha256_file(path) != before_hash:
        raise RuntimeError("checkpoint 在加载期间发生变化，拒绝关联错误的文件身份。")
    # 当前模块只支持普通 CE encoder。MaskedCLIPEncoder 虽是其子类，
    # 但 forward 会直接改参数；仅设置 eval 和 requires_grad=False 不够。
    if type(encoder) is not CLIPEncoder:
        raise TypeError(
            "需要 CE 训练保存的 CLIPEncoder 完整对象，"
            f"实际得到 {type(encoder).__name__}；请检查 checkpoint 来源和格式。"
        )

    # 3. 完整对象可能连同旧 Hook 一起被保存。只读取注册表，不自动删除。
    # PyTorch 没有公开的 Hook 列举接口，因此这里只读检查内部注册表。
    hooked_modules = []
    for name, module in encoder.named_modules():
        if module._forward_hooks or module._forward_pre_hooks:
            hooked_modules.append(name or "<encoder>")
    if hooked_modules:
        raise ValueError(
            "checkpoint 中已有前向 Hook，请先确认它们的用途，避免重复消融："
            + ", ".join(hooked_modules)
        )

    # 4. 三个操作各有职责：迁移设备、设置评估模式、冻结参数。
    encoder.to(target_device)
    encoder.eval()
    encoder.requires_grad_(False)
    for parameter in encoder.parameters():
        parameter.grad = None  # 清掉可能残留的梯度，不改变参数数值。

    # 普通分析属性，不是 parameter/buffer；不回写原 checkpoint。
    # SHA 证明文件身份，不能独立证明其训练时未使用 PCA Dropout。
    encoder._analysis_checkpoint_identity = {
        "path": str(path), "sha256": before_hash, "size_bytes": path.stat().st_size,
        "training_history_verified": False,
    }

    # eval 不等于关闭自动求导。后续执行前向时仍使用 with torch.inference_mode()。
    return encoder


def build_frozen_classifier(
    args: Namespace,
    encoder: CLIPEncoder,
    *,
    classnames=None,
) -> ClassificationHead:
    """从已冻结 encoder 的文本分支建立一次固定分类头。

    args 至少需要 template、train_dataset、data_location、batch_size。
    本次 iWildCam 分析通过现有 get_zeroshot_classifier 读取类别及模板，
    对每个类别的模板文本编码并平均，不使用训练阶段的随机 Prompt 抽样。
    因为该函数会读取数据集元数据和执行文本前向，所以要在 Host C 调用。

    返回的分类头已冻结；Baseline 和所有 PC 消融必须共用这个对象。
    若参数/设备不匹配，应在调用本函数之前重新准备好 encoder。
    """
    if type(encoder) is not CLIPEncoder:
        raise TypeError("请传入 load_frozen_checkpoint 返回的 CLIPEncoder。")
    if any(module.training for module in encoder.modules()):
        raise ValueError("encoder 尚未完全切换到 eval 模式。")
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError("encoder 参数尚未冻结。")

    # 从模型读取设备；复制 args，避免改动调用者原来的 args.device。
    parameters = list(encoder.parameters())
    if not parameters:
        raise ValueError("encoder 没有参数，无法确定分类头应使用的设备。")
    target_device = parameters[0].device
    if any(parameter.device != target_device for parameter in parameters):
        raise ValueError("encoder 参数分布在多个设备上；当前分析要求使用单一设备。")
    classifier_args = copy(args)
    classifier_args.device = str(target_device)

    # 显式传入已核对的类别名，避免 get_zeroshot_classifier 再实例化 Dataset。
    # 传入的是 encoder 内部的 CLIP 模型，而不是外层 CLIPEncoder。
    # 现有函数内部使用 no_grad；新建的分类头参数还需要单独冻结。
    classification_head = get_zeroshot_classifier(classifier_args, encoder.model, classnames=classnames)
    classification_head.to(target_device)
    classification_head.eval()
    classification_head.requires_grad_(False)
    for parameter in classification_head.parameters():
        parameter.grad = None

    return classification_head
