"""保留原来的三个绘图入口，只消费已保存的分析结果，不调用模型评估。"""

from pathlib import Path

import numpy as np

from src.analysis.statistics import load_component_losses, load_pca_ratios


def _vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} 必须是非空、有限值的一维数组。")
    return values


def _paired(x, y):
    ratios, losses = _vector(x, "individual_ratio"), _vector(y, "loss")
    if ratios.shape != losses.shape:
        raise ValueError("解释率和损失必须一一对应，不能单独排序其中一个数组。")
    if ((ratios < 0) | (ratios > 1 + 1e-8)).any():
        raise ValueError("individual_ratio 必须为 0–1 比例。")
    return ratios, losses


def _ylabel(y_metric):
    labels = {"delta_ce": r"$\Delta$CE (ablated - baseline)", "ablated_ce": "Mean ablated CE"}
    if y_metric not in labels:
        raise ValueError("y_metric 必须为 'delta_ce' 或 'ablated_ce'。")
    return labels[y_metric]


def _new_figure():
    # 显式使用非交互画布：远程无需显示器；import 本文件也不弹窗或读取 CSV。
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6), tight_layout=True)
    FigureCanvasAgg(figure)
    return figure, figure.subplots()


def _save(figure, output_path):
    destination = Path(output_path).expanduser().resolve()
    if destination.suffix.lower() != ".png":
        raise ValueError("请明确提供 .png 输出路径。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # x 模式不覆盖旧图片；不再反复写入当前目录的同名文件。
    with destination.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=300, bbox_inches="tight")
    return destination


def scatterplot(x, y, *, output_path, y_metric="delta_ce", title=None):
    """保留解释率—损失图思路，使用真正的 scatter，不连接无序散点。

    x/y 必须来自同一模块的同一组 PC。默认画 ΔCE；y_metric='ablated_ce'
    可保留原来平均消融 CE 的画法，但调用者也必须传入对应的 y 数值。
    返回 PNG 的 Path；不自动显示窗口。
    """
    ratios, losses = _paired(x, y)
    label = _ylabel(y_metric)
    figure, axes = _new_figure()
    try:
        axes.scatter(ratios, losses, color="r", alpha=0.5, s=24)
        if y_metric == "delta_ce":
            axes.axhline(0, color="gray", linestyle="--", linewidth=1)
        axes.set_xlabel("Individual explained variance ratio")
        axes.set_ylabel(label)
        axes.set_title(title or "Loss vs individual explained variance")
        axes.grid(alpha=0.25)
        return _save(figure, output_path)
    finally:
        # OO Figure 没有注册到 pyplot 的全局窗口表，清空后即可释放内容。
        figure.clear()


def rank_ce_loss(x, y, *, output_path, component_numbers=None, y_metric="delta_ce", title=None):
    """保留排名图：解释率降序时同步重排 y，保证 PC 与损失配对。

    未传 component_numbers：横轴是输入 PC 集合中的解释率排名 1..n。
    传入真实 1 起始编号：按编号画图，保留小规模实验中 PC 编号的间隔。
    plot_results 使用后一种形式，不把 PC1/PC11 误画成 PC1/PC2。
    """
    ratios, losses = _paired(x, y)
    label = _ylabel(y_metric)
    if component_numbers is None:
        order = np.argsort(-ratios, kind="stable")
        horizontal = np.arange(1, len(ratios) + 1)
        xlabel = "Variance rank among supplied components (1-based)"
    else:
        numbers = _vector(component_numbers, "component_numbers")
        if numbers.shape != ratios.shape or (numbers < 1).any() or (numbers != np.floor(numbers)).any() or len(np.unique(numbers)) != len(numbers):
            raise ValueError("component_numbers 必须为与 x/y 对应的、无重复的正整数编号。")
        order = np.argsort(numbers, kind="stable")
        horizontal = numbers[order]
        xlabel = "Principal component number (1-based)"
    figure, axes = _new_figure()
    try:
        axes.plot(horizontal, losses[order], marker="o", linestyle="-", color="b", alpha=0.6, markersize=3)
        if y_metric == "delta_ce":
            axes.axhline(0, color="gray", linestyle="--", linewidth=1)
        axes.set_xlabel(xlabel)
        axes.set_ylabel(label)
        axes.set_title(title or "Loss vs component number / variance rank")
        axes.grid(alpha=0.25)
        return _save(figure, output_path)
    finally:
        figure.clear()


def cumulative_variance(x, *, output_path, cumulative_ratio=None, title=None):
    """保留 np.cumsum 思路；x 必须从 PC1 开始按原 PCA 顺序连续排列。

    不重新排序、不对前 R 项重新归一化。可传保存的 cumulative_ratio
    交叉核对；横轴是一组 1..D 编号，不是单个标量 len(x)。
    """
    individual_ratio = _vector(x, "individual_ratio")
    if (individual_ratio < 0).any():
        raise ValueError("独立解释率不能为负。")
    expected = np.cumsum(individual_ratio)
    if expected[-1] > 1 + 1e-8:
        raise ValueError("累计解释率超过 1；请检查输入是否混合了两个模块。")
    cumulative = expected if cumulative_ratio is None else _vector(cumulative_ratio, "cumulative_ratio")
    if cumulative.shape != expected.shape or not np.allclose(cumulative, expected, rtol=1e-7, atol=1e-8):
        raise ValueError("保存的累计解释率与独立解释率的累计和不一致。")
    figure, axes = _new_figure()
    try:
        axes.plot(np.arange(1, len(individual_ratio) + 1), cumulative, color="g", alpha=0.8)
        axes.axhline(0.999, color="gray", linestyle="--", linewidth=1, label="0.999")
        axes.set_xlabel("Number of principal components")
        axes.set_ylabel("Cumulative explained variance ratio")
        axes.set_ylim(0, 1.01)
        axes.set_title(title or "Cumulative explained variance")
        axes.grid(alpha=0.25)
        axes.legend()
        return _save(figure, output_path)
    finally:
        figure.clear()


def plot_results(component_csv, ratios_csv, output_dir, *, y_metric="delta_ce"):
    """读取同一实验的两个 CSV，按模块分别保存三类图；返回图片路径字典。

    output_dir 必须是新目录。默认全部完成时生成 Attention/MLP 共六张图。
    本接口不拟合模型或重算 CE/PCA；统计系数也不在这里计算。
    """
    if Path(component_csv).expanduser().resolve().parent != Path(ratios_csv).expanduser().resolve().parent:
        raise ValueError("两个 CSV 必须来自同一个实验目录，不能混用不同 PCA 和损失。")
    _ylabel(y_metric)
    losses = load_component_losses(component_csv)
    ratios = load_pca_ratios(ratios_csv)
    joined = losses.merge(
        ratios, on=["module_name", "layer_index", "component_index", "component_number"],
        suffixes=("", "_pca"), how="left", validate="one_to_one",
    )
    for name in ("individual_ratio", "cumulative_ratio"):
        if not np.allclose(joined[name], joined[name + "_pca"], rtol=1e-7, atol=1e-8):
            raise ValueError("消融记录与 PCA 比例表中的同一 PC 不对应。")
    if not joined["basis_retained"].eq(True).all():
        raise ValueError("消融结果引用了没有保留基向量的 PC。")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, group in losses.groupby("module_name", sort=False):
        layer = int(group["layer_index"].iloc[0]) + 1
        scope = group["token_scope"].iloc[0]
        title = f"{name.capitalize()} | Layer {layer} | {scope}"
        prefix = f"{name}_layer{layer}_{scope}"
        full_ratios = ratios[ratios["module_name"] == name]
        paths[name] = {
            "scatter": str(scatterplot(
                group["individual_ratio"], group[y_metric], y_metric=y_metric,
                output_path=destination / f"{prefix}_{y_metric}_vs_individual_ratio.png", title=title,
            )),
            "component_curve": str(rank_ce_loss(
                group["individual_ratio"], group[y_metric], component_numbers=group["component_number"],
                y_metric=y_metric, output_path=destination / f"{prefix}_{y_metric}_vs_component.png", title=title,
            )),
            "cumulative_variance": str(cumulative_variance(
                full_ratios["individual_ratio"], cumulative_ratio=full_ratios["cumulative_ratio"],
                output_path=destination / f"{prefix}_cumulative_variance.png", title=title,
            )),
        }
    return paths
