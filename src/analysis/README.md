# 冻结 checkpoint 的逐主成分消融

本目录分析链不会调用训练入口或优化器。完整入口为 `python -m src.analysis.experiment`，与 `src/main.py` 训练 CLI 分开。模型、PCA 和真实数据操作应在 Host C 执行。

```text
experiment.run_experiment / parse_config
    → checkpoint.load_frozen_checkpoint / build_frozen_classifier
    → data.prepare_iwildcam_data：固定 split、ID 顺序、预处理及标签来源
    → pca.collect_and_fit_pca
    → runner.run_component_ablation
        → loss_evaluation.evaluate_ce：未消融 Baseline
        → hooks.SingleComponentAblation + evaluate_ce：逐个 PC
        → evaluate_ce：移除 Hook 后复查 Baseline
    → statistics.statistical_analysis / plots.plot_results：读取 CSV
```

`--mode smoke` 只载入一次 checkpoint 和固定分类头，用单个真实 Batch 观察
Attention/MLP Hook、记录 shape/CLS/logits/CE 并清理 Hook；不拟合 PCA、不消融。
`--mode experiment` 才运行完整 PCA 与逐 PC 链路。CLI 强制 layer_index=8、R=384、
明确 token_scope、fit=train 和显式 CE split；`fit_samples` / `eval_samples` 仅按
split 原顺序截取前 N 个样本。完整分析将对两个模块各执行配置数量的独立 PC 消融。

实验目录必须不存在，入口写入 `experiment_config.json`、`experiment_manifest.json`、
固定顺序 `fit_samples.csv` / `eval_samples.csv` 和 `class_mapping.json`。消融器在
`ablation/` 下写入损失、解释率、PCA 工件与内部 manifest；后处理结果为统计 JSON
及 `figures/`。配置、PCA 工件、消融 CSV 和统计 JSON 关联自动计算的 checkpoint
SHA256。PCA 基底在内存中拟合并直接用于本次消融；保存的 `pca_artifacts.pt` 是
研究工件副本，入口不会从磁盘读回它，跨进程恢复尚未实现。checkpoint SHA 只能
识别文件字节，`--checkpoint-role no-pca-dropout` 是来源声明，需用原训练记录另行核实。

Host C 的真实数据和 CUDA 验收命令示例（将路径替换为远程实际存在的值）：

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m src.analysis.experiment \
  --mode smoke --checkpoint /path/to/no_pca_checkpoint.pt \
  --data-location /path/to/datasets --output-dir /path/to/new_smoke_exp \
  --checkpoint-role no-pca-dropout --fit-split train --eval-split id_val \
  --token-scope cls --device cuda:0 --batch-size 64 --eval-samples 64
```

Smoke 的 fit 样本清单记录 train split 固定顺序中的第一个真实样本，
`fit_records_consumed=false`；Smoke 不会用该样本拟合 PCA，不能把它解释为 PCA 拟合证据。
此外，数据准备仍会扫描完整 metadata 并逐行核对 WILDS 输入/标签数组；`--eval-samples`
只限制图像读取和前向的样本数，不会把 metadata 验收变成只读一个 batch。确认 Smoke
通过后，再以全新目录运行 `--mode experiment`，通常至少需要 385 个 PCA 拟合样本；
正式分析建议不设置 fit/eval 样本上限且 `component-count=384`。

完整入口命令示例如下，仅供在已同步本轮源码的 Host C 项目中显式执行；本次没有运行。
`CHECKPOINT` 必须指向已用原训练记录确认的 no-PCA-dropout 文件，`TOKEN_SCOPE` 必须由
研究者明确设为 `cls` 或 `all_tokens`，二者是不同干预，不能混合成一组结果。

```bash
cd /root/autodl-tmp/code/fixed_project
export CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${CHECKPOINT:?set the verified no-PCA-dropout checkpoint path}"
: "${TOKEN_SCOPE:?set cls or all_tokens explicitly}"
EXP="/root/autodl-tmp/outputs/component_ablation/pc_$(date -u +%Y%m%dT%H%M%SZ)_${RANDOM}"
test -f "$CHECKPOINT" && test ! -e "$EXP" || exit 1
python -m src.analysis.experiment \
  --mode experiment --checkpoint "$CHECKPOINT" \
  --data-location /root/autodl-tmp/datasets --output-dir "$EXP" \
  --checkpoint-role no-pca-dropout --fit-split train --eval-split id_val \
  --token-scope "$TOKEN_SCOPE" --device cuda:0 \
  --layer-index 8 --rank 384 --batch-size 64 --workers 0 --seed 0 \
  --component-count 384 --top-k 90
```

该命令拟合完整 train split，评估完整 id_val；它是冻结模型消融实验，不是训练。
运行前应先完成下述合成数据检查和真实单 Batch Smoke。新的独立检查目录可以使用
`--mode experiment --fit-samples 512 --eval-samples 64 --component-count 2 --top-k 2`
验收完整接口；仍拟合 R=384，且仅在数值秩至少为 384 时继续，不能当作完整研究结果。

改动后的轻量契约测试应在 Host C 仓库根目录执行；它们使用合成数据和小型 CPU 模块，
不加载真实 checkpoint、WILDS 数据或训练模型：

```bash
python -m unittest \
  src.analysis.tests.test_data_integrity \
  src.analysis.tests.test_experiment_protocol \
  src.analysis.tests.test_postprocessing -v
```

## 三个新文件的职责

| 文件 / 接口 | 输入 | 返回或作用 |
|---|---|---|
| `loss_evaluation.py / evaluate_ce()` | 冻结 encoder、固定分类头、评估 DataLoader | `mean_ce`、`loss_sum`、`num_samples`、`num_batches`、`input_hash`；可选逐样本损失和标签 |
| `hooks.py / SingleComponentAblation` | encoder、某模块的 PCA 结果、从 0 开始的 PC 索引、明确的 token_scope | 临时替换所选模块输出，离开 `with` 时移除 Hook；记录触发次数和样本数 |
| `runner.py / run_component_ablation()` | 上述对象、两份 PCA 结果、来源声明、新输出目录 | 保存下列文件；返回 Baseline、恢复后 Baseline、结果行列表和文件路径 |

平均 CE = 全部逐样本 CE 之和 / 实际样本数，最后一个小 Batch 不会被过度加权。这里使用固定零样本分类头，普通多分类 CE，不抽取训练时的随机 Prompt，不加 class weight 或 label smoothing。类别顺序由 `checkpoint.py` 构建的分类头和 DataLoader 共同保证，代码只检查标签范围，不能由数值标签独立证明语义映射正确。

Hook 对模块输出 `h` 执行：

`h_new = h - ((h - mean) @ basis[:, j]) * basis[:, j]`

这把一个**中心化 PCA 系数**置零，保留其他方向及未保留子空间，既不是清零原始神经元，也不是用前 R 个方向截断重建。Attention 的 tuple 只替换第一个 Tensor，保留其余返回值。每次只作用于一个模块的一个 PC，不累计消融，不同时消融 Attention 和 MLP。

`token_scope` 无默认值：`cls` 只改 CLS；`all_tokens` 把同一份 CLS 拟合基底和均值应用到整个 token 序列。这是两种不同干预，需你明确决定，不能混在同一统计组。

## 输出契约：statistics.py 和 plots.py 读取什么

每次使用一个**尚不存在的新输出目录**，不覆盖旧结果。示例保存根目录可选 Host C 的 `/root/autodl-tmp/outputs/component_ablation/`，具体实验子目录由调用者指定。

| 文件 | 内容及用途 |
|---|---|
| `component_losses.csv` | 每个已完成消融一行；用于相关分析、解释率—ΔCE 散点图和 PC 编号—ΔCE 图 |
| `pca_ratios.csv` | 每模块 D 行完整解释率；用于累计解释率曲线，而不是只保存前 R 项 |
| `pca_artifacts.pt` | 两模块的固定 mean `[D]`、basis `[D,R]`、比例及 PCA 元数据，以及固定分类头 state_dict/normalize；不含 encoder 权重或 optimizer |
| `baseline.json` | `initial` 和 `restored` 两次未消融评估；中途失败时 restored 可能仍为 null |
| `run_manifest.json` | 配置、来源声明、状态 running/completed/failed、完成数量、异常信息、前后模型数值哈希和输出路径 |

`component_losses.csv` 的字段：

| 字段 | 类型 / 含义 |
|---|---|
| `module_name`, `layer_index` | attention/mlp；0 起始层索引，8 对应人类第 9 层 |
| `component_index`, `component_number` | 0 起始 PC 索引；1 起始展示编号，二者相差 1 |
| `token_scope` | cls 或 all_tokens |
| `individual_ratio`, `cumulative_ratio` | 当前 PC 的独立解释率；截至该 PC 的累计解释率，均为 0–1 的比例 |
| `baseline_ce`, `ablated_ce`, `delta_ce` | 未消融 CE；本次消融 CE；两者之差，正值表示损失上升 |
| `num_samples`, `num_batches`, `input_hash` | 本轮样本数、Batch 数、实际图像与标签的 SHA256 |
| `hook_applications`, `hook_samples`, `ablation_application_status` | Hook 执行次数、样本数及 applied；代表执行了投影干预，不保证损失变化非零 |
| `checkpoint_id`, `fit_split`, `eval_split` | 调用者声明的 checkpoint 标识、拟合 split、评估 split；不自动验证数据无泄漏 |

`pca_ratios.csv` 字段为 `module_name, layer_index, component_index, component_number, individual_ratio, cumulative_ratio, basis_retained, N, D, selected_R`。N 是 **PCA 拟合样本数**，区别于消融 CSV 的评估样本数；`basis_retained=False` 的方向没有保存基向量，不能消融。N<D 时完整解释率列表尾部可能补零，不代表拟合出额外方向。

CSV 读入后请按 `module_name` 分组，并按 `component_index` 排序。CSV 文本需要由你的读取库转换数值/布尔类型。`individual_ratio` 对应原任务书中的 `explained_variance_ratio`；保留该命名以与现有 pca.py 一致。

## 变量如何划分

- **主要自变量**：消融哪个模块、哪个 PC。改变层或 token_scope 时，它们也成为实验因素；本轮通常固定 layer_index=8。
- **响应变量**：`ablated_ce`，主要比较 `delta_ce = ablated_ce - baseline_ce`。
- **解释变量**：`individual_ratio` 是该固定 PCA 的属性，不是独立施加的干预；`cumulative_ratio` 是派生量。
- **控制条件**：checkpoint、分类头和类别映射、PCA 均值/基底、拟合数据、评估样本/顺序/预处理、Batch 划分、CE 定义和设备/精度。

Spearman/Kendall、Top-K 和绘图由后两文件处理，定义见下节。本接口只保存聚合损失；未来若要按样本 Bootstrap，需要另外持久化配对的逐样本损失，不能仅凭这些均值构造样本级置信区间。

## statistics.py / plots.py：保留原思路后的修改

| 你原来的思路 | 保留内容与修正 |
|---|---|
| Spearman 和 Kendall | 仍比较独立解释率与有符号 ΔCE；Attention/MLP 分开，Kendall 使用 tau-b；常量输入或少于 3 个 PC 时返回不可判定状态和 null |
| Top-90 交集 | 默认 K=90 可配置；修正升序取最小值的问题，降序取最大值，并用真实 PC 索引求交集；并列时按 PC 索引升序确定，另记录边界并列 |
| 解释率—损失散点图 | 保留红色和 10×6 大小，改为真正散点；默认画 ΔCE，可显式选择原来的平均消融 CE |
| 排名—损失图 | 保留蓝色，同步排序解释率与对应损失；批量入口使用真实 PC 编号，子集中的 PC1/PC11 不会误标成 PC1/PC2 |
| 累计解释率图 | 保留绿色和 cumsum，横轴改为 1..D；读取完整 pca_ratios.csv，不把前 R 项重新归一化；加 0.999 参考线 |
| 打印/保存结果 | 统计函数返回字典，可保存 JSON；绘图返回 PNG 路径，远程无弹窗；均拒绝覆盖已有同名输出 |

原代码中的 `component.csv`、`mean_ce_loss`、`delta_ce_loss` 与 runner 不一致，现改用真实的 `component_losses.csv`、`ablated_ce`、`delta_ce`。新增行主要负责读取与一致性检查，未改变模型、PCA、消融或 CE 算法，也未增加回归/优化方法。

**读取条件**：保留完整实验目录，至少包括两个 CSV 和同目录 `run_manifest.json`；manifest 必须为 `completed`。统计只读取消融 CSV 与 manifest，批量绘图还读取比例 CSV。拒绝重复 PC、NaN/Inf、未应用消融、输入哈希/数量不一致，以及 ΔCE 定义不匹配的记录。中断后的部分结果保留在磁盘，但当前接口不把它们当完整实验。可整体复制结果目录后再分析。

统计函数要求显式指定 `top_k_metric`：

- `delta_ce`：取有符号 ΔCE 最大的 K 个方向，关注损失上升；若正值不足 K 个，仍会包括零或负值，`positive_in_delta_top_k` 记录选中正值的数量。
- `abs_delta_ce`：取 |ΔCE| 最大的 K 个方向，关注变化幅度，包含损失下降的方向；不会改变 Spearman/Kendall 的有符号 ΔCE 定义。

K 不会自动缩小：每模块至少要有 K 条消融结果；小规模检查应明确用 K=1 或 2，完整 384 个 PC 可保留 K=90。相关系数只针对本次实际消融的 PC 集合，并非自动代表所有 D 个方向。p 值是探索性的原始值；同一模型、同一评估集的 PC 不是独立实验重复，代码不作显著性结论、不生成置信区间。

### Host C 后处理调用示例

从远程仓库根目录运行；将 `RESULT_DIR` 设为 runner **实际已经完成**的输出目录，`NEW_FIGURE_DIR` 设为一个尚不存在的图片目录。以下是函数接口，不是新增训练 CLI；直接执行 `statistics.py` 或 `plots.py` 不会自动读取结果。

```python
from pathlib import Path
from src.analysis.statistics import statistical_analysis
from src.analysis.plots import plot_results

result_dir = Path(RESULT_DIR)
summary = statistical_analysis(
    result_dir / "component_losses.csv",
    top_k_metric="delta_ce", top_k=90,
    output_path=result_dir / "statistics_signed_top90.json",
)
images = plot_results(
    result_dir / "component_losses.csv", result_dir / "pca_ratios.csv",
    NEW_FIGURE_DIR, y_metric="delta_ce",
)
```

`summary['modules']['attention']` 与 `['mlp']` 分别包含相关系数/原始 p 值、Top-K PC 列表、交集数量及比例、并列标记。PC 列表是 **0 起始 component_index**，图片横轴展示 **1 起始 component_number**。字典顶层记录 checkpoint、split、层、token_scope 和排名定义；只有指定 `output_path` 才保存 JSON。

`images` 返回模块到三张 PNG 路径的映射，两个模块都有消融结果时共 6 张。若想保留原来的平均损失画法，换用 `y_metric='ablated_ce'` 和另一个新图片目录。单独调用 `scatterplot`/`rank_ce_loss` 时也要传入对应的 y 数据和 `output_path`；`y_metric` 只指定标签，不会替你转换数据。

现有环境需能导入 NumPy、pandas；统计另需 SciPy，绘图另需 Matplotlib，本次没有安装依赖。

### Host C 合成数据检查（尚未执行）

```bash
python -m unittest src.analysis.tests.test_postprocessing -v
```

从远程仓库根目录执行。测试只构造临时小 CSV/manifest，覆盖模块分组、两种 Top-K、并列、行顺序不变性、错误输入、排序配对、6 张 PNG 和不覆盖旧输出；不加载模型/数据集，不执行 PCA 或训练。其通过状态须以 Host C 的实际输出为准。

## Host C 调用接口示例（不是已执行实验）

以下对象由你的远程入口提前准备：`encoder`、`head`、`fit_loader`、`eval_loader`、`checkpoint_id`、`FIT_SPLIT`、`EVAL_SPLIT`、`TOKEN_SCOPE`、`NEW_OUTPUT_DIR`。使用 `encoder.val_preprocess` 和确定性 DataLoader，评估不要 shuffle 或随机增强。PCA 建议在事先约定的拟合 split 上建立，与评估用途明确区分。

```python
from src.analysis.pca import collect_and_fit_pca
from src.analysis.runner import run_component_ablation

pca_results = collect_and_fit_pca(
    encoder, fit_loader, layer_index=8, R=384, checkpoint_id=checkpoint_id,
)
result = run_component_ablation(
    encoder, head, pca_results, eval_loader,
    output_dir=NEW_OUTPUT_DIR,
    checkpoint_id=checkpoint_id, fit_split=FIT_SPLIT, eval_split=EVAL_SPLIT,
    token_scope=TOKEN_SCOPE,
    component_indices={"attention": [0, 1], "mlp": [0, 1]},
    max_batches=1,
)
```

先用小规模函数接口验收：应有 4 行消融结果、6 次评估遍历；每轮 Hook 次数等于 num_batches，输入哈希一致，恢复后 Baseline 在容差内相等，manifest 为 completed。R=384 的中心化 PCA 至少要求 385 个拟合样本。该 CLI 固定 R=384，不支持较小 R；若要测试更小 R，需单独调用 `fit_pca` / `collect_and_fit_pca`，不能把这类测试称为本入口的完整协议。`max_batches=1` 只限制上面评估调用，不限制先前 PCA 拟合。

正式分析时取消 `component_indices` 和 `max_batches`，才是全部保留 PC 和全部评估样本。两个模块各 384 个 PC，加初始和恢复后 Baseline，合计 **770 次完整评估遍历**，不是 770 个 Batch；PCA 只拟合一次。输入逐次哈希会增加 CPU 复制和读取成本，不缓存整个图像数据集。

## 中断、状态和验证边界

每条完成的消融 CSV 行都会 flush/fsync；manifest 随之更新。Ctrl+C 或异常会清除当前 Hook 并尽量记录 failed。断电/SIGKILL 不保证更新最后一次 manifest，故 running 不等于仍有进程，部分结果也不等于完成。重跑用新目录，当前没有断点续跑接口。原 checkpoint 只读，不需要恢复训练状态。

结束前复算 Baseline，并检查 encoder/分类头参数与 buffer 的 SHA256 未变化；失败会抛异常，不能把该目录当完整结果。输入哈希检查的是数值、顺序、dtype、shape 和 Batch 边界，不是外部样本 ID，也不能证明拟合 split 和评估 split 无重叠。

当前仅完成本地源码编辑和静态核对，未在 Windows 执行 Python、推理、PCA 或训练。OpenCLIP 版本对应的实际输出布局、checkpoint/head 精度兼容性和真实数据数值结果，仍需 Host C 验收。代码保留原模型精度，不自动添加 autocast 或更改分类头精度；精度不匹配时应先明确评估方案。

2026-12-17 验证记录：使用已安装 Pylance 的 JavaScript 解析器，对 checkpoint.py、pca.py、hooks.py、loss_evaluation.py、runner.py 做静态语法解析，均无语法诊断；这不代表导入或数值测试通过。通过 PowerShell Get-FileHash 比较本次编辑前后 src 下已有的 26 个 Python 文件，均未改变；新增 hooks.py、loss_evaluation.py、runner.py。原有 ce_ablation.py/utils.py 的注释编辑及其尾部空格属于任务开始前的修改，未处理。没有连接远程、执行 Python、安装依赖或生成真实实验结果。

2026-12-18 验证记录：保留用户的相关分析、Top-90 交集和三类图思路，改写 statistics.py、plots.py，增加 tests/test_postprocessing.py 并补充本文的输入条件、接口与输出说明。实际检查命令包括 `git status --short`、`git diff --check -- src/analysis`、`rg -n` 源码字段/函数核对，以及 `Get-ChildItem -LiteralPath src -Filter '*.py' -Recurse` 配合 `Get-FileHash -Algorithm SHA256` 的前后清单比较：原有 31 个 Python 文件中只有这两个文件改变，其余 29 个未变，无原文件缺失；新增一个测试文件。借助已安装 Pylance 的 JavaScript 解析器解析这三个 Python 文件，均无语法诊断；直接扫描三个文件和 README 的行尾空白，未发现问题。首次用 rg 读取不存在的 requirements/environment 通配路径报错，改用 `rg --files -g '*requirements*' -g '*environment*' -g 'pyproject.toml'` 后仍未找到这些环境声明，未据此声称依赖已验收。没有执行 Python、单元测试、绘图、PCA、模型推理或训练，没有连接远程或安装依赖。当前状态：实现及静态检查完成，Host C 导入、数值与图片测试待验证；下一步是在远程仓库根目录执行上面的 unittest 命令。

2026-12-18 本轮入口补充及只读复核：新增 experiment.py、data.py、smoke.py、
tests/test_data_integrity.py、tests/test_experiment_protocol.py；补充 checkpoint.py、
pca.py、runner.py、statistics.py 的来源记录与检查；zeroshot.py 只增加可选显式类别清单
入口，保留原分类头计算。未重写 hooks.py、loss_evaluation.py、PCA_svd、逐 PC 循环或
plots.py。已静态追踪单次加载 Encoder → 固定分类头 → 同一 Encoder 双模块独立 PCA →
同一评估 loader Baseline/逐 PC/恢复后 Baseline → 有符号 ΔCE 统计及六张图。
checkpoint 文件 SHA 与配置、内存 PCA、导出工件、CSV、统计和最终清单关联；最终哈希
清单另含配置、Baseline JSON 和消融运行清单。新增 CLI 必须指定 token_scope，固定第
9 层/R=384，先验检查中心化秩上界，并在拟合后按全谱比例验收数值秩。

实际执行：`python -B -c` 仅调用标准库 ast.parse 解析 src/analysis 下 15 个 Python 文件
及 src/models/zeroshot.py，共 16 个文件全部通过；没有导入项目、执行测试、模型、PCA
或数据代码。另运行 `git status --short --branch`、`git diff --check`、`rg -n` 及
PowerShell 行尾空白扫描。全局 diff 检查仍报告本轮开始前已有 ce_ablation.py/utils.py
注释行的尾随空白，本轮保留。一次针对不存在的源码片段的 apply_patch 校验失败，未
改变文件，读取实际片段后已修正；Windows rg 的通配路径错误改用目录及具体文件搜索。

只读审查结论：入口参数及模块间接口静态可衔接；真实导入、CUDA 确定性、OpenCLIP
输出布局/精度、WILDS metadata 对应关系和上述契约测试均为 NOT VERIFIED，需 Host C
实测。文件 SHA 和 ViT 结构不能证明无 Dropout 训练来源或 laion400m_e31 权重来源。
无显式 y/category_id 证据时保留类别语义映射 NOT VERIFIED；Smoke 不会把类别数/标签
范围通过冒充语义验证。直接函数接口为兼容旧调用仍可无文件 SHA，正式研究应使用本轮
完整入口；component_ablation/ 内旧文件不是本入口的导入路径，暂未删除。跨进程 PCA
恢复及中断续跑未实现。实现/静态复核已完成，真实环境验收待完成。
