# Qwen3-4B 在 H200 与 HPP2 上的四项复现实验

这一组实验回答三个问题：Frontier 预测纯 H200 服务吞吐的误差有多大，用 HPP2 替换 Decode FFN 后有多少收益，链路带宽会怎样改变这个收益。服务侧使用 Qwen3-4B、每请求 512 个输入 token 和 64 个输出 token。仿真器与仓库内的算子表固定在 `9c7c0898bbffae3830bb7eb9c06ca3c860f0d441`，这个目录提供回放代码、输入和历史参考结果。仿真在 CPU 上运行。复现基准结果不需要 H200 或 HPP2 实机。

| 实验 | 对照与方法 | 可以得出的结论 |
|---|---|---|
| 1 · 8 卡 H200，PD 吞吐准确度 | 4 张做 Prefill，4 张做 Decode，两端各 2 个 TP2 副本。对 AI Lab 同一轮回放相对到达时间和实际 P/D 副本，使用 Frontier 的原生调度队列、算子预测与事件计时。 | B16、B32、B64 的五轮实测中位数为 2955.03、4652.24、6807.32 输出 token/s；1210 canonical 表预测为 3009.09、4766.81、6421.42。绝对相对误差分别为 1.83%、2.46%、5.67%。B16/B32 在 5% 内，B64 略高于 5%。 |
| 2 · 独立 Decode FFN | 8 张 H200 比较四种布局，各档取五轮中位数最高者。8 张双 die HPP2 作为 16 个 rank 做 TP16，用上游的算子、归约及权重搬运表计算同一工作量的耗时。 | T32 的 HPP2 预测吞吐高 93.58%，T256 高 15.88%。H200 一侧有真机确认轮，HPP2 一侧是估算。 |
| 3 · 16 卡整机更换 FFN | 两种部署均保留 4 张 H200 做 Prefill、4 张 H200 做 Decode Attention（DA）。Decode FFN（DF）分别用 8 张 H200（2×TP4）或 8 张 HPP2（1×TP16）。逐轮输入相同，两边自行调度。 | 相对全 H200 部署，异构方案的五轮中位吞吐在 B16、B32、B64 分别变化 +0.58%、−1.59%、+2.05%。两边都是整机预测。 |
| 4 · 通信带宽敏感性 | 固定实验 3 的 B32 第 1 轮，分别让两种部署使用每方向 9、18、36 GB/s。每档比较双边同带宽，另算 H200 固定在 18 GB/s 的对照。 | 当 HPP2 侧为 36 GB/s，相对 18 GB/s 的 H200 基线高 1.89%；若两边都用 36 GB/s，异构侧低 1.66%。这个结果描述单条轨迹及指定拓扑。 |

### 如何理解这些数

B16、B32、B64 是一次突发有 16、32、64 个服务请求。T32 是一次独立 FFN 调用在所有卡上合计处理 32 个 token。实验 1、3 的每个 B 各有五轮，实验 4 的 B32-R01 只有一轮。B32 在实验 1 中也是直接预测；三档都没有用整机吞吐重新拟合参数。随机森林沿用算子 profiling 和上游默认搜索网格、三折交叉验证。

实验 1 汇报给定实测副本路由时的预测能力。驱动在运行时用请求序号指定 P/D 副本。第一个输出 token 和后续 63 个都在 D。真机吞吐分母是最早派发到最后一个客户端收到 SSE 完成事件的时间，模拟分母是首次到达到最后一个请求在引擎内完成的时间。两个分母的差异是验证条件的一部分。该实验只覆盖 P/D 分离。8 卡 CO 共置的混合批 Decode Attention 仍缺 H200 TP2 实测，未计入这里的结果。

实验 2 的工作量为全局 token 数 × 36 层 × 20 次权重循环，单位为 token-layer/s。HPP2 的计算按表中的 SOL 估算，TP16 归约采用 266 GB/s 的 die-to-die 场景，串行权重流式带宽为 18 GB/s。在设定的每 die 160 MiB 可用空间及单缓冲下，T8 至 T128 每次 36 层循环流入 2 层，T256 流入 3 层。代码先计算 36 层算子与归约总时间再加该循环的权重传输时间。20 次同样循环的倍率在吞吐的分子与分母中相消。

实验 3、4 复用上游 `examples/run_experiments/run_pdaf_experiments.py` 生成命令。原生 PD-AF 在 P 交接时登记首 token，其余 63 个经过 DA/DF。两边有相同的 DA↔DF 有效带宽和零固定链路延迟（实验 3 为每方向 18 GB/s），累加的设备端时间则随部署而变。H200 DF 使用 RDMA 配置；HPP2 DF 的 HostBounce 配置还计入 HPP2 端点的双向 PCIe 搬运和权重流式加载。服务还包含 Prefill、Attention、等待与排队。这解释了独立 FFN 的加速为何不会按相同比例反映在整机吞吐上。HPP2 尚缺对应的整机真机对照。

## 在仓库根目录运行

先克隆包含本示例的实验分支。当需要复现报告的具体版本时，检出发布者提供的**含本目录的提交号**。上文的 `9c7c089` 是所用引擎的基线提交。以下命令均从 Frontier 仓库根目录运行。

先准备与历史运行匹配的 Python 与数值库。Windows 和 Linux 均可使用下面的 Conda 命令。

```text
conda create -n frontier-qwen-repro python=3.11.5 pip -y
conda activate frontier-qwen-repro
python -m pip install -r examples/run_experiments/qwen3_4b_h200_hpp2/requirements.txt
python -m pip install -e .
```

### 先验证数据和独立 FFN

以下 PowerShell 命令先校验 13 张输入及参考表的 SHA-256 与行数，然后计算独立 FFN 的 6 档结果。这一步只用 Python 标准库和仓库中的 profiling 表。Linux / macOS 的 Bash 首行改为 `e=examples/run_experiments/qwen3_4b_h200_hpp2`，其余命令相同。

```powershell
$e = "examples/run_experiments/qwen3_4b_h200_hpp2"
python "$e/check_data.py"
python "$e/ffn/run.py" --data "$e/inputs" --output "$e/runs/ffn"
python "$e/verify.py" ffn --output "$e/runs/ffn"
```

### 回放另外三项实验

服务仿真会训练随机森林并生成缓存。下面每条 `--output` 指向独立的新目录；保留产出的有效命令、分组表和逐轮数据供核查。算子训练使用的线程数可以用 `--workers` 调整。

```powershell
python "$e/pd/run_pd.py" --data "$e/inputs" --output "$e/runs/pd"
python "$e/pd/run_pd.py" --profile-source archive --data "$e/inputs" --output "$e/runs/pd-archive"
python "$e/verify.py" pd --output "$e/runs/pd-archive"
python "$e/pdaf/run.py" pair --data "$e/inputs" --output "$e/runs/pair"
python "$e/verify.py" pair --output "$e/runs/pair"
python "$e/pdaf/run.py" sweep --data "$e/inputs" --output "$e/runs/sweep"
python "$e/verify.py" sweep --output "$e/runs/sweep"
```

PD 默认使用 1210 canonical 表，`verify.py pd` 的 `1e-6` reference 对应 1209 archive，因此只有 `--profile-source archive` 的输出参与严格校验。实验 3、4 的 H200 arm 仍使用 `inputs/profiles/linear_op_kernel_only.csv` 归档，验证命令不变。

只想先观察一个实际批次，可以单独回放 B32 第 1 轮。单轮同样需要对应算子预测缓存，首次运行包含训练时间。

```powershell
python "$e/pd/run_pd.py" --run-id PD-B32-R01 --data "$e/inputs" --output "$e/runs/pd-one"
python "$e/pd/run_pd.py" --profile-source archive --run-id PD-B32-R01 --data "$e/inputs" --output "$e/runs/pd-one-archive"
python "$e/verify.py" pd --partial --output "$e/runs/pd-one-archive"
python "$e/pdaf/run.py" pair --run-id PD-B32-R01 --data "$e/inputs" --output "$e/runs/pair-one"
python "$e/verify.py" pair --partial --output "$e/runs/pair-one"
```

## 如何核对、怎样改变实验

| 想看或修改 | 从哪里开始 |
|---|---|
| 请求、基线与样本来源 | [输入数据说明](INPUTS.md)、`inputs/`、`tables.json` |
| 实验 1 的 CLI、实测路由与分组 | [原生 PD 配置](pd/config.json)、[PD 回放](pd/run_pd.py)、[逐轮结果](reference/pd_rounds.csv)、[分组结果](reference/pd_grouped.csv) |
| 实验 2 的硬件假设、算子求和与六档收益 | [FFN 计算](ffn/run.py)、[六档结果](reference/ffn.csv) |
| 实验 3 的 DF 硬件、TP、流式加载与链路 | [两种部署的配置](pdaf/config.py)、[实验入口](pdaf/run.py)、[逐轮配对](reference/pair_rounds.csv)、[五轮中位数](reference/pair_grouped.csv) |
| 实验 4 的链路带宽和比较分母 | [带宽实验入口](pdaf/run.py)、[两套对照](reference/sweep.csv) |
| 在另一份源码目录执行 | 各实验入口的 `--repo <Frontier根目录>`、`--data <输入目录>`、`--output <新目录>` |

复现校验读取 `reference/` 中的历史输出并按实验键对齐轮次或负载，默认要求完整覆盖，数值用相对和绝对容差 `1e-6` 验证。PD 的 reference 对应 1209 archive；1210 canonical 的数值变化见 [PD 说明](pd/README.md)。表中“预测准确度”的 5% 是模型相对真机的验收线，与复现校验的浮点容差用途不同。实验 1 取五轮预测中位数与五轮实测中位数，绝对相对误差为两者差值的绝对值除以实测中位数。实验 3 的变化百分比用两边各自的五轮中位数计算。改动硬件、带宽、轨迹或依赖后，请将结果保存到新目录并保留有效配置，便于和这份基线对照。

### 本次整理时的复核范围

- 用 `--profile-source archive` 实际回放纯 H200 PD 全部 15 轮，复用原实验的 RF 缓存，逐轮吞吐与 reference 完全一致，560 个请求均通过核对。另从空缓存重新训练并运行 archive 的 PD-B16-R01，得到 2006.010878169664 输出 token/s。
- 1210 canonical 的五轮中位吞吐为 B16 3009.09、B32 4766.81、B64 6421.42 输出 token/s；相对 1209 corrected 基线改善 B16/B32、B64 略低。逐项对照和时延见 [PD 说明](pd/README.md)。
- 从本目录的 120 条 H200 实测和基线提交中的 HPP2 表独立重算 FFN，六档结果与参考表一致。
- 16 卡整机与通信扫描核对了 30 次整机运行和 6 个带宽工况的归档结果。另以可信历史缓存实际重放 B32-R01 的两种 18 GB/s 部署和一个 36 GB/s 异构工况，吞吐分别为 7033.224、6920.661、7166.441 输出 token/s。该项复核未从空缓存重训全部整机工况。
