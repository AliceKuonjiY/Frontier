# Qwen3-4B 在 H200 与 HPP2 上的四项复现实验

四项实验使用同一版 Qwen3-4B，评估纯 H200 服务的预测误差、用 HPP2 替换 Decode FFN 的收益，以及主机与 HPP2 之间的 PCIe 带宽对整机吞吐的影响。服务请求各含 512 个输入 token 和 64 个输出 token。当前分支为 `qwen3-4b-pd-af-simulator`（历史参考基线见 `a1afa39dabdf998c350cbf9119fdef9fafd493c1` 与 1210 canonical 表说明）。回放可在 CPU 上运行，输入和参考结果均在本目录。

| 实验 | 对照与方法 | 可以得出的结论 |
|---|---|---|
| 1 · 8 卡 H200，PD 吞吐准确度 | 4 张做 Prefill，4 张做 Decode，两端各 2 个 TP2 副本。对 AI Lab 同一轮回放相对到达时间和实际 P/D 副本，使用 Frontier 的原生调度队列、算子预测与事件计时。 | B16、B32、B64 的五轮实测中位数为 2955.03、4652.24、6807.32 输出 token/s；1210 canonical 表预测为 3009.09、4766.81、6421.42。绝对相对误差分别为 1.83%、2.46%、5.67%。B16/B32 在 5% 内，B64 略高于 5%。 |
| 2 · 独立 Decode FFN | 8 张 H200 比较四种布局，各档取五轮中位数最高者。8 张双 die HPP2 作为 16 个 rank 做 TP16，用上游的算子、归约及权重搬运表计算同一工作量的耗时。 | T32 的 HPP2 预测吞吐高 93.58%，T256 高 15.88%。H200 一侧有真机确认轮，HPP2 一侧是估算。 |
| 3 · 16 卡整机更换 FFN | 两种部署均保留 4 张 H200 做 Prefill、4 张 H200 做 Decode Attention（DA）。Decode FFN（DF）分别用 8 张 H200（2×TP4）或 8 张 HPP2（1×TP16）。逐轮输入相同，两边自行调度。 | 相对全 H200 部署，异构方案的五轮中位吞吐在 B16、B32、B64 分别变化 +0.58%、−1.59%、+2.05%。两边都是整机预测。 |
| 4 · HPP2 端点 PCIe 带宽 | 回放实验 3 的 B32 第 1 轮。两套部署的 DA↔DF 跨机网络均固定为每方向 18 GB/s，只改变主机与 HPP2 之间的 PCIe 有效带宽。全 H200 运行一次作为共同对照。 | HPP2 的 PCIe 为 9、18、24、36 GB/s 时，异构整机相对全 H200 的预测吞吐分别为 −16.54%、−1.60%、+2.80%、+7.78%。24 GB/s 是这条轨迹的四个测试档位中首个高于对照的档位。 |

### 如何理解这些数

B16、B32、B64 是一次突发有 16、32、64 个服务请求。T32 是一次独立 FFN 调用在所有卡上合计处理 32 个 token。实验 1、3 的每个 B 各有五轮，实验 4 的 B32-R01 只有一轮。B32 在实验 1 中也是直接预测；三档都没有用整机吞吐重新拟合参数。随机森林沿用算子 profiling 和上游默认搜索网格、三折交叉验证。

实验 1 汇报给定实测副本路由时的预测能力。驱动在运行时用请求序号指定 P/D 副本。第一个输出 token 和后续 63 个都在 D。真机吞吐分母是最早派发到最后一个客户端收到 SSE 完成事件的时间，模拟分母是首次到达到最后一个请求在引擎内完成的时间。两个分母的差异是验证条件的一部分。该实验只覆盖 P/D 分离。8 卡 CO 共置的混合批 Decode Attention 仍缺 H200 TP2 实测，未计入这里的结果。

实验 2 的工作量为全局 token 数 × 36 层 × 20 次权重循环，单位为 token-layer/s。HPP2 的计算按表中的 SOL 估算，TP16 归约采用 266 GB/s 的 die-to-die 场景，串行权重流式带宽为 18 GB/s。在设定的每 die 160 MiB 可用空间及单缓冲下，T8 至 T128 每次 36 层循环流入 2 层，T256 流入 3 层。代码先计算 36 层算子与归约总时间再加该循环的权重传输时间。20 次同样循环的倍率在吞吐的分子与分母中相消。

实验 3、4 复用上游 `examples/run_experiments/run_pdaf_experiments.py` 生成命令。原生 PD-AF 在 P 交接时登记首 token，其余 63 个经过 DA/DF。两套部署的 DA↔DF 跨机有效带宽均为每方向 18 GB/s，固定链路延迟为零。H200 DF 使用 RDMA 配置。HPP2 DF 的 HostBounce 配置还计入端点激活的 PCIe 往返和权重流式加载。实验 4 按每档 PCIe 带宽重算这两项耗时，再由 Frontier 重新调度整轮请求。36 GB/s 超过模型所设 PCIe Gen5 ×8 单链路约 31.5 GB/s 的单向理论上限，代表链路升级情景。HPP2 各档整机收益均待真机验证。

## 在仓库根目录运行

首次复现时可直接克隆实验分支。若收到的是固定提交的 GitHub 链接，可在克隆后运行 `git switch --detach <链接中的提交号>`，锁定同一份引擎、示例和数据。后续命令均从 Frontier 仓库根目录运行。

```sh
git clone --branch qwen3-4b-pd-af-simulator https://github.com/AliceKuonjiY/Frontier.git
cd Frontier
git rev-parse HEAD
```

先准备与历史运行匹配的 Python 与数值库。Windows 和 Linux 均可使用下面的 Conda 命令。

```text
conda create -n frontier-qwen-repro python=3.11.5 pip -y
conda activate frontier-qwen-repro
python -m pip install -r examples/run_experiments/qwen3_4b_h200_hpp2/requirements.txt
python -m pip install -e .
```

### 先验证数据和独立 FFN

以下 PowerShell 命令先校验 14 张输入及参考表的 SHA-256 与行数，然后计算独立 FFN 的 6 档结果。这一步只用 Python 标准库和仓库中的 profiling 表。Linux / macOS 的 Bash 首行改为 `e=examples/run_experiments/qwen3_4b_h200_hpp2`，其余命令相同。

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
| 实验 4 的 PCIe 带宽和全 H200 对照 | [运行与计时说明](pdaf/README.md)、[四档预测吞吐](reference/pcie_sweep.csv)、[五次运行明细](reference/pcie_rounds.csv) |
| 在另一份源码目录执行 | 各实验入口的 `--repo <Frontier根目录>`、`--data <输入目录>`、`--output <新目录>` |

复现校验读取 `reference/` 中的历史输出并按实验键对齐轮次或负载，默认要求完整覆盖，数值用相对和绝对容差 `1e-6` 验证。PD 的 reference 对应 1209 archive；1210 canonical 的数值变化见 [PD 说明](pd/README.md)。表中“预测准确度”的 5% 是模型相对真机的验收线，与复现校验的浮点容差用途不同。实验 1 取五轮预测中位数与五轮实测中位数，绝对相对误差为两者差值的绝对值除以实测中位数。实验 3 的变化百分比用两边各自的五轮中位数计算。改动硬件、带宽、轨迹或依赖后，请将结果保存到新目录并保留有效配置，便于和这份基线对照。

### 参考结果与复核

- 纯 H200 PD 使用 `--profile-source archive` 从空缓存开始，首轮用算子表训练 45 个模型，全部 15 轮预测吞吐与 reference 完全一致，560 个请求的到达时间、P/D 副本、D 首 token 及各 64 个输出均通过核验（archive 复核另验证空缓存 PD-B16-R01 为 2006.010878169664 输出 token/s）。
- 1210 canonical 的五轮中位吞吐为 B16 3009.09、B32 4766.81、B64 6421.42 输出 token/s；相对 1209 corrected 基线改善 B16/B32、B64 略低。逐项对照和时延见 [PD 说明](pd/README.md)。
- 从本目录的 120 条 H200 实测和基线提交中的 HPP2 表独立重算 FFN，六档结果与参考表一致。
- 16 卡整机从空缓存启动，两种部署各完成 15 轮。分组表与逐轮表来自这些运行记录。
- PCIe 扫描的参考数据来自引擎 `9c7c089` 上的五次回放。每次均完成 32 个请求、输出 2048 个 token，DA↔DF 每方向传输 371589120 字节。在 18 GB/s 基线下，全 H200 为 7033.22 输出 token/s，异构为 6920.66 输出 token/s，与实验 3 同一轮一致。
- 在本分支的 `a1afa39` 引擎基线上，从空预测缓存执行 `pdaf/run.py sweep` 后，四档汇总和五条运行明细的 CSV 均与上述参考文件逐字节一致。
