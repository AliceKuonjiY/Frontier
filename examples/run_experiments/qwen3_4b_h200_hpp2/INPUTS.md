# 输入与参考数据

`inputs/` 包含复现四项结论实际要用的 7 张 CSV。服务请求保留轮内序号、相对到达时间、长度和逻辑副本编号。H200 采集环境为 vLLM 0.25.1、FlashInfer 0.6.13，Qwen3-4B 使用在线 per-tensor FP8 线性权重和 BF16 Attention/KV。模型快照为 `Qwen/Qwen3-4B@e619e22b5609bd7c38a835536155c19825f8fa5e`。

| 包内文件 | 记录与来源 | 用途 |
|---|---|---|
| `inputs/requests.csv` | 560 行。来自交接验证表 `02_request_replay_inputs.csv` 的 PD 子集，轮内按 request_seq 排序。时间为相对本轮首个请求的毫秒数。 | 实验 1、3、4 的到达轨迹。仅实验 1 使用 P/D 副本编号。 |
| `inputs/pd_measured.csv` | 15 行。由 AI Lab 整机请求日志汇总，保留总输出 token、首请求派发到末请求 SSE 完成的时长（ms）、实测吞吐。 | 实验 1 的评分目标。预测计时使用独立算子表。 |
| `inputs/ffn_confirm.csv` | 120 行。AI Lab 的 H200 独立 FFN 确认轮，4 种布局 × 6 档 T × 5 轮。记录冻结设置、总 token-layer、实测时长（ms）和吞吐。 | 实验 2 的 H200 基线，按档位和布局先取五轮中位数，再选同档最快布局。 |
| `inputs/profiles/linear_op_kernel_only.csv` | AI Lab 2026-12-09 回传的 H200 分片线性算子及 MLP 内核时间（ms）；归档副本。 | 旧结果复现；实验 1 默认改读 `data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv`，实验 3、4 的 H200 arm 仍读取此归档副本。 |
| `inputs/profiles/cpu_overheads.csv`、`cpu_overheads_kernel_only.csv`、`kernel_gap.csv` | AI Lab 2026-12-09 回传的 H200 主机开销及 kernel gap 表，字节内容保留原样；归档副本。 | 实验 1 的旧基线复现；实验 1 默认改读 `data/profiling/cpu_overhead/h200_dgx/Qwen3-4B/` 和 `data/profiling/compute/h200/Qwen3-4B/kernel_gap.csv`。PD-AF 实验不读取这些归档 CPU 表。 |

其他输入取自同一提交的 Frontier `data/profiling/`。H200 的 Attention 表和模型配置随上游仓库提供。HPP2 的 TP16 计算、die-to-die 归约、权重流式与端点开销采用上游估算。实验 4 读取 `data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only_stream2.csv`。这张 18 GB/s 基线表的输入准备时间已包含激活搬入和两层流式权重加载，输出处理时间包含激活搬出。扫描时只缩放表中 TP16 的这两项。两套部署的 DA↔DF 跨机网络始终为每方向 18 GB/s。[实验说明](pdaf/README.md)

`reference/` 保存参考结果。PD 与 16 卡整机对照各有逐轮和分组两张表，独立 FFN 有一张六档表；实验 4 的 `pcie_sweep.csv` 含四档 PCIe 带宽及相对同一全 H200 对照的吞吐变化，`pcie_rounds.csv` 含一次全 H200 和四次异构运行的明细。实验 1 的 PD 入口默认使用仓库 canonical `data/profiling/` 的 1210 表；实验 3、4 的 H200 arm 仍从 `inputs/profiles/` 读取 1209 线性算子表，`inputs/profiles/` 中的 CPU/kernel-gap 归档只用于 `tables.json`/旧结果复现。`verify.py` 在产生输出后与参考结果逐项核对。`tables.json` 记录 7 张输入/归档表和 7 张参考表的 SHA-256 与数据行数，可用 `python check_data.py` 核对。
