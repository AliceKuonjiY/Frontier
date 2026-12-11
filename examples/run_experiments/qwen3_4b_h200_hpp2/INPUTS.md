# 输入与参考数据

`inputs/` 包含复现四项结论实际要用的 7 张 CSV。服务请求保留轮内序号、相对到达时间、长度和逻辑副本编号。H200 采集环境为 vLLM 0.25.1、FlashInfer 0.6.13，Qwen3-4B 使用在线 per-tensor FP8 线性权重和 BF16 Attention/KV。模型快照为 `Qwen/Qwen3-4B@e619e22b5609bd7c38a835536155c19825f8fa5e`。

| 包内文件 | 记录与来源 | 用途 |
|---|---|---|
| `inputs/requests.csv` | 560 行。来自交接验证表 `02_request_replay_inputs.csv` 的 PD 子集，轮内按 request_seq 排序。时间为相对本轮首个请求的毫秒数。 | 实验 1、3、4 的到达轨迹。仅实验 1 使用 P/D 副本编号。 |
| `inputs/pd_measured.csv` | 15 行。由 AI Lab 整机请求日志汇总，保留总输出 token、首请求派发到末请求 SSE 完成的时长（ms）、实测吞吐。 | 实验 1 的评分目标。预测计时使用独立算子表。 |
| `inputs/ffn_confirm.csv` | 120 行。AI Lab 的 H200 独立 FFN 确认轮，4 种布局 × 6 档 T × 5 轮。记录冻结设置、总 token-layer、实测时长（ms）和吞吐。 | 实验 2 的 H200 基线，按档位和布局先取五轮中位数，再选同档最快布局。 |
| `inputs/profiles/linear_op_kernel_only.csv` | AI Lab 2026-12-09 回传的 H200 分片线性算子及 MLP 内核时间（ms）；归档副本。 | `run_pd.py --profile-source archive` 和 `qwen3_4b_h200_hpp2/pdaf/run.py` 的 pair/sweep 使用；PD 默认使用 `data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv`。 |
| `inputs/profiles/cpu_overheads.csv`、`cpu_overheads_kernel_only.csv`、`kernel_gap.csv` | AI Lab 2026-12-09 回传的 H200 主机开销及 kernel gap 表，字节内容保留原样；归档副本。 | `run_pd.py --profile-source archive` 用于旧基线复现；PD 默认使用 `data/profiling/cpu_overhead/h200_dgx/Qwen3-4B/` 和 `data/profiling/compute/h200/Qwen3-4B/kernel_gap.csv`。 |

其他输入取自同一提交的 Frontier `data/profiling/`。H200 的 Attention 表和模型配置随上游仓库提供。HPP2 的 TP16 计算、die-to-die 归约、权重流式与端点开销采用上游估算。通信实验扫描的是解析模型的链路有效带宽，详见 `pdaf/config.py`。

`reference/` 是这版配置的对照答案。PD 与 16 卡系统各有逐轮和分组两张表，独立 FFN 有一张六档表，通信有一张三档带宽表。PD 回放（`pd/run_pd.py`）默认使用仓库 canonical `data/profiling/` 的 1210 表；`inputs/profiles/` 保留 2026-12-09 归档，仍用于 `pdaf/run.py`（pair/sweep）、`run_pd.py --profile-source archive` 与 `tables.json` 校验。`verify.py` 在产生结果后才读取对照答案。`tables.json` 记录每个输入文件及参考表的 SHA-256 和数据行数，可用 `python check_data.py` 核对。
