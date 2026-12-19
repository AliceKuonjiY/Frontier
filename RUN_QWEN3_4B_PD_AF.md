# Qwen3-4B PD-AF 仿真运行手册

## 已安装内容

Profiling 数据（来自 `scale/qwen3-4b-pd-af.zip`）已安装到：

```text
data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv
data/profiling/compute/h200/Qwen3-4B/{linear_op.csv,linear_op_kernel_only.csv,
                                      attention.csv,attention_kernel_only.csv}
data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv
data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only_stream{1,2,3}.csv
data/profiling/network/a2f_h200_to_hpp2/m2n_transfer_lut.csv
data/profiling/network/hpp2_16rank/{all_reduce.csv,all_reduce_superlink.csv,weight_stream_lut.csv}
data/profiling/network/h200_prefill_to_decode_attn/kv_cache_transfer_lut.csv
```

模型配置：

```text
data/config/models/Qwen3-4B.json
```

运行脚本：

```text
examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh
```

## 运行

在 Frontier 仓库根目录创建一次 uv 环境：

```bash
cd /home/yhu/Desktop/scale/Frontier
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e ".[test]"
```

然后运行：

```bash
cd /home/yhu/Desktop/scale/Frontier
export PYTHONPATH=$PWD
PYTHON_BIN=.venv/bin/python \
  bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh
```

也可以先激活 venv，再直接用 `bash`：

```bash
source .venv/bin/activate
bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh
```

常用覆盖参数：

```bash
PYTHON_BIN=.venv/bin/python \
NUM_REQUESTS=8 PREFILL_TOKENS=512 DECODE_TOKENS=64 ARRIVAL_PATTERN=burst \
RUN_ID=my_run bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 让请求按生成的时间到达，名义到达率为每秒 1 个请求
PYTHON_BIN=.venv/bin/python ARRIVAL_PATTERN=poisson QPS=1 RUN_ID=poisson1 \
bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 默认 WEIGHT_STREAM_LAYERS=2（严格二进制 170 MiB 可用 + 10 MiB overhead 下最小可行档位）；
# 2/3 可行，0/1 默认 fail fast
PYTHON_BIN=.venv/bin/python WEIGHT_STREAM_LAYERS=3 RUN_ID=stream3 \
bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 仅诊断对照：显式放宽预算为名义 192 MiB / 0 overhead 运行全常驻（会输出 WARNING）
PYTHON_BIN=.venv/bin/python WEIGHT_STREAM_LAYERS=0 \
HPP2_USABLE_MEMORY_MB=192 HPP2_PLANNING_OVERHEAD_MB=0 RUN_ID=diag_stream0 \
bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 按 P/D 节点放置自动查 LUT（默认 KV_PD_PLACEMENT=auto）：<=8 卡走 NVLink，>8 卡走 RDMA 400G
PYTHON_BIN=.venv/bin/python PREFILL_REPLICAS=2 PREFILL_TP=2 DECODE_ATTN_REPLICAS=2 DECODE_ATTN_TP=2 \
RUN_ID=g8_nvlink bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 16 卡 NVLink 上界敏感性对照（需显式 override，输出 WARNING）或 RDMA 叠加固定延迟
PYTHON_BIN=.venv/bin/python KV_PD_PLACEMENT=same_node KV_ALLOW_INFEASIBLE_PLACEMENT=1 \
RUN_ID=sens_nvlink bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 角色级 vLLM V1 调度器覆盖（默认 MAX_TOKENS_IN_BATCH=8192，同时作用于 PREFILL 与 DECODE_ATTN；
# PREFILL 默认启用 chunked prefill 且 long_prefill_token_threshold=0 禁用单请求截断）
PYTHON_BIN=.venv/bin/python NUM_REQUESTS=32 MAX_TOKENS_IN_BATCH=16384 \
RUN_ID=burst32_16k bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 权重流式聚合争用与 DMA overlap 敏感性（默认 per_rank + none；double_buffer 需 stream-3）
PYTHON_BIN=.venv/bin/python WEIGHT_STREAM_LAYERS=3 \
WEIGHT_STREAM_BANDWIDTH_MODE=aggregate_limited WEIGHT_STREAM_OVERLAP_MODE=double_buffer \
RUN_ID=s3_agg_dbl bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# HPP2 FFN SOL 边界（default/roofline/serial）与 per-kernel gap（微秒）敏感性
PYTHON_BIN=.venv/bin/python HPP2_SOL_TIMING_BOUND=serial HPP2_KERNEL_GAP_US=1 \
RUN_ID=hpp2_serial_gap1 bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 架构上界敏感性（可选）：去掉两层权重流式与 HostBounce PCIe 激活搬运，仅保留 Direct M2N 带宽与单跳固定延迟
# （默认 170 MiB SRAM / stream-2 / host_bounce 物理护栏保持不变；需显式放宽 SRAM 预算并开启 rdma + skip endpoint）
PYTHON_BIN=.venv/bin/python WEIGHT_STREAM_LAYERS=0 \
HPP2_USABLE_MEMORY_MB=192 HPP2_PLANNING_OVERHEAD_MB=10 \
HPP2_M2N_PROTOCOL=rdma HPP2_SKIP_ENDPOINT_OVERHEAD=1 \
HPP2_M2N_BANDWIDTH_GBPS=288.0 HPP2_M2N_LATENCY_MS=0.005 \
RUN_ID=direct_m2n_36g_5us bash examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh

# 批量扫描 Direct M2N（9/18/36 GB/s × 0–20 us/hop 固定启动延迟 + S2 全 SRAM 保留 PCIe 消融）
python examples/run_experiments/run_pdaf_experiments.py --stage direct_m2n --list
```

Metrics 输出到：

```text
outputs/qwen3-4b-pd-af/qwen3_4b/offline_batch/<RUN_ID>/
├── request_metrics.csv
├── system_metrics.json
└── op_precision_metadata.csv
```

## Baseline 结果（8 个请求同时到达，每个输入 512、输出 64 个 token）

> **2026-12-04 HPP2 18 GB/s 数据迁移**：M2N IB 段改为 144 Gbps，HPP2 PCIe/weight stream/CPU overhead 改为 18 GB/s，HPP2 AllReduce 默认 die2die 266 GB/s（2128 Gbps）/ SuperLink 18 GB/s（144 Gbps）。迁移后的 stream-2 / stream-3 baseline 见下；366/23 GB/s 旧结果保留在“历史参考”中。

> **SRAM 预算口径说明（Issue #7）**：HPP2 单 Die 物理 APC DM 为 `192 MiB`（`201.33 MB`），SCALE 运行时固定保留 `22 MiB` 后可用上限为 **`170 MiB`**（`178.26 MB`），预留 **`10 MiB`**（4×80 KiB Bank0 碎片/规划余量）后有效权重+暂存+激活预算为 **`160 MiB`**（`167.77 MB`）。因此 `WEIGHT_STREAM_LAYERS=0/1` 均不可行（默认 fail fast），最小可行配置为 **`WEIGHT_STREAM_LAYERS=2`**（脚本当前默认值），`WEIGHT_STREAM_LAYERS=3` 亦可行。下方保留的 `stream-0` 数据仅为 Issue #7 修正前的历史理论对照，`stream-2` baseline 已重跑，见下；配比扫描待后续统一重跑。

> **KV 传输节点放置口径说明（Issue #10）**：`qwen3_4b_pd_af.sh` 现已改为默认消费 `kv_cache_transfer_lut.csv` 并按 `KV_PD_PLACEMENT=auto`（`P_cards + D_cards <= 8` 同节点、`> 8` 跨节点）自动选择链路：单节点（≤8 张 H200）走 **`NVLink_IntraNode`**（512 tok 实测中位数 `0.213 ms/req`），跨节点（12/16 卡等）走 **`RDMA_IB_400G_Direct`**（单链路 400 Gbps SOL，512 tok `1.510 ms/req`，差约 `+1.30 ms/req`）。对跨节点拓扑请求 `same_node` 默认 fail fast，需显式开启 `KV_ALLOW_INFEASIBLE_PLACEMENT=1` 方可做 NVLink 敏感性对照。下方保留的历史数值为 Issue #7/#10 修正前的 NVLink/stream-0 对照，新版 RDMA + `stream-2` 结果见下；历史数值仅作对照。

> **角色级 `max_tokens_in_batch` 口径说明（Issue #11）**：此前 `qwen3_4b_pd_af.sh` 使用顶层 `--vllm_v1_scheduler_config_*` 参数，但基础 `replica_scheduler_config_type` 默认为 `sarathi`，导致 `PREFILL` / `DECODE_ATTN` 实际以 `VllmV1SchedulerConfig` 默认值运行（`max_tokens_in_batch=16384`、`enable_chunked_prefill=False`、`long_prefill_token_threshold=0`、`num_blocks=106596`）。脚本现已全面切换为角色级参数 `--cluster_config_{prefill,decode_attn}_replica_scheduler_config_*`（默认 `max_tokens_in_batch=8192`、`block_size=16`、`num_blocks=4096`，`PREFILL` 开启 `enable_chunked_prefill=True` 且保持 `long_prefill_token_threshold=0` 避免 512-token prompt 被错误拆成 8 次 64-token 串行分块）。对于 8 请求 baseline（8×512 = 4,096 ≤ 8,192 tokens），全部请求仍单批完成 prefill，指标与下表完全一致；对于 32 请求 burst（32×512 = 16,384 tokens），`8192` 拆为两波 16 请求 prefill 并与 decode 重叠（TTFT 均值 `57.108 ms` / min `38.072 ms` / max `76.144 ms`，TPOT 均值 `5.615 ms`，E2E 均值 `410.870 ms`，输出 `3,232.10 tok/s`），而 `MAX_TOKENS_IN_BATCH=16384` 为单波 32 请求 prefill（TTFT `67.602 ms`，TPOT 均值 `5.917 ms`，E2E 均值 `440.400 ms`，输出 `3,088.18 tok/s`）。

### Phase 1 迁移后：18 GB/s + stream-2 baseline（2026-12-04）

数据：M2N IB 144 Gbps，HPP2 PCIe/weight stream/CPU 18 GB/s，HPP2 AllReduce die2die 266 GB/s（2128 Gbps）。
配置：`WEIGHT_STREAM_LAYERS=2`（34 层常驻 + 1 层暂存），8 请求同时到达，512/64 token。

```text
TTFT                 21.300 ms
TPOT                  2.381 ms
request E2E         171.326 ms
输出 tokens/s       2,988.46
总 tokens/s        26,896.14  （含输入和输出）
requests/s            46.69  （仿真聚合值）
DECODE_ATTN E2E      94.08 ms / 63 个后续 decode step
DECODE_FFN E2E       44.11 ms / 63 个后续 decode step
KV transfer          12.08 ms 总计（8 次传输，自动跨节点 RDMA）
M2N transfer         10.32 ms 总计（4536 次传输，144 Gbps IB 段）
```

同配置下 `WEIGHT_STREAM_LAYERS=3`：

```text
TTFT                 21.300 ms
TPOT                  2.641 ms
request E2E         187.669 ms
输出 tokens/s       2,728.21
总 tokens/s        24,553.90
DECODE_FFN E2E       60.45 ms / 63 个后续 decode step
```

stream-2 比 stream-3 少流一层，FFN residence 从 60.45 ms 降到 44.11 ms，因此默认仍取 stream-2。
FFN residence 包含权重流式 + 每层 HostBounce CPU overhead + FFN allreduce，不是纯 FFN 计算；M2N 10.32 ms 是独立的 IB 段。

### 权重流式争用与 DMA Overlap 敏感性（Issue #12）

8 请求 burst（512/64 tok，1P×TP8 + 1A×TP8 + 1F×TP16，默认 `aggregate_limited` 取 1024 Gbps / 16 rank = 64 Gbps = 8 GB/s，每卡 2 die 共享 144 Gbps PCIe = 72 Gbps）：

| 配置 | 有效每 rank 带宽 | 暂存缓冲 | 暴露 DMA/step | FFN E2E (ms) | TPOT (ms) | 输出 tok/s | 最大激活 batch (tok) |
|---|---|---|---|---|---|---|---|
| `stream-2` + `per_rank` + `none`（默认） | 144 Gbps (18 GB/s) | 1 (4.45 MiB) | 0.5188 ms | 44.11 | 2.381 | 2,988.46 | 228 |
| `stream-2` + `per_rank` + `prefetch` | 144 Gbps | 1 | 0.5106 ms (-1.6%) | 43.59 | 2.373 | 2,997.56 | 228 |
| `stream-2` + `double_buffer` | — | 2 (8.91 MiB) | — | **fail-fast**（34+2=36 层=160.31+10 > 170 MiB） | — | — | — |
| `stream-2` + `aggregate_limited` + `none` | 64 Gbps (8 GB/s) | 1 | 1.1674 ms | 84.97 | 3.030 | 2,413.01 | 228 |
| `stream-2` + `aggregate_limited` + `prefetch` | 64 Gbps | 1 | 1.1591 ms (-0.7%) | 84.45 | 3.022 | 2,418.94 | 228 |
| `stream-3` + `per_rank` + `none` | 144 Gbps | 1 | 0.7782 ms | 60.45 | 2.641 | 2,728.21 | 474 |
| `stream-3` + `per_rank` + `prefetch` | 144 Gbps | 1 | 0.7702 ms (-1.0%) | 59.95 | 2.633 | 2,735.57 | 474 |
| `stream-3` + `per_rank` + `double_buffer` | 144 Gbps | 2 (8.91 MiB) | 0.7612 ms (-2.2%) | 59.38 | 2.624 | 2,743.88 | 228 |
| `stream-3` + `aggregate_limited` + `none` | 64 Gbps | 1 | 1.7510 ms | 121.74 | 3.614 | 2,056.60 | 474 |
| `stream-3` + `aggregate_limited` + `double_buffer` | 64 Gbps | 2 | 1.7340 ms (-1.0%) | 120.67 | 3.597 | 2,065.48 | 228 |
| `stream-3` + `superlink` AR + `none` / `prefetch` / `double_buffer` | 144 Gbps | 1 / 1 / 2 | 0.778 / 0.705 / 0.622 ms | 69.48 / 64.83 / 59.63 | 2.784 / 2.710 / 2.628 | 2,603 / 2,666 / 2,740 | 474 / 474 / 228 |

2× FFN 副本对照（`aggregate_limited` 64 Gbps/rank，每 16-rank HPP2 抽屉独立主机带宽）：
- `2P×TP4 + 2A×TP4`（16 请求，`stream-3`）：1× FFN 饱和（`FFN_active=243.48 ms`，`TPOT=3.889 ms`，`3,798.57 tok/s`），扩至 2× FFN 后 `TPOT` 降至 `3.669 ms`（`-5.7%`）、吞吐升至 `4,004.46 tok/s`（`+5.4%`）。
- `2P×TP2 + 4A×TP1`（32 请求，`stream-2`）：1× FFN（`FFN_active=339.87 ms`，`TPOT=5.399 ms`，`5,052.93 tok/s`）扩至 2× FFN 后 `TPOT` 降至 `4.314 ms`（`-20.1%`）、吞吐升至 `6,078.43 tok/s`（`+20.3%`）。

### HPP2 FFN SOL 边界与 kernel gap 敏感性区间（Issue #9）

> **数据口径说明**：当前仓库中 `data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv` 的 `mlp_*` 为解析 SOL 估计（`*_median_source=estimated_sol`，非物理芯片实测；真机 profiling 与实测 `kernel_gap.csv` 仍待 HPP2 上机采集）。`default`/`roofline` 使用 `max(compute, DM)`（`estimated_sol`），`serial` 使用 `compute + DM`（`estimated_sol_serial`，batch 8 TP16 下纯 FFN 计算慢 `1.51×`）。`DECODE_FFN` 每层计 4 个 kernel（`mlp_up_proj`、`mlp_act`、`mlp_down_proj`、`mlp_tensor_parallel_allreduce`，`post_attention_layernorm` 归属 `DECODE_ATTN` 不重复计），36 层共 `144 kernels/step`。

同配置（`WEIGHT_STREAM_LAYERS=2`，8 请求 burst，512/64 token，63 步 decode）实测敏感性矩阵：

| 配置 (`HPP2_SOL_TIMING_BOUND` / `HPP2_KERNEL_GAP_US`) | FFN 计算 (us/layer) | TTFT (ms) | TPOT (ms) | Request E2E (ms) | Decode tok/s | DECODE_ATTN E2E (ms) | DECODE_FFN E2E (ms) | ΔFFN / step (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` / unset（baseline） | 0.1972 | 21.300 | 2.381 | 171.326 | 2,988.46 | 94.083 | 44.110 | +0.0000 |
| `roofline` / `0` | 0.1972 | 21.300 | 2.381 | 171.326 | 2,988.46 | 94.083 | 44.110 | +0.0000 |
| `roofline` / `1` | 0.1972 | 21.300 | 2.525 | 180.398 | 2,838.17 | 94.083 | 53.182 | +0.1440 |
| `roofline` / `2` | 0.1972 | 21.300 | 2.669 | 189.470 | 2,702.28 | 94.083 | 62.254 | +0.2880 |
| `serial` / `0` | 0.2978 | 21.300 | 2.385 | 171.554 | 2,984.49 | 94.083 | 44.338 | +0.0036 |
| `serial` / `1` | 0.2978 | 21.300 | 2.529 | 180.626 | 2,834.59 | 94.083 | 53.410 | +0.1476 |
| `serial` / `2` | 0.2978 | 21.300 | 2.673 | 189.698 | 2,699.03 | 94.083 | 62.482 | +0.2916 |

`op_precision_metadata.csv`（新增 `timing_source` / `timing_source_by_cluster` 列）与 `system_metrics.json`（新增 `timing_source_summary` / `operator_timing_sources` 及每集群 `kernel_gap` 配置）自动区分 H200 `measured` 与 HPP2 `estimated_sol` / `estimated_sol_serial`。

### 历史参考：366/23 GB/s + stream-0

> 以下数值是 2026-12-04 迁移前的旧口径，仅用于历史对照，不代表当前脚本。

默认 `ARRIVAL_PATTERN=burst` 让所有请求在时刻 0 到达，该模式下 `QPS` 不参与调度。下面两组权重策略沿用 PR #1 的 P→A NVLink 历史参考参数（3172.5 Gbit/s，启动延迟 0.0208 ms）；现行脚本默认按上述节点放置自动查 LUT（16 卡自动切 `RDMA_IB_400G_Direct`）。比较 GPU 与 GPU+LPU 时，两端应使用相同的到达序列和请求长度。

`system_metrics.json` 的 `throughput_metrics.decode_tokens_per_second` 是整轮生成的输出 token 数除以从首个请求到达到最后一个请求完成的时间。`tokens_per_second` 使用同一分母，分子同时计入输入和输出。本轮两种口径的分子分别是 512 和 4,608；画解码输出吞吐图时取前者。

```text
TTFT                 21.300 ms
TPOT                  1.661 ms
request E2E         125.926 ms
输出 tokens/s       4,065.87
总 tokens/s        36,592.79  （含输入和输出）
requests/s            63.53  （仿真聚合值）
DECODE_ATTN E2E      90.89 ms / 63 个后续 decode step
DECODE_FFN E2E        9.46 ms / 63 个后续 decode step
KV transfer           1.69 ms 总计（8 次传输）
M2N transfer          4.06 ms 总计（4536 次传输，IB 段；PCIe 段在 FFN residence 的 CPU overhead 中）
```

`DECODE_FFN E2E 9.46 ms` 是 HostBounce residence，包含每层 FFN 输入/输出的 PCIe CPU overhead，不是 FFN 计算时间。  
每步 FFN 计算相比 H200 attention 很小；对这个 4B dense 模型，AF 分离是
**attention 主导**。HPP2 FFN 集群仍有价值，但更适合作为容量/通信研究，
而不是延迟瓶颈。

全常驻 smoke（`1 request，prefill 64，decode 4`）：

```text
TTFT 8.736 ms, TPOT 1.395 ms, DECODE_ATTN E2E 4.053 ms, FFN E2E 0.064 ms
```

流式 3 层 smoke（同一 workload，33 层常驻 + 3 层流式）：

```text
TTFT 8.736 ms, TPOT 2.004 ms, DECODE_ATTN E2E 4.053 ms, FFN E2E 1.891 ms
```

流式 3 层跑 8-request baseline：

```text
TTFT              21.300 ms
TPOT               2.270 ms
request E2E      164.297 ms
输出 tokens/s   3,116.31
总 tokens/s    28,046.76  （含输入和输出）
DECODE_ATTN E2E   90.895 ms / 63 个后续 decode step
DECODE_FFN E2E    47.830 ms / 63 个后续 decode step
```

流式 3 层是一阶上界：权重流式时间被分摊到 36 层的 CPU overhead 表里，
没有模拟逐层流式加载与 FFN 计算的重叠。

## 已做的 Frontier 改动

1. **HPP2 device / node SKU 与 SRAM 预算口径**
   - `DeviceSKUType.HPP2`、`HPP2DeviceSKUConfig`（每 die 名义 `192 MiB` APC DM、SCALE 可用 `usable_memory_mb=170.0` MiB、`planning_overhead_mb=10.0` MiB，380 TFLOPS FP16）。
   - `NodeSKUType.HPP2_16RANK`，8 卡 = 16 rank。
   - `ReplicaConfig` 与 `ClusterConfig`（`decode_ffn`）支持显式覆盖 `usable_memory_mb` / `planning_overhead_mb`（均为二进制 MiB = $1024^2$ 字节，与 `total_memory_gb` 二进制 GiB 保持一致）。
   - `MemoryPlanner` 与 `qwen3_4b_pd_af.sh` 默认按 `170 MiB` 可用 + `10 MiB` overhead 执行 fail-fast 检查，并读取 `linear_op_kernel_only.csv` 中的 `sram_fit_with_10mb_overhead` / `weight_streaming_required`；TP16 下 `stream-0/1`（`160.31 MiB + 10 MiB = 170.31 MiB > 170 MiB`）被拒绝，`stream-2`（`155.86 + 10 = 165.86 MiB`，余 `4.14 MiB`）与 `stream-3`（`151.41 + 10 = 161.41 MiB`，余 `8.59 MiB`）可行。仅当用户显式放宽 `usable_memory_mb` / `planning_overhead_mb` 时允许以诊断模式运行并打印 `WARNING`。

2. **混合精度 profiling 元数据**
   - 新增可选 CSV 列 `profiling_precision_by_op`。
   - `ProfilingMetadata`、CSV 解析器和
     `QuantizationManager.register_profiling_metadata()` 现在支持按算子精度。
   - 元数据注册只覆盖文件中实际存在的算子，因此 FFN 表不会再把
     `emb`/`attn_rope`/norms 标成 FP8。
   - `op_precision_metadata.csv` 已验证：`mlp_up_proj`/`mlp_down_proj`/
     `attn_pre_proj`/`attn_post_proj` = FP8，`mlp_act`/norms/`attn_rope`/`emb`
     = BF16，全部 `data_source=profiling`（没有 2 倍 approximation）。

3. **DECODE_FFN 的 CPU overhead 与跨集群隔离**
   - CPU 表过滤与去重签名在 FFN 角色下改用 `moe_tensor_parallel_size`，
     因此 TP16 HPP2 表能被正确加载。
   - 共享模型管理器按 `(family, network_device|model|tp|csv)` 隔离 CPU
     overhead 模型，避免 `DECODE_FFN`（HPP2）的 PCIe host-bounce 与流式权重
     CPU overhead 泄露给同属 `kernel_only` family 的 `DECODE_ATTN`（H200）。
   - 运行脚本在 `WEIGHT_STREAM_LAYERS=1|2|3` 时保留 `{NETWORK_DEVICE}/{MODEL}`
     路径占位符，确保只有 `hpp2_16rank` 加载流式表。

4. **FP8 常驻权重与名义/可用双口径内存核算**
   - `ParamCounter` 和 `system_metrics.model_weight_memory` 按配置的 MLP
     权重宽度计算（FP8 为 1 byte），不再固定按 2 bytes。
   - 在 TP16 配置下，每个 HPP2 rank 的 36 层 FFN 权重共 168,099,840 字节（`160.31 MiB` / `168.10 MB`）。流式 2 层时，34 层常驻（`151.41 MiB`）+ 1 层暂存（`4.45 MiB`）合计 `155.86 MiB`（`163.43 MB`），加 `10 MiB` planning overhead 为 `165.86 MiB`（余 `4.14 MiB`）；流式 3 层时，33 层常驻（`146.95 MiB`）+ 1 层暂存（`4.45 MiB`）合计 `151.41 MiB`（`158.76 MB`），加 `10 MiB` overhead 为 `161.41 MiB`（余 `8.59 MiB`）。
   - `system_metrics.json` 的 `model_weight_memory.DECODE_FFN` 同时输出 nominal（`192 MiB`）与 usable（`170 MiB`）口径下的利用率（含 staging buffer 与 +10 MiB overhead），`memory_utilization_percent` 口径为 `resident_plus_buffer / usable`，并通过 `memory_budget`、`weight_residency` 与 `profiling_sram_contract` 完整记录核算分项。`DECODE_FFN` 初始化日志 `[ACTIVATION_MEMORY_CAPACITY]` 同步打印上述全部分项。

5. **HPP2 M2N / CPU overhead 口径**
   - M2N 统一按 **HostBounce 分段** 解释：`p2p_protocol=host_bounce`，`memory_bandwidth_gbps=144` 只计 IB 段；每层 FFN 输入/输出的 PCIe 拷贝由 HPP2 CPU-overhead 表的 `prepare_inputs_e2e` / `process_model_outputs` 按层计。
   - 两段串行，不要再用 72 Gbps 的 HostBounce 单段有效带宽，否则会重复计 PCIe。
   - 如果实测路径是 Direct RDMA，则 CPU 表应清零、M2N 用 144 Gbps；当前脚本默认按 HostBounce。

6. **PD 节点放置与 LUT 驱动 KV 传输计价（Issue #10）**
   - 新增 `frontier/kv_cache_transfer/link_profile.py` 与 `AnalyticalKVCacheTransferConfig` 放置/LUT 字段：`auto` 按 `P + D <= num_devices_per_node` 自动在 `NVLink_IntraNode` 与 `RDMA_IB_400G_Direct` 间切换（默认 `piecewise_linear`，可选 `linear_fit` 与 `extra_latency_ms`）；跨节点请求 `same_node` 默认 fail fast，显式开启 `allow_infeasible_placement_override` 放行并输出 `WARNING`。
   - `system_metrics.json` 的 `kv_cache_transfer_statistics` 与 `system_architecture_info.kv_cache_transfer_link` 输出 `link_type`、`pd_placement`、`placement_feasible`、`effective_bandwidth_gbps` 与 `topology_placement`。

7. **角色级 Replica Scheduler 生效配置、启动日志与指标记录（Issue #11）**
   - `qwen3_4b_pd_af.sh` 移除失效的顶层 `--vllm_v1_scheduler_config_*` 参数，改为显式透传 `--cluster_config_{prefill,decode_attn}_replica_scheduler_config_*`（支持 `MAX_TOKENS_IN_BATCH` / `PREFILL_MAX_TOKENS_IN_BATCH` / `DECODE_ATTN_MAX_TOKENS_IN_BATCH`、`PREFILL_ENABLE_CHUNKED_PREFILL`、`PREFILL_LONG_PREFILL_TOKEN_THRESHOLD`、`NUM_BLOCKS` 等环境变量并在启动横幅打印生效参数）。
   - 每个集群初始化 replica scheduler 时输出单行启动日志 `[EFFECTIVE_REPLICA_SCHEDULER_CONFIG]`，展示解析后的实际调度器类型与参数；`system_metrics.json` 的 `system_architecture_info.effective_replica_scheduler_configs` 同步记录运行时生效配置（含 `num_blocks=0` 时由 `MemoryPlanner` 推导出的块数）。

8. **物理 FFN 激活预算、权重流式争用/DMA overlap 与四口径利用率（Issue #12）**
   - `frontier/scheduler/utils/sram_budget.py` 新增 `estimate_ffn_activation_budget()` 替换旧的 `parameter_memory_per_device // 100` 近似：按模型维度与并行度计算每 token 峰值存活激活（Qwen3-4B TP16 为 `3×2560×2 + 3×608×2 = 19,008 B/tok`，对应 `stream-2` 最多 `228` tok、`stream-3` 最多 `474` tok），并支持 `--cluster_config_decode_ffn_replica_config_ffn_activation_bytes_per_token` / `ffn_workspace_bytes`（脚本环境变量 `FFN_ACTIVATION_BYTES_PER_TOKEN` / `FFN_WORKSPACE_BYTES`）实测覆盖与 workspace OOM fail-fast。
   - 新增 `frontier/scheduler/utils/weight_stream_model.py`：支持 `weight_stream_bandwidth_mode`（`per_rank` 默认 144 Gbps / `aggregate_limited` 按 $\min(\text{BW}_{\text{rank}}, \text{BW}_{\text{agg}}/N_{\text{active}}, \text{BW}_{\text{card}}/\min(\text{dies\_per\_card}, N_{\text{active}}))$ 限速）与 `weight_stream_overlap_mode`（`none` / `prefetch` / `double_buffer`），其中 `double_buffer` 物理预留 **2 个暂存缓冲**（TP16 下 `stream-2` 需 36 层超限 fail-fast，`stream-3` 需 35 层可行）；仅对 `prepare_inputs_e2e` 中的流式增量做缩放/重叠，不触碰 HostBounce PCIe 段。
   - `system_metrics.json` 的 `model_weight_memory.DECODE_FFN` 同时在顶层 `utilization_percent` 与 `memory_budget.utilization_percent` 输出 `resident`、`resident+buffer`、`+10 MiB overhead` 对 `nominal 192 MiB / usable 170 MiB` 的全部口径，并附带 `activation_budget`、`weight_stream_model` 与 `staging_buffer_count`；`[ACTIVATION_MEMORY_CAPACITY]` 日志同步输出激活/工作区明细。

9. **PD-AF kernel gap、HPP2 SOL 边界选择与 timing_source 溯源（Issue #9）**
   - 解除 `load_kernel_gap_ms()` 对 `pd-af-disaggregation` 的拒绝（保留 GDN / spec-decode guard），按集群角色解析 TP 与设备（`DECODE_FFN` 用 `moe_tensor_parallel_size`，其余用 `attn_tensor_parallel_size`），并在共享模型管理器中按集群隔离模型与 kernel-count 映射；`DECODE_FFN` 跳过 `post_attention_layernorm` 查询，避免与 `DECODE_ATTN` 重复计核。
   - 新增 opt-in `kernel_gap_us`（支持全局与 `decode_ffn` 等集群级覆盖）和 `sol_timing_bound`（`default` / `roofline` / `serial`，缺失列时 fail fast 且独立缓存 hash），并在 `qwen3_4b_pd_af.sh` 暴露 `HPP2_SOL_TIMING_BOUND` 与 `HPP2_KERNEL_GAP_US`（默认行为 100% 不变）。
   - `op_precision_metadata.csv` 新增 `timing_source` 与 `timing_source_by_cluster`，`system_metrics.json` 新增 `timing_source_summary` 与 `operator_timing_sources`，清晰标注 H200 `measured` 与 HPP2 `estimated_sol` / `estimated_sol_serial`（HPP2 真机实测仍待上机采集）。

## 从 LUT 拟合的 analytical 参数与 KV LUT 口径

| 路径 | 设置 |
|---|---|
| M2N HostBounce（分段） | IB 144 Gbps，0 ms latency，关闭 p2p speedup；每层 HPP2 PCIe 18 GB/s 在 CPU overhead 表 |
| KV prefill→decode_attn（同节点 ≤8 H200） | `NVLink_IntraNode`（默认查 `kv_cache_transfer_lut.csv` 分段线性插值；512 tok 中位数 `0.213 ms`，OLS 拟合 3172.5 Gbps / 0.0208 ms） |
| KV prefill→decode_attn（跨节点 >8 H200） | `RDMA_IB_400G_Direct`（默认查 `kv_cache_transfer_lut.csv`；单链路 400 Gbps SOL，0 ms α，512 tok `1.510 ms`，可用 `KV_EXTRA_LATENCY_MS` 做固定延迟敏感性） |
| HPP2 ring all-reduce | 2128 Gbps 节点内（die2die 266 GB/s；SuperLink 144 Gbps），0 latency |
| H200 clusters | 保持全局 analytical CC 设置（2984 Gbps 节点内 / 292.8 Gbps 节点间，0 latency）；未安装 H200 all-reduce 表 |

> HPP2 M2N 采用 **HostBounce 分段口径**：`analytical_m2_n_transfer_config_memory_bandwidth_gbps=144` 只计 IB 段；每层 FFN 的输入/输出 PCIe 拷贝（18 GB/s）由 HPP2 CPU-overhead 表的 `prepare_inputs_e2e` / `process_model_outputs` 按层计。两段串行，不要再叠加 72 Gbps 的 HostBounce 单段有效带宽，否则会重复计 PCIe。

## 注意事项

- HPP2 FFN 表是 **SOL 理论值**，不是实测；H200 attention/linear 表是
  2026-11-26 实测。
- 模拟器按每个 HPP2 die 严格二进制 `170 MiB` 可用 + `10 MiB` planning overhead（有效 `160 MiB` = 20 个完整 256 KiB bank，相对名义 `192 MiB` 扣除了 SCALE 运行时保留的 `22 MiB`）执行容量规划。注意上游 `linear_op_kernel_only.csv` 中的 `rank_fp8_weight_mb=168.100` 为十进制 MB（$10^6$ B），而 `sram_headroom_mb=1.900` 混用了十进制权重与 `170`，实际二进制权重为 `160.31 MiB`；在严格二进制 `170 MiB / 10 MiB` 下 `stream-0/1` 不可行、`stream-2/3` 可行。最终能否部署仍需核对激活和工作区的实际峰值。
- H200 CPU overhead 表没有安装；H200 host 项按 0 计并打 warning。
  HPP2 CPU overhead 已使用。
- `moe_grouped_gemm`/`moe_*` 的 warning 来自共享默认 MoE 路径；
  Qwen3-4B 是 dense，不会执行这些算子。
- Attention/MTP 常驻内存仍按 2 bytes 近似；只有 MLP 项跟随 FP8。
  H200 容量不受这个影响。
- `uv pip install -e ".[test]"` 会安装仿真器依赖：
  `numpy`、`pandas`、`scikit-learn`、`scipy`、`plotly`、`fasteners>=0.19`、
  `ddsketch`、`pyyaml` 和 `pytest`。
