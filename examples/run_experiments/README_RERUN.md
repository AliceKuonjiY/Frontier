# Qwen3-4B PD-AF 一键复跑说明

这个目录里有一键实验脚本，改完 `Frontier` 模拟器后不需要手工拼几十条命令。

## 0. 参数说明

| 参数                        | 默认值                 | 作用                          | 注意                                             |
| --------------------------- | ---------------------- | ----------------------------- | ------------------------------------------------ |
| --profile {smoke,core,full} | core                   | 选择实验集                    | full 不含 poisson_long；当前矩阵没有 experimental |
| --stage STAGE               | 无                     | 只跑指定 stage，可重复        | 指定后忽略 profile 的 stage 过滤                 |
| --name NAME                 | 无                     | 只跑指定实验名，可重复        | 显式点名时忽略 profile/tier，任何 tier 都能跑    |
| --suite {calibration8}      | 无                     | 跑 8 卡回归校准集             | 优先于 --stage 和 --profile                      |
| --include-experimental      | 关闭                   | 加入 tier=experimental 的配置 | 当前矩阵没有 experimental 点，保留给后续 PP>1 等 |
| --output-dir PATH           | outputs/runs/<时间戳>_<commit> | 指定输出目录                  | 相对路径按 outputs/runs 解析；复用同一目录即断点续跑 |
| --workers N                 | 3                      | 并行仿真进程数                | 8 GB 内存建议不超过 3                            |
| --training-threads N        | 1                      | 每个仿真 GridSearchCV 的 n_jobs | 冷缓存首跑建议 1；不要与 workers 一起放大         |
| --timeout N                 | 7200                   | 单次仿真超时秒数              | 0 表示不限制；冷缓存首跑建议加大                  |
| --force                     | 关闭                   | 强制重跑选中配置              | 保留其他 stage 的结果；详见第 5 节               |
| --capacity-requests N       | 2000                   | online_capacity 每种子请求数  | 正式评估默认 2000；冒烟验证可传 64/200           |
| --steady-window-warmup F    | 0.15                   | 稳态窗口起始 warmup 裁切比例  | 避免冷启动影响稳态指标                           |
| --steady-window-drain F     | 0.15                   | 稳态窗口尾部 drain 裁切比例   | 避免尾部排空拖偏稳态指标                         |
| --steady-window-start-ms T  | 无                     | 显式稳态窗口起点（ms）        | 设置后覆盖 warmup 比例                           |
| --steady-window-end-ms T    | 无                     | 显式稳态窗口终点（ms）        | 设置后覆盖 drain 比例                            |
| --list                      | -                      | 只列出选中的配置              | 不跑仿真                                         |
| --dry-run                   | -                      | 预检并打印配置和第一条命令    | 不创建输出目录、不跑仿真                         |
| -h/--help                   | -                      | 帮助                          |                                                  |

> 冷缓存首跑会在进程内训练预测器，可能超过单次超时。用同一 `--output-dir`
> 重跑会复用 `predictor_cache/`；必要时使用 `--timeout 0`（不限制）。

## 1. 最快用法

```bash
# 从工作区根目录：
cd Frontier/examples/run_experiments
# 或者，如果已经在 Frontier 仓库根目录：
# cd examples/run_experiments
./run_experiments.sh
```

默认跑 `core` 实验集（23 个配置），全部固定为 **8 张 H200（P+D 合计）+
8 张 HPP2（1 个 FFN replica，TP16 ranks）**，请求固定为 **Poisson QPS 250、
128 请求、seed 42**：

- 13 个 H200 并行策略点：P/D 切分 + TP/DP 组合
- 2 个 AF2/AF4 对照点（仅 `full` profile）
- 5 个 M2N 通信敏感性点：HostBounce、144/100/50 Gbps、0/20/50 µs
- 3 个 DECODE_FFN AllReduce 点：SuperLink 144 Gbps、固定延迟 0/5/20 µs
- 2 个 HPP2 流式策略点：stream2 vs stream3

每个配置写到独立目录：

```text
Frontier/outputs/runs/<YYYYmmdd_HHMMSS>_<commit>/
├── manifest.json          # 最近一次运行；完整历史在 manifests/<run_id>.json
├── commands.txt           # 最近一次运行的命令模板
├── sweep_results.csv      # 追加式历史：每次成功尝试一行；可断点续跑
├── current_results.csv    # 每个配置只保留当前源码+指纹匹配的最新行
├── online_capacity_summary.csv  # 多种子稳态窗口与 95% t-CI 汇总（含 online_capacity 时生成）
├── summary.md             # 自动生成的汇总表（含 PD-AF vs 纯 H200 对比与多种子 CI）
├── figures/               # 可选：generate_report_plots.py 生成的 PNG/SVG 图表
├── manifests/<run_id>.json
├── summaries/<run_id>.md
├── commands/<run_id>.txt
├── attempts/<name>_<attempt>/   # 每次尝试独占；run.log / command.txt
├── predictor_cache/            # 跨重跑复用的预测模型缓存
├── withdrawn/                  # 待重跑时撤下的旧发布副本
└── outputs/qwen3_4b/offline_batch/<name>/  # 校验成功后才发布
    ├── system_metrics.json
    ├── request_metrics.csv
    └── config.json
```

## 2. 常用命令

```bash
# 默认 core：8 卡并行策略 + M2N/AllReduce 通信敏感性 + HPP2 流式
./run_experiments.sh

# 全量（额外包含 AF2/AF4 对照，不含 400 请求长跑）
./run_experiments.sh --profile full --workers 3

# 只重跑并行策略
./run_experiments.sh --stage parallelism --workers 3

# 只跑一个配置
./run_experiments.sh --name p4d4_tp2

# M2N 带宽/延迟/协议敏感性
./run_experiments.sh --stage comm_m2n --workers 3

# DECODE_FFN SuperLink AllReduce 固定延迟敏感性
./run_experiments.sh --stage comm_allreduce --workers 3

# HPP2 stream2 vs stream3
./run_experiments.sh --stage hpp2_memory --workers 3

# 400 请求 × 3 种子快速长跑（显式指定 stage）
./run_experiments.sh --stage poisson_long --workers 2

# 纯 H200 Co-location 端到端基线（8 卡 TP1/TP2/TP4/TP8 + batch_cap + 16 卡对照）
./run_experiments.sh --stage h200_colocated --workers 3

# 同一目录联合运行 8 卡 PD-AF + 纯 H200 Co-location，自动生成端到端对比表
./run_experiments.sh --stage parallelism --stage h200_colocated --output-dir pdaf_vs_h200 --workers 3

# 多种子在线容量与固定稳态窗口分析（4 拓扑 × 5 种子 × 2000 请求，含 95% CI 与排队斜率检测）
./run_experiments.sh --stage online_capacity --output-dir online_cap --workers 2

# 快速冒烟版多种子在线容量（自定义每种子请求数 + 显式稳态窗口）
./run_experiments.sh --stage online_capacity --capacity-requests 200 --output-dir online_cap_smoke --workers 2

# 8 卡回归校准集
./run_experiments.sh --suite calibration8 --workers 3

# 基于运行结果目录一键生成 Linux 出版级图表（零硬编码路径，无头 Agg + DejaVu Sans）
python examples/run_experiments/generate_report_plots.py --run-dir outputs/runs/pdaf_vs_h200

# 只看配置，不跑
./run_experiments.sh --list

# 只打印将执行的命令，不创建目录
./run_experiments.sh --dry-run
```

## 3. profile / stage / suite 的区别

| 名称                     | 内容                                             | 大约配置数 |
| ------------------------ | ------------------------------------------------ | ---------: |
| `--profile smoke`        | 3 个并行策略 + 2 个 M2N 对照                     |          5 |
| `--profile core`（默认） | 并行策略 + M2N + AllReduce + HPP2 流式           |         23 |
| `--profile full`         | core + AF2/AF4 对照                              |         25 |
| `--suite calibration8`   | 8 卡固定回归矩阵                                 |          8 |
| `--stage h200_colocated` | 纯 H200 Co-location 基线（8 卡 + batch_cap + 16 卡） |          9 |
| `--stage online_capacity`| 多种子在线容量（4 拓扑 × 5 种子 × 默认 2000 请求） |         20 |
| `--stage poisson_long`   | 400 请求 × 3 种子（不在任何 profile 里默认跑）   |          3 |

`--stage` 会覆盖 profile 的 stage 过滤；`--name` 再在结果里做交集。  
例如 `--stage parallelism --name p4d4_tp2` 只跑一个并行策略点。

### 并行策略矩阵

所有点都保持 H200 总数 8，HPP2 固定 1 个 FFN replica（TP16 ranks = 8 卡）。
`TP` 是每个 replica 的 tensor parallel；`replica` 是数据并行副本数。

| 配置                 | P        | D        | 说明                         |
| -------------------- | -------- | -------- | ---------------------------- |
| `p1d7_tp1`           | 1×TP1    | 7×TP1    | decode 侧 7 个 replica       |
| `p2d6_tp1`           | 2×TP1    | 6×TP1    | 偏 decode                    |
| `p2d6_tp2`           | 1×TP2    | 3×TP2    | 偏 decode + TP2              |
| `p3d5_tp1`           | 3×TP1    | 5×TP1    | 略偏 decode                  |
| `p4d4_tp1`           | 4×TP1    | 4×TP1    | 均衡，DP 优先                |
| `p4d4_tp2`           | 2×TP2    | 2×TP2    | 均衡，基准                   |
| `p4d4_tp4`           | 1×TP4    | 1×TP4    | 均衡，TP 优先                |
| `p4d4_ptp4_dtp2`     | 1×TP4    | 2×TP2    | P TP4 + D 2×TP2              |
| `p4d4_ptp2_dtp4`     | 2×TP2    | 1×TP4    | P 2×TP2 + D TP4              |
| `p5d3_tp1`           | 5×TP1    | 3×TP1    | 偏 prefill                   |
| `p6d2_tp1`           | 6×TP1    | 2×TP1    | 更偏 prefill                 |
| `p6d2_tp2`           | 3×TP2    | 1×TP2    | 偏 prefill + TP2             |
| `p7d1_tp1`           | 7×TP1    | 1×TP1    | prefill 侧 7 个 replica      |

AF2/AF4 只在 `p4d4_tp2` 上做 full profile 对照；当前 issue #6 下不是加速项。
PP>1 未纳入默认矩阵，因为 PD-AF 仍要求 `decode_attn num_pipeline_stages=1`。

## 4. 修改模拟器后怎么复跑

脚本直接使用当前工作树：

```text
cwd      = Frontier
PYTHONPATH = Frontier
python   = Frontier/.venv/bin/python
```

因此只要改的是 `Frontier/frontier/...`，不需要 `pip install`，也不需要提交。
每次运行的 `manifest.json` 会记录：

```json
{
  "git": {
    "head": "...",
    "short_head": "...",
    "branch": "qwen3-4b-pd-af-simulator",
    "dirty": true,
    "status_porcelain": " M frontier/..."
  }
}
```

如果工作树是 dirty，报告里可以直接写“基于 `<commit>` + 未提交修改”。

批量运行期间请不要继续修改模拟器代码：每个用例启动前和结束后都会重新校验
源码指纹；如果发现变化，该结果会被拒绝并保持“待重跑”状态，不会混入
`current_results.csv`。

源码/环境指纹仍写入 manifest 和 CSV，用于审计；但同一输出目录的续跑不再因
指纹变化而自动重跑已完成用例。

预测模型缓存优先使用输出目录下的 `predictor_cache/`；如果其中还没有模型，
会回退到仓库级共享缓存 `Frontier/cache/`，避免新输出目录再次从头训练。
同一缓存不再按源码指纹拆分。若修改了预测器训练逻辑或 profiling 数据，需要
手动删除 `predictor_cache/` / `Frontier/cache/` 中的模型以重新训练。

## 5. 断点续跑

默认每次运行都会新建 `outputs/runs/<时间戳>_<commit>/`，不会复用旧结果。  
`--output-dir` 的相对路径按 `Frontier/outputs/runs/` 解析。  
如果中途 Ctrl-C 或某台机器重启，用同一个目录续跑：

```bash
./run_experiments.sh --output-dir 20261128_101500_9e4fa41
```

`sweep_results.csv` 是追加式历史，每次成功尝试都保留一行。续跑规则已简化为：

- 同一个 `--output-dir` 内，只要配置名已有成功记录、核心负载/配置参数（`num_req`/`qps`/`seed`/`sys_arch`/`config_fingerprint`）匹配；
- 且 `attempts/` 指标完整、可恢复发布目录；
- 就直接复用；若仅修改了 `--steady-window-*`，会直接基于已发布的 `request_metrics.csv` 重算稳态窗口指标而不重跑仿真。若修改了 `--capacity-requests` 等参数，旧结果不会误复用而会自动重跑。

`summary.md` 只使用通过发布校验的已完成行。缺少指标文件或无法恢复发布的
记录会标记为不可复用并重跑；“数据来源”表仍保留源码/环境指纹用于审计。

每次尝试启动前会写 `pending/<name>.json`，成功后才删除。中断或失败留下的
pending 标记会让下次续跑自动重试，并在汇总里标成“待重跑”，不会把旧行当新结果。
同时固定发布路径 `outputs/.../<name>` 会撤到 `withdrawn/`，避免报告读到上一次结果；
历史指标仍在 `attempts/` 中。

重跑成功会向 `sweep_results.csv` 追加一条新尝试记录；失败不会删除或覆盖旧历史行。
是否复用由 `pending` 和指纹决定，`current_results.csv` 始终只取最新匹配行。

要强制重跑选中的配置（同一目录内其他 stage 的结果会保留）：

```bash
./run_experiments.sh --output-dir 20261128_101500_9e4fa41 --force
```

## 6. 8 卡校准集对比

`Frontier/tests/performance/qwen3_4b_pdaf/` 里有一份固定的 8-case 校准集，
全部是 8 H200 + 8 HPP2、Poisson QPS 250、128 请求。先跑 before/after：

```bash
./run_experiments.sh --suite calibration8 --output-dir calib_before
# 修改模拟器后
./run_experiments.sh --suite calibration8 --output-dir calib_after
```

然后发布对比：

```bash
cd <path-to-Frontier>
.venv/bin/python -m tests.performance.qwen3_4b_pdaf.compare \
  outputs/runs/calib_before/current_results.csv \
  outputs/runs/calib_after/current_results.csv \
  /tmp/pdaf_compare
```

`compare.py` 会检查 8 个 case 是否齐全、请求数是否完整、P/D 拓扑与
P/D TP/AF/流式/QPS/seed 是否匹配，以及 M2N / DECODE_FFN AllReduce 带宽
是否一致，并在全部通过后原子发布对比表。注意它要求：

- `total_requests` 和 `completed_requests` 都来自 `system_metrics.json`；
- `prefill_util` 用 `NA` 或 `[0,1]` 小数；
- 两侧都必须带 `m2n_bw_gbps`、`cc_intra_node_bandwidth_gbps`、
  `cc_network_bandwidth_gbps`，且 profile 完全一致；
- 所有 case 固定 128 请求，不再使用 400 请求点。

`current_results.csv` 只导出与本次源码、环境和配置指纹匹配的最新结果，可直接
用于 `compare.py`；`sweep_results.csv` 按尝试追加、保留历史行用于审计。缺测的
利用率会写 `NA`。
只有 `simulation_metadata.total_requests` 和 `completed_requests` 都等于配置
请求数时，该行才会写入成功结果；退出码为 0 但请求未跑完会记为失败。
`ttft_statistics` / `tpot_statistics` / `request_e2e_time_statistics` /
`throughput_metrics` 出现 `error` 或缺少必需数值键时同样记为失败，不会写成 0；
可选分位数缺测写 `NaN`。

`request_metrics.csv` 的请求级耗时列在当前模拟器中是毫秒；导出时用 TTFT 做同量
校验，若检测到旧文件仍是秒（prefill 比 TTFT 小约 1000 倍），会统一换算并记录
`request_time_scale=1000`。

按 Ctrl-C 会取消排队任务、终止在跑子进程，按已写入的结果收尾，并以退出码
`130` 返回；CSV 使用同目录临时文件原子替换，零结果时也会留下表头。

## 7. 环境准备

脚本会按以下顺序找 Python：

1. `PYTHON_BIN`：显式指定，必须是可执行命令/文件且依赖完整；失败直接退出，
   不会回退到其他解释器。
2. `Frontier/.venv/bin/python`
3. 系统 `python3`

`PYTHON_BIN` 支持 PATH 中的命令名（如 `PYTHON_BIN=python3.11`）。
脚本不再探测仓库父目录或共享 `/tmp` 下的 `.venv`；临时虚拟环境请通过
`PYTHON_BIN=/path/to/python` 显式指定。

Shell 探测和 Python 预检使用同一组运行时依赖：
`ddsketch / fasteners / numpy / pandas / plotly / pyyaml / scikit-learn / scipy / tqdm`。
缺少任意一项会在预检阶段直接报错。

推荐在 Linux 下使用 `uv` 或 Conda 基于仓库根 `pyproject.toml` 创建环境：

```bash
cd <path-to-Frontier>
# 方式 A：uv
uv venv .venv
uv pip install --python .venv/bin/python -e ".[test]"
# 如需运行 generate_report_plots.py 生成图表，再安装 matplotlib：
uv pip install --python .venv/bin/python matplotlib

# 方式 B：Conda
conda env create -f environment.yml
conda activate frontier
python -m pip install -e ".[test]" matplotlib
```

使用自定义 Conda / 虚拟环境复跑时，显式传 `PYTHON_BIN` 即可：

```bash
PYTHON_BIN=/path/to/conda/envs/frontier/bin/python \
  ./examples/run_experiments/run_experiments.sh --stage h200_colocated
```

### Linux 一键端到端复现流程（PD-AF + 纯 H200 + 多种子容量 + 出图）

```bash
cd <path-to-Frontier>
export PYTHONPATH="$PWD"

# 1. 同一输出目录内运行 8 卡 PD-AF + 纯 H200 Co-location 端到端基线
PYTHON_BIN="$PWD/.venv/bin/python" ./examples/run_experiments/run_experiments.sh \
  --stage parallelism --stage h200_colocated --output-dir linux_repro_e2e --workers 3

# 2. 运行通信敏感性与 HPP2 流式策略（追加到同一目录）
PYTHON_BIN="$PWD/.venv/bin/python" ./examples/run_experiments/run_experiments.sh \
  --stage comm_m2n --stage comm_allreduce --stage hpp2_memory --output-dir linux_repro_e2e --workers 3

# 3. 运行 5 种子 × 2000 请求稳态在线容量评估（自动导出 online_capacity_summary.csv）
PYTHON_BIN="$PWD/.venv/bin/python" ./examples/run_experiments/run_experiments.sh \
  --stage online_capacity --output-dir linux_repro_e2e --workers 2

# 4. 生成全部 Linux 出版级图表（无头 Agg + DejaVu Sans）
"$PWD/.venv/bin/python" examples/run_experiments/generate_report_plots.py \
  --run-dir outputs/runs/linux_repro_e2e --format png
```

如果依赖缺失，脚本会在预检阶段直接报错，不会跑一半才失败。

## 8. 口径与已知限制

- **固定硬件（默认矩阵）**：默认 `core`/`full`/`calibration8` 均为 8 张 H200（P+D 合计）+ 8 张 HPP2（1 个 FFN replica，TP16 ranks）；显式 `--stage h200_colocated` 额外提供 8 卡与 16 卡纯 H200 co-location 端到端基线。
- **固定请求（默认短跑）**：默认 `core`/`full`/`calibration8`/`h200_colocated` 为 Poisson QPS 250、128 请求、seed 42；`poisson_long` 为 400 请求 × 3 种子；`--stage online_capacity` 为 2000 请求 × 5 种子（可用 `--capacity-requests` 覆盖）。不同到达模式与请求数的结果不可直接混比。
- **AF2/AF4**：当前仍受 issue #6 影响。`core` 不含 AF 点，`full` 只保留
  `p4d4_tp2_af2/af4` 作为对照；AF4 的 attention 按微批串行执行，净收益为负。
- **并行策略**：H200 侧变化 P/D 切分和 P/D 的 TP vs replica；HPP2 FFN 的
  TP16 由 160 MiB SRAM 预算决定，不是可自由缩小的维度。
- **M2N**：`p2p_protocol=host_bounce`，144 Gbps 只计 IB 段；
  每层 PCIe 段由 HPP2 CPU-overhead 表计。不要再叠加 HostBounce
  单段有效带宽，否则会重复计 PCIe。
- **AllReduce**：`comm_allreduce` 只改 DECODE_FFN（HPP2 TP16）的
  all-reduce，attention/prefill 保持基线。当前只保留 `SuperLink`
  144 Gbps（18 GB/s）表，扫描固定延迟 0/5/20 µs。
- **KV**：8 张 H200 的 P+D 不超过单节点，KV 固定按 NVLink 3172.5 Gbps 计；
  跨节点 KV 不在本矩阵内。
- **HPP2 SRAM**：按 170 MiB 可用 + 10 MiB planning overhead 规划；
  stream0/1 不可行，stream2/3 可行。`mem_stream3` 只用于比较 FFN residence。
- **纯 H200 Co-location 基线（`--stage h200_colocated`）**：使用完全相同的
  Frontier 模拟器、Qwen3-4B (512/64) Poisson QPS 250 / 128 请求 / seed 42 负载
  及 NVLink 2984 Gbps analytical CC；配置 `decode_cuda_graph_mode=none` 以保证
  100% 使用 H200 `CUDA_EVENT` 表（`linear_op.csv` + `attention.csv`，覆盖 TP 1/2/4/8），
  零 CE/KO 混用。因当前 H200 `attention.csv` 未包含 true-mixed 样本，默认采用
  `vllm` 调度器（纯 prefill / 纯 decode 批且严格执行 `batch_size_cap` 8/16/32/128）。
- **多种子在线容量（`--stage online_capacity`）**：默认 4 个代表拓扑
  （`p4d4_tp2`、`p4d4_tp1`、`p2d6_tp1`、`h200_coloc_4x_tp2`）× 5 种子
  （`1..5`）× 2000 请求。`capacity_analysis.py` 直接基于 `request_metrics.csv`
  还原每请求到达/完成时刻，裁剪 warmup/drain（或按显式固定时间窗）后统计窗口内
  TTFT/TPOT/E2E（mean/P50/P90/P99）、完成速率/名义 QPS 比值、峰值在途数、
  在途请求数线性斜率（检测非稳态队列堆积）、排空时长，并导出 95% Student-t CI
  及成对显著性检验至 `online_capacity_summary.csv` 与 `summary.md`。
- **关键指标口径加固**：
  - `prefill_e2e_mean_ms` 同时覆盖 PD-AF 与 co-location，绝不在 TTFT>0 时静默输出 0；
  - `prefill_util` / `decode_attn_util` / `decode_ffn_util` / `colocated_util` 缺测时写 `NA`（CSV）/`NaN`，绝不写假 0；
  - `effective_prefill_max_tokens` / `effective_decode_attn_max_tokens` / `effective_colocated_max_tokens` 按 `resolve_replica_scheduler_config()` 语义与 `system_metrics.json` 解析（默认回退 16384），避免 `config.json` 中为 `null` 时丢失有效值；
  - PD-AF 命令已移除无生效的顶层 `--vllm_v1_scheduler_config_*` 死参数，仅保留各集群真实生效的 `--cluster_config_*_replica_scheduler_config_*` 参数；co-location 则按所选调度器传递对应的 `--<scheduler>_scheduler_config_*` 参数。
- **HPP2 FFN 表**：是 SOL 估算，不是实测；绝对 FFN 时间不可信（issue #9）。
- **利用率**：当 `system_metrics.json` 未输出 `cluster_utilization`（如未记录内存时序）时，CSV 写 `NA`，绝不写假 0；若存在则按 `[0,1]` 比例提取。

## 9. 新增实验

实验矩阵在 `run_pdaf_experiments.py` 的 `build_all_configs()` 里。  
新增一个点只要加一条 `_add(...)`，并给它一个唯一的 `name`、`stage` 和
`tier`。默认请求参数已经是 Poisson QPS 250 / 128 请求：

```python
_add(
    cfgs,
    "p4d4_tp2_m2n_200g",
    "comm_m2n",
    (2, 2),
    (2, 2),
    m2n_bw_gbps=200.0,
    m2n_protocol="host_bounce",
    tier="core",
    note="M2N 200 Gbps 对照",
)
```

- `tier="core"`：默认 `core` 会跑；
- `tier="full"`：只有 `--profile full` 或显式 `--name/--stage` 会跑；
- `tier="baseline"`：纯 H200 co-location 基线，只有 `--stage h200_colocated` 或显式 `--name` 会跑；
- `tier="capacity"`：多种子稳态在线容量，只有 `--stage online_capacity` 或显式 `--name` 会跑；
- `tier="experimental"`：只有 `--include-experimental` 或显式 `--name` 会跑；
- `tier="long"`：只有 `--stage poisson_long` 或显式 `--name` 会跑。

改完先跑：

```bash
./run_experiments.sh --list
./run_experiments.sh --dry-run
```

确认配置数和命令无误后再正式跑。

## 10. 结果怎么写进报告

`summary.md` 已经按 stage 分好表，包含：

- 8 卡并行策略：P/D 拓扑、P/D TP、AF、TTFT/TPOT/E2E、输出 tok/s；
- M2N 协议/带宽/延迟对比；
- DECODE_FFN AllReduce SuperLink 固定延迟对比；
- HPP2 stream2/stream3 的 FFN residence 对比；
- 400 请求 × 3 种子的长跑统计；
- 关键对照表。

写新报告时建议：

1. 先引用 `manifest.json` 的 commit/dirty 状态；
2. 用 `summary.md` 的数字，不要手工抄旧报告；
3. 明确所有点都是 8 H200 + 8 HPP2、Poisson QPS 250 / 128 请求；
4. 并行策略排名同时给出“P/D 切分”和“TP vs replica”两个维度；
5. 通信敏感性只比较同一拓扑（默认 `p4d4_tp2`）下的 M2N / AllReduce 变化；
6. 在线容量引用 `--stage online_capacity` 导出的 `online_capacity_summary.csv`（5 种子 × 2000 请求稳态窗口 + 95% CI + 排队斜率判据），不引用 128 请求短跑；
7. 保留 issue #6/#9 的限制说明，不要把 HPP2 SOL 估算当实测，并在图表与文字中明确标注纯 H200 Co-location 的零 CE/KO 混用口径。

## 11. 目录与可复现产物

- `outputs/runs/`：本脚本的正式输出目录，每次运行独立，带 `manifest.json`、`current_results.csv`、`online_capacity_summary.csv`、`summary.md` 与可选 `figures/`。
- `examples/run_experiments/` 与 `tests/performance/qwen3_4b_pdaf/` 全部使用相对路径与 CLI 参数，不含任何特定机器或非 POSIX 路径，可在任意 Linux 环境直接复跑与出图。
