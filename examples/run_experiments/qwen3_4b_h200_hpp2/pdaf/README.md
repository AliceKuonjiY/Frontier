# 16 卡整机预测与 DA↔DF 带宽实验

在 Frontier 引擎基线 `a1afa39` 上，Prefill（P）和 Decode Attention（DA）各用 4 张 H200，各运行 2 个 TP2 副本。下面两个方案都使用 16 张物理卡，比较的是同一批请求交给不同 Decode FFN（DF）部署后的整机吞吐。

| DF 方案 | FFN 并行方式 | 权重和通信 |
|---|---|---|
| 8 张 H200 | 2 个 TP4 副本 | 权重常驻；跨节点直连 RDMA |
| 8 张双 die HPP2 | 1 个 TP16 副本 | 2 层权重流式加载；跨节点链路与 HPP2 端点激活搬运均计时 |

每轮用实测请求的相对到达时间和长度，两臂各自运行 Frontier 的调度器。H200 的 DF 计时读取随数据包提供的 TP 分片实测表。HPP2 的 DF 计算使用固定提交的 SOL 估算表，HPP2 组内归约采用 266 GB/s 的解析 ring，`cpu_overheads_kernel_only_stream2.csv` 计入端点搬运与两层串行权重加载。H200 角色按该提交默认的可选 CPU 表路径取值。上游该路径缺 Qwen3-4B 的对应表，这部分开销取零。

每轮原生 `system_metrics.json` 的 `timing_source_summary.by_cluster` 列出各角色使用的算子计时来源、SOL 选项和 kernel gap 配置。B16 第 1 轮中，两种部署的 H200 算子都标为 `measured`；异构部署的 `DECODE_FFN` 中，`mlp_up_proj`、`mlp_act`、`mlp_down_proj` 均标为 `estimated_sol`。两种部署三个角色均使用 `sol_timing_bound=default`，本例的 PD-AF 角色配置均为 `kernel_gap.enabled=false`。这里的 `measured` 说明算子计时输入的来源，表中整机吞吐仍是预测值。

## 运行

在仓库根目录使用已安装 Frontier 仿真依赖的 Python 执行。把 `lab-data` 替换为自己的数据路径，输出使用新目录。首次运行会从算子表训练预测器，`--workers` 可调整随机森林训练进程数。

```sh
python examples/run_experiments/qwen3_4b_h200_hpp2/pdaf/run.py pair --data lab-data --output runs/pair
python examples/run_experiments/qwen3_4b_h200_hpp2/pdaf/run.py sweep --data lab-data --output runs/sweep
```

- `pair` 默认在每方向 18 GB/s、固定延迟为零的链路上运行 B16、B32、B64 各五对。加 `--run-id PD-B32-R01` 可复跑一对。`rounds.csv` 记录每臂每轮的结果，`matched_rounds.csv` 按轮配对，`grouped.csv` 在每档分别取两臂的五轮中位数，再算相对增幅。
- `sweep` 独立运行同一条 `PD-B32-R01` 轨迹，两臂各测 9、18、36 GB/s。`link_sweep.csv` 中 `gain_both_links_at_rate_pct` 比较同带宽两臂，`gain_vs_h200_at_18GBps_pct` 将全 H200 一臂固定在 18 GB/s。每个数来自一条轨迹。

## 怎样核对

配置构造见 [config.py](config.py)，它调用仓库的 [PD-AF 示例](../../run_pdaf_experiments.py)，覆盖请求轨迹、部署与测量表。每轮的 `command.json` 记录传给 `frontier.main` 的实际参数。

[metrics.py](metrics.py) 检查原生请求与传输账本，核对到达、每请求 64 个输出、P→DA 交接及 DA→DF 和 DF→DA 双向耗时。整批 tokens/s 以实际输出 token 总数除以从首请求到达到末请求完成的时间。此处的 PD-AF 在 Prefill 交接登记首 token，剩余 63 个输出经过 DA/DF。B32-R01 的逐层分项另写入 `smoke_ffn_components.csv`（pair 模式）。
