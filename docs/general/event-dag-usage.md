# Event DAG 使用说明

`frontier.analysis.event_dag` 记录一次 **sequential** Frontier 仿真的因果事件图，并在只改变事件时长时做快速重放，不重新跑调度。

适用：全局/单类/单边 duration 变化、KV/M2N 传输延迟、批量 what-if。

不适用：会改变 batching、admission、preemption、事件生成顺序或 PD-AF overlap 顺序的改动。

更短的概念介绍见 [event-dag.md](event-dag.md)。

---

## 1. 原理与边界

### 重放公式

```text
根节点:   t'(v) = t(v)
其他节点: t'(v) = max over 入边 (u -> v) [ t'(u) + d'(u, v) ]

d'(u, v) = d(u, v) * scale + add_ms / 1000
```

根节点和初始队列事件保持原时间；duration 变化沿边向下游传播。

### 边类型

| 类型 | 含义 | 是否应用 duration override |
|---|---|---|
| `causal` | 事件处理时生成子事件 | 是 |
| `resource` | 同一执行作用域内的顺序约束 | 否 |
| `anchor` | PD-AF 尾部补调度等合成依赖 | 否 |

### 完成、顺序与截断

- `request_completion_events`：请求 -> 真正应用完成状态的事件 id，覆盖 vLLM DP sync 延迟应用输出的情况。
- `dispatch_order`：实际事件处理顺序，用于精确发现换序（不按纳秒取整）。
- `unhandled_event_ids`：入队但未处理的事件，不计入 replay 结束时间和顺序。
- `resource_order_conflict`：忽略 resource 边后的因果顺序与原资源顺序冲突；诊断保留 causal 和 anchor，只移除 resource。
- `truncation_invalid`：重放后的停止点与录制时的 `time_limit` 停止点不同。
- 录制确实因 time limit 停止时，第一个超过上限的事件仍会被执行并保留；只有停止点变化才判定失效。
- `baseline_valid`：是否真正执行了 baseline 自检；`--no-validate-baseline` 时为 false。

### 什么时候必须跑完整仿真

- `order_changed=true` 且影响关键路径；
- `resource_order_conflict=true`；
- `truncation_invalid=true`；
- 完成时间或结束时间误差大；
- 事件类型计数不一致；
- batching / admission / preemption / AF overlap 顺序改变。

---

## 2. 快速开始

```bash
cd Frontier
export PYTHONPATH=$PWD
```

`plotly` 只有输出 Pareto HTML 时需要；Qwen harness 可用 `--no-html` 跳过。

### Qwen3-4B / HPP2 PD-AF

```bash
# 冒烟：采样 + sweep
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --no-compress \
  --output-dir /tmp/qwen_dag

# 复用 DAG 快速 sweep
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --reuse-graph \
  --no-compress \
  --cases-file /tmp/my_cases.json \
  --output-dir /tmp/qwen_dag

# 与完整仿真对比
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --reuse-graph \
  --no-compress \
  --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --output-dir /tmp/qwen_dag \
  --fail-on-reference-mismatch
```

### 通用 CLI

```bash
# 采样：-- 后面原样传 frontier.main 参数
python -m frontier.analysis.event_dag record \
  --graph /tmp/run_dag.json -- \
  --simulation_mode offline --sys_arch co-location ...

# 重放
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.1' \
  --out /tmp/replay.json

# 批量扫描
python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --csv /tmp/sweep.csv \
  --html /tmp/sweep.html
```

---

## 3. 命令

### 3.1 record：采样 DAG

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/run_dag.json \
  [--no-resource-edges] \
  [--fingerprint VALUE] \
  -- <frontier.main 参数>
```

| 参数 | 说明 |
|---|---|
| `--graph` | 输出 EventDAG JSON |
| `--no-resource-edges` | 只记录 causal 边 |
| `--fingerprint` | 写入 `metadata.simulation_fingerprint`，Qwen harness 复用校验用 |

注意：

- 只支持 sequential 仿真；
- 默认记录 resource 边；
- 会调用 `set_seeds(config.seed)`，与 `frontier.main` 一致；
- 会在 `finalize()` 记录 `dispatch_order`、`unhandled_event_ids`、`request_completion_events` 和 `time_limit`（如果有）；
- `metadata.time_limit_reached` 表示录制是否确实因 time limit 停止。

DAG 主要字段：

| 字段 | 说明 |
|---|---|
| `nodes` / `edges` / `roots` | 事件、边、初始事件 |
| `request_arrivals` / `request_completions` | 请求到达/完成时间 |
| `request_completion_events` | 完成事件映射 |
| `unhandled_event_ids` | 未处理事件 |
| `dispatch_order` | 实际处理顺序 |
| `metadata` | 仿真时间、time limit、指纹等 |

一个精简例子：

```json
{
  "schema_version": 1,
  "nodes": [{"id": 1, "type": "GlobalScheduleEvent", "time": 0.0,
             "details": {}, "target": "MONOLITHIC", "order": 0}],
  "edges": [{"parent": 1, "child": 2, "delay": 0.1, "kind": "causal"}],
  "roots": [1],
  "request_arrivals": {"0": 0.0},
  "request_completions": {"0": 1.2},
  "request_completion_events": {"0": 14},
  "unhandled_event_ids": [],
  "dispatch_order": [1, 2]
}
```

### 3.2 compress / expand

```bash
python -m frontier.analysis.event_dag compress \
  --graph /tmp/run_dag.json \
  --out /tmp/run_dag_motifs.json \
  --motif-size 18 \
  --min-occurrences 4

python -m frontier.analysis.event_dag expand \
  --graph /tmp/run_dag_motifs.json \
  --out /tmp/run_dag_expanded.json
```

- 压缩把重复窗口折叠成 motif 模板 + 实例 + loose 节点/边；
- 展开在浮点容差内无损；
- 压缩图可以直接 replay/sweep，不需要先展开；
- `EventDAG.load()` 自动识别压缩文件。

Qwen 81.8k 节点 / 127k 边、`motif-size=18` 实测：

```text
纯压缩    约 1.4s
压缩 CLI  约 3.6s（含加载、保存、统计）
```

压缩 CLI 打印轻量结构统计和实际文件大小；需要精确 JSON 字节数时用 Python API 的 `compression_stats()`（会展开并序列化，较慢）。

### 3.3 replay：duration-only 重放

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  [override] \
  [--out /tmp/replay.json] \
  [--no-validate-baseline]
```

Override：

| 参数 | 示例 | 作用 |
|---|---|---|
| `--scale-all` | `1.05` | 缩放所有 causal 边 |
| `--add-all-ms` | `0.1` | 所有 causal 边加延迟 |
| `--scale-parent` | `ReplicaStageScheduleEvent=1.1` | 按父事件类型缩放 |
| `--add-parent-ms` | `ReplicaStageScheduleEvent=0.1` | 按父事件类型加延迟 |
| `--scale-edge` | `A->B=1.1` | 按边缩放 |
| `--add-edge-ms` | `A->B=0.1` | 按边加延迟 |

优先级：

```text
edge > parent type > global
```

常用例子：

```bash
# 全局 +5%
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json --scale-all 1.05

# M2N +0.1ms
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.1'

# KV +0.1ms
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'KVCacheTransferStartEvent->KVCacheTransferEndEvent=0.1'
```

结果字段：

| 字段 | 说明 |
|---|---|
| `event_times` | 所有事件时间 |
| `request_completions` / `request_e2e` | 请求完成 / E2E |
| `simulation_end_time` | 已处理事件最大时间（有 time limit 时截断） |
| `order_changed` / `first_order_change` | 完整顺序变化 |
| `resource_order_conflict` / `first_resource_order_change` | 资源边掩盖换序 |
| `truncation_invalid` / `truncation_reason` | 停止点是否偏离录制 time limit |
| `baseline_valid` | 是否执行并通过 baseline 自检 |

注意：

- 默认先做 baseline 精确自检；
- `--no-validate-baseline` 只跳过自检，输出 `baseline_valid=false`；
- 负的 causal 边延迟会直接报错；
- `--add-all-ms` 可能对有多个子节点的事件重复计数，优先用 edge override。

### 3.4 compare：与完整仿真对比

先录制 baseline 和 reference：

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/baseline.json -- <原始参数>

python -m frontier.analysis.event_dag record \
  --graph /tmp/reference.json -- <修改后的参数>
```

再比较：

```bash
python -m frontier.analysis.event_dag compare \
  --graph /tmp/baseline.json \
  --reference /tmp/reference.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.7916666667' \
  --out /tmp/comparison.json
```

关键字段：

| 字段 | 说明 |
|---|---|
| `structure_equal` | 节点、类型、边是否完全一致 |
| `event_id_aligned` | id + 类型 + replica/lane/layer/请求身份是否对齐 |
| `event_alignment` | `event_id` 或 `request_level` |
| `event_type_counts_equal` | 事件类型计数是否一致 |
| `event_type_mismatch_count` / `event_identity_mismatch_count` | 类型/身份不一致数 |
| `max_event_time_error_ms` | 逐事件误差；仅语义对齐时有值 |
| `event_time_error_by_id_ms` | 不对齐时的原始 id 误差，仅调试 |
| `max_request_completion_error_ms` | 完成时间最大误差；无交集时为 null |
| `common_request_count` | 双方共同请求数 |
| `common_completed_request_count` | 双方都完成的请求数 |
| `replay_completed_request_count` | replay 完成的请求数 |
| `request_ids_missing_in_reference` / `request_ids_extra_in_reference` | 请求集合差异 |
| `request_completion_status_mismatch_count` | replay 与 reference 完成状态不一致的请求数 |
| `simulation_end_error_ms` | 结束时间误差 |
| `replay_resource_order_conflict` / `replay_truncation_invalid` | replay 警告 |

解读：

- **id 对齐 + 结构一致 + 误差小**：最强验证。
- **id 不对齐 + 类型计数一致 + 完成/结束误差小**：PD-AF 常见，按请求级结果判断。
- **类型计数不一致 / 完成或结束误差大 / resource/truncation 警告**：用完整仿真。

### 3.5 sweep：批量扫描

```json
{
  "cases": [
    {"name": "baseline", "scale_all": 1.0},
    {"name": "m2n_100us", "add_edge_ms": {
      "M2NTransferStartEvent->M2NTransferEndEvent": 0.1
    }},
    {"name": "kv_100us", "add_edge_ms": {
      "KVCacheTransferStartEvent->KVCacheTransferEndEvent": 0.1
    }},
    {"name": "compute_5pct", "scale_parent": {
      "ReplicaStageScheduleEvent": 1.05
    }}
  ]
}
```

```bash
python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --out /tmp/sweep_results.json \
  --csv /tmp/sweep_results.csv \
  --html /tmp/sweep_pareto.html
```

CSV 列：

```text
name,status,simulation_end_time,mean_request_e2e,max_request_e2e,
order_changed,resource_order_conflict,truncation_invalid,truncation_reason,
unmatched_overrides,error
```

- baseline 自检只做一次；
- 单个 case 失败不影响其他 case；
- 全部成功返回 0，否则返回 1；
- Pareto 图只让 `order_changed=false`、`resource_order_conflict=false`、
  `truncation_invalid=false` 且 `unmatched_overrides` 为空的 case 参与前沿；
  其余用叉号标出；
- 显式 override 没有匹配任何 causal 边时会写入 `unmatched_overrides`，
  该 case 不应作为结果使用。

---

## 4. Qwen3-4B / HPP2 集成

脚本：`examples/run_experiments/event_dag_sweep.py`。

说明：[README_RERUN.md](../../examples/run_experiments/README_RERUN.md) 第 8.5 节。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--case` | `p4d4_tp2` | Qwen case |
| `--output-dir` | 时间戳目录 | 输出目录 |
| `--num-requests` | 实验默认 128 | 覆盖请求数 |
| `--training-threads` | 1 | predictor 训练线程 |
| `--motif-size` / `--min-occurrences` | 18 / 4 | 压缩参数 |
| `--cases-file` | 默认 cases | 自定义 sweep |
| `--reuse-graph` | 关 | 复用 DAG |
| `--no-compress` | 关 | 不压缩 |
| `--dummy` / `--dummy-execution-time-ms` | 关 / 1.0 | dummy predictor |
| `--validate-reference` | 关 | 重跑完整仿真做对照 |
| `--reference-cases` | 自动 | 指定验证 case |
| `--reuse-reference` | 关 | 复用 reference DAG |
| `--reference-tolerance-ms` | 1e-3 | 通过/失败容差 |
| `--fail-on-reference-mismatch` | 关 | 超差返回非零 |
| `--no-html` | 关 | 跳过 Pareto HTML |
| `--dry-run` | 关 | 只打印命令 |

### 默认 sweep cases

| 名称 | Override |
|---|---|
| `baseline` | `scale_all=1.0` |
| `m2n_latency_plus_20us` | M2N 边 +0.020ms |
| `m2n_latency_plus_100us` | M2N 边 +0.100ms |
| `kv_latency_plus_100us` | KV 边 +0.100ms |
| `compute_plus_5pct` | `ReplicaStageScheduleEvent` 出边 ×1.05 |
| `compute_plus_10pct` | `ReplicaStageScheduleEvent` 出边 ×1.10 |
| `all_duration_plus_5pct` | `scale_all=1.05` |

### 输出目录

```text
outputs/event_dag_sweep/<run>/
├── event_dag.json
├── event_dag_motifs.json      # --no-compress 时不生成
├── sweep_results.json
├── sweep_results.csv
├── sweep_pareto.html          # --no-html 时不生成
├── simulation/
├── predictor_cache/
└── reference/<case>/          # --validate-reference 时
    ├── event_dag.json
    ├── record.log
    └── simulation/
```

### 推荐流程

```bash
# A. dummy 2 请求冒烟
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 --dummy --num-requests 2 --no-compress \
  --output-dir /tmp/qwen_dag

# B. 复用 DAG 快速 sweep
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 --dummy --num-requests 2 \
  --reuse-graph --no-compress --cases-file /tmp/my_cases.json \
  --output-dir /tmp/qwen_dag

# C. reference 验证
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 --dummy --num-requests 2 \
  --reuse-graph --no-compress --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --output-dir /tmp/qwen_dag --fail-on-reference-mismatch

# D. 正式 128 请求（真实 predictor）
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 --output-dir outputs/event_dag_sweep/p4d4_tp2
```

### reference 映射

- M2N：`M2NTransferStartEvent->M2NTransferEndEvent` 的 `add_edge_ms`
  → `--analytical_m2_n_transfer_config_network_latency_ms`
  - 从当前 `frontier_args` 读取基线值；
  - 要求 `--m2n_transfer_config_type analytical`；
  - 默认关闭 p2p optimization，配置增量与边延迟 1:1；启用时 ×1.2。
- KV：`KVCacheTransferStartEvent->KVCacheTransferEndEvent` 的 `add_edge_ms`
  → `--analytical_kv_cache_transfer_config_network_latency_ms`
  - 从当前命令读取基线值；
  - 要求 `--kv_cache_transfer_config_type analytical`。
- `compute_*` / `all_duration_*` 默认跳过，需在 case 中显式提供：

```json
{
  "name": "my_case",
  "scale_all": 1.05,
  "reference_args": ["--some_frontier_flag", "value"]
}
```

`reference_args` 支持多值参数，例如
`["--cudagraph_capture_sizes", "8", "16"]`；布尔开关会自动移除相反的
`--flag` / `--no-flag` 形式。

### reference 判定

参考 `reference_validation.csv`：

```text
name,status,within_tolerance,structure_equal,event_id_aligned,
event_alignment,event_type_counts_equal,event_type_mismatch_count,
event_identity_mismatch_count,node_count_delta,edge_count_delta,
max_event_time_error_ms,max_event_time_error_event_id,
max_request_completion_error_ms,max_request_completion_error_request_id,
common_request_count,common_completed_request_count,baseline_request_count,
reference_request_count,baseline_completed_request_count,
reference_completed_request_count,replay_completed_request_count,
request_completion_status_mismatch_count,
requests_missing_in_reference_count,requests_extra_in_reference_count,
simulation_end_error_ms,order_changed,replay_resource_order_conflict,
replay_truncation_invalid,replay_truncation_reason,reference_graph,error
```

`within_tolerance` 要求：

1. 事件类型计数一致；
2. 如果 `event_id_aligned=true`，逐事件误差在容差内；
3. 请求集合和完成状态完整一致：

   ```text
   baseline_request_count == reference_request_count
   == baseline_completed_request_count
   == reference_completed_request_count
   == replay_completed_request_count
   == common_completed_request_count > 0
   ```

4. 没有缺失/额外请求，没有完成状态不一致；
5. 完成时间、结束时间误差在容差内；
6. `replay_resource_order_conflict=false`；
7. `replay_truncation_invalid=false`。

### 复用指纹

`--reuse-graph` / `--reuse-reference` 会校验 `metadata.simulation_fingerprint`：

- 包含 Frontier 参数；
- reference 还包含 `reference_args`；
- 包含源码状态（commit / dirty diff / untracked hash）；
- 包含 `REQUIRED_DATA` 中 profiling 输入的内容哈希；
- 指纹不一致或旧 DAG 没有指纹时自动重新录制。

### event id 重排

PD-AF 中即使事件类型/数量一致，event id 也可能重排。此时：

```text
event_id_aligned=false
event_type_counts_equal=true
max_event_time_error_ms=null
max_request_completion_error_ms≈0
simulation_end_error_ms≈0
```

按请求级结果判断；不要使用 `event_time_error_by_id_ms`。同类事件如果 replica/lane/layer/请求身份不同，也会判为未对齐。

### dry-run

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 --dummy --num-requests 2 --no-compress \
  --validate-reference --reference-cases m2n_latency_plus_100us --dry-run
```

---

## 5. Python API

```python
from frontier.analysis.event_dag import (
    DurationOverrides,
    EventDAG,
    compare_replay_to_reference,
    compress_event_dag,
    record_simulation,
    replay_event_dag,
    simulation_fingerprint,
    sweep_event_dag,
)

dag = record_simulation(config, metadata={"case": "my_case"})
dag.save("/tmp/run_dag.json")

result = replay_event_dag(
    dag,
    DurationOverrides(
        add_edge_ms={
            ("M2NTransferStartEvent", "M2NTransferEndEvent"): 0.1,
        },
    ),
)
print(result.request_e2e, result.order_changed)

compressed = compress_event_dag(dag, motif_size=18, min_occurrences=4)
compressed.save("/tmp/run_dag_motifs.json")
compressed_result = compressed.replay(
    DurationOverrides(scale_all=1.05)
)

comparison = compare_replay_to_reference(
    dag,
    result,
    reference_dag,
)

rows = sweep_event_dag(
    compressed,
    [
        {"name": "scale", "scale_all": 1.05},
        {"name": "m2n", "add_edge_ms": {
            "M2NTransferStartEvent->M2NTransferEndEvent": 0.1,
        }},
    ],
)
```

其他常用 API：

- `EventDAG.load()`：自动展开压缩文件；
- `CompressedEventDAG.load()`：加载压缩图；
- `compressed.summary_stats()`：轻量结构统计；
- `compressed.compression_stats()`：精确 JSON 字节统计（会展开，较慢）；
- `summarize_sweep_results` / `write_sweep_csv` / `write_sweep_pareto_html`；
- `pareto_frontier` / `pareto_eligible_rows`；
- `simulation_fingerprint(frontier_args)`。

---

## 6. 性能与限制

### 性能

Qwen3-4B/HPP2 PD-AF、2 请求、81,800 事件、126,981 边：

| 操作 | 耗时 |
|---|---:|
| 完整 DAG 加载 | 约 1.05s |
| 压缩 DAG 加载 | 约 0.27s |
| 纯压缩 | 约 1.4s |
| 压缩 CLI | 约 3.6s |
| 单 case replay（已加载） | 约 0.60s |
| 带 baseline 自检 | 约 0.74s |
| 7 case sweep 端到端 | 约 7s |
| 命令行单次 replay | 约 2.64s |
| 完整仿真（2 请求 dummy） | 约 17–22s |

复杂度：

```text
拓扑排序 + 最长路传播 + 完成提取：O(V + E)
顺序检查：O(V log V)
```

粗略 scaling：约 `7.3µs/事件`。

### 限制

- 只支持 sequential 仿真；
- 只支持 duration-only，不重新调度；
- resource/anchor 边不能覆盖所有运行时依赖；
- 大图压缩、加载和 replay 仍受内存限制；
- reference 验证会重跑完整仿真，不是快速路径；
- 真实 predictor 首次运行可能需要训练/加载 cache；
- `--add-all-ms` 可能重复计数，优先用 edge/parent override。

### 常见问题

| 问题 | 处理 |
|---|---|
| `baseline replay mismatch` | DAG 缺少依赖或文件被改；重新 record，不要随意跳过自检 |
| `cycle` | DAG 损坏；重新 record |
| `order_changed=true` | 用 compare/reference 验证；必要时完整仿真 |
| `resource_order_conflict=true` | 资源边掩盖换序；完整仿真复核 |
| `unmatched_overrides` 非空 | override 目标事件/边不存在；检查拼写或 DAG 拓扑 |
| `truncation_invalid=true` | replay 停止点偏离录制 time limit；完整仿真复核 |
| `event_type_counts_equal=false` | replay 拓扑不成立；完整仿真 |
| `max_event_time_error_ms=null` | event id 未对齐；看请求级误差 |
| `baseline_valid=false` | 使用了 `--no-validate-baseline`，不是自检失败 |
| 缺少 plotly | 用 `--no-html` 或安装 plotly |
| 压缩慢 | 当前已优化；更大图用 `--no-compress` |
| case 名冲突 | harness 会拒绝重复名或 sanitize 后冲突的名称 |
| 复用旧图 | 指纹不一致会自动重录；旧 DAG 没有指纹也会重录 |

---

## 7. 推荐流程

```text
新 override 类型：
  record baseline -> replay -> compare/reference -> 再用于 sweep

日常 what-if：
  复用 DAG -> sweep -> CSV/Pareto -> 对关键 case 做 reference 验证

Qwen 实验：
  dummy 2 请求冒烟 -> 1-2 个 case reference 验证 -> 正式 128 请求

生产决策：
  保存 DAG、sweep JSON/CSV、reference validation 报告和 git commit
```
