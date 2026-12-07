# Event DAG 采样与 duration-only 重放

`frontier.analysis.event_dag` 会记录一次 **sequential** Frontier 仿真的因果事件图（DAG），并在只改变事件时长的场景下做快速重放，不需要重新跑调度器。

## 适用场景

- 全局计算时长缩放，例如 `scale_all=1.05`；
- KV cache 传输延迟变化；
- PD-AF 的 M2N 传输延迟变化；
- 某一种事件类型的出边时长整体缩放；
- 某一对事件之间的边延迟增加或缩放；
- 一次采样后，批量比较几十组 duration 方案。

## 不适用场景

DAG replay **不会重新调度**。如果时长变化导致以下任一情况，保存的 DAG 就不再有效，必须重新跑完整仿真：

- 请求到达、完成或重试的先后关系改变；
- batch 组成、admission、preemption 改变；
- 调度队列中的事件顺序改变；
- PD-AF 的 A/F overlap 执行顺序改变；
- 某个事件不再产生，或产生了新的分支事件。

## 文档导航

| 文档                                     | 内容                                                                        |
| ---------------------------------------- | --------------------------------------------------------------------------- |
| 本文                                     | 功能概览、核心概念、命令速查、推荐流程                                      |
| [event-dag-usage.md](event-dag-usage.md) | 详细使用说明：完整参数、JSON 格式、Qwen3-4B/HPP2 集成、误差验证、性能与排错 |

## 30 秒快速开始

### Qwen3-4B / HPP2 PD-AF

```bash
# 1. 采样一次，并做默认 duration sweep
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --no-compress \
  --output-dir outputs/event_dag_sweep/p4d4_tp2

# 2. 复用已有 DAG，只跑新的 case
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --reuse-graph \
  --no-compress \
  --cases-file my_cases.json \
  --output-dir outputs/event_dag_sweep/p4d4_tp2

# 3. 与完整仿真对比，输出误差报告
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --reuse-graph \
  --no-compress \
  --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --output-dir outputs/event_dag_sweep/p4d4_tp2
```

### 通用 CLI

```bash
# 采样：把平时运行 frontier.main 的参数原样放在 -- 后面
python -m frontier.analysis.event_dag record \
  --graph /tmp/run_dag.json -- \
  --simulation_mode offline \
  --sys_arch co-location \
  ...

# 重放：给某类边加 0.1ms
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.1' \
  --out /tmp/replay.json

# 批量扫描
python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --out /tmp/sweep_results.json \
  --csv /tmp/sweep_results.csv \
  --html /tmp/sweep_pareto.html
```

## 核心概念

### 事件节点

每个事件记录为：

```text
id       事件 id
type     事件类名，例如 M2NTransferStartEvent
time     事件发生时间
target   目标 cluster
details  事件细节，例如 request_ids、batch_ids、replica、stage
order    事件记录顺序
```

### 因果边与资源边

**因果边（causal）**：事件处理时返回的新事件。

```text
parent = 当前事件
child  = 新事件
delay  = child.time - parent.time
```

**资源边（resource）**：同一执行作用域内连续发生的两个事件，延迟固定为 0。

```text
scope = (cluster, replica, lane, stage, layer)
edge  = previous -> current, delay = 0
```

资源边用于编码调度队列中的先后关系。否则，一个事件被延迟后，后面的同资源事件可能在重放中“穿过”它。

记录时默认会加资源边；`record --no-resource-edges` 可以只记录因果边。

### 重放公式

DAG replay 本质上是在 DAG 上做一次最长路 / max-plus 动态规划：

```text
根节点:   t'(v) = t(v)
其他节点: t'(v) = max over 所有入边 (u -> v) [ t'(u) + d'(u, v) ]

d'(u, v) = d(u, v) * scale(u, v) + add_ms(u, v) / 1000
```

根节点时间固定，表示请求到达和外部注入事件不变。时长变化只沿边向下游传播。

### 模体压缩

重复出现的连续事件子图可以折叠成 motif 模板：

```bash
python -m frontier.analysis.event_dag compress \
  --graph /tmp/run_dag.json \
  --out /tmp/run_dag_motifs.json \
  --motif-size 18 \
  --min-occurrences 4
```

压缩图可以直接 replay 和 sweep，不需要先展开。`EventDAG.load()` 也会自动识别压缩文件并展开。

### 事件顺序变化

重放会检查事件时间排序是否变化：

```text
order_changed = true
first_order_change = (原节点, 新节点)
```

这只是警告，不是重新调度。它表示原来的事件处理顺序可能已经失效。

replay 还会单独检查资源边是否掩盖了换序：如果忽略资源边后的因果就绪顺序
与原顺序不同，`resource_order_conflict=true`，`order_changed` 也会变为 true。

## 命令速查

| 命令       | 作用                                        |
| ---------- | ------------------------------------------- |
| `record`   | 运行一次 sequential 仿真并保存事件 DAG      |
| `compress` | 将重复子图压缩成 motif 模板                 |
| `expand`   | 将压缩 DAG 展开成完整 DAG                   |
| `replay`   | 在 DAG 上重算事件时间                       |
| `compare`  | 将 replay 结果与完整仿真 reference DAG 对比 |
| `sweep`    | 对同一个 DAG 批量重放多个 duration case     |

所有命令都从仓库根目录运行，并建议设置：

```bash
export PYTHONPATH=$PWD
```

## 推荐工作流

### 单次 what-if

```text
record 一次
  -> replay 一个 override
  -> 看 order_changed 和 completion / E2E
```

### 批量方案比较

```text
record 一次
  -> sweep 多个 case
  -> 输出 JSON / CSV / Pareto HTML
```

### 精度验证

```text
record baseline
  -> 用修改后的真实参数再 record 一次 reference
  -> compare 或 Qwen harness --validate-reference
```

### 生产实验

```text
固定 case 矩阵
  -> 每个 case record 一次
  -> 复用 DAG 做多组 duration sweep
  -> 对关键 case 做 reference 验证
```

## 性能参考

以下数据来自 Qwen3-4B/HPP2 PD-AF、2 请求、dummy predictor 的实测 DAG：

- 81,800 个事件；
- 126,981 条边；
- 完整 DAG JSON 约 56.7MB；
- 压缩 DAG JSON 约 20.3MB。

| 操作                              |      耗时 |
| --------------------------------- | --------: |
| DAG replay 单 case（已加载）      |  约 0.60s |
| 带 baseline 自检                  |  约 0.74s |
| 压缩 DAG replay 单 case（已加载） |  约 0.66s |
| 命令行单次 replay，全量 DAG       |  约 2.64s |
| 命令行单次 replay，压缩 DAG       |  约 1.24s |
| 纯压缩，81.8k 节点                |  约 1.4s |
| 压缩 CLI（含加载/保存）           |  约 3.6s |
| 7 case sweep，端到端              |     约 7s |
| 一次完整仿真（2 请求 dummy）      | 约 17–22s |

详细性能数据和 scaling 说明见 [event-dag-usage.md](event-dag-usage.md)。

## 重要限制

- 只支持 sequential 仿真；parallel cluster processing 会被拒绝。
- 只支持 duration-only 变化，不重新调度。
- 资源顺序如果没有被因果边编码，replay 可能不准确；PD-AF 这类 overlap 场景尤其需要 reference 验证。
- `--add-all-ms` 会给每条边都加延迟，对有多个子节点的事件可能重复计数；优先使用 parent 或 edge override。
- 压缩已改为邻接表扫描，81.8k 节点约 1.4s；更大的图或只想 sweep 时仍可使用 `--no-compress`。
- `--validate-reference` 会重跑完整仿真，每个 case 约几十秒到几分钟，不是快速路径。
- 任何用于决策的结果，都建议先用 `compare` 或 `--validate-reference` 确认误差。
