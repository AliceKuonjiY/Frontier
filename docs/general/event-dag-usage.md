# Event DAG 详细使用说明

本文是 `frontier.analysis.event_dag` 的完整使用手册，覆盖：

- Event DAG 的采样、压缩、展开、重放和批量扫描；
- `compare` 与 `--validate-reference` 的误差验证；
- Qwen3-4B / HPP2 PD-AF 实验脚本集成；
- JSON 格式、Python API、性能数据和常见问题。

概览和最短路径见 [event-dag.md](event-dag.md)。

---

## 目录

1. [适用范围与工作原理](#1-适用范围与工作原理)
2. [环境准备](#2-环境准备)
3. [快速开始](#3-快速开始)
4. [record：采样事件 DAG](#4-record采样事件-dag)
5. [compress / expand：模体压缩与展开](#5-compress--expand模体压缩与展开)
6. [replay：duration-only 重放](#6-replayduration-only-重放)
7. [compare：与完整仿真对比](#7-compare与完整仿真对比)
8. [sweep：批量扫描](#8-sweep批量扫描)
9. [Qwen3-4B / HPP2 集成](#9-qwen3-4b--hpp2-集成)
10. [reference 验证](#10-reference-验证)
11. [Python API](#11-python-api)
12. [JSON 与 CSV 格式](#12-json-与-csv-格式)
13. [性能与复杂度](#13-性能与复杂度)
14. [限制与正确性边界](#14-限制与正确性边界)
15. [常见问题与排错](#15-常见问题与排错)
16. [推荐工作流](#16-推荐工作流)
17. [术语表](#17-术语表)

---

## 1. 适用范围与工作原理

### 1.1 它解决什么问题

正常跑一次 Frontier 仿真需要：

- 维护事件优先队列；
- 执行 `handle_event()`；
- 做 batch、admission、preemption、路由等调度决策；
- 查询 execution time predictor；
- 生成新事件并继续调度。

如果只是想知道“某个 duration 改一点，端到端时间会变多少”，每次都重跑完整仿真很慢。

Event DAG 的思路是：

1. 先完整跑一次 sequential 仿真，记录所有事件及其依赖关系；
2. 之后只改边上的时长，在保存好的 DAG 上重新计算事件时间；
3. 用一次拓扑排序 + 最长路传播代替整个事件循环。

### 1.2 重放公式

对 DAG 中每个节点：

```text
根节点:   t'(v) = t(v)
其他节点: t'(v) = max over 所有入边 (u -> v) [ t'(u) + d'(u, v) ]

d'(u, v) = d(u, v) * scale(u, v) + add_ms(u, v) / 1000
```

其中：

- `t(v)` 是采样时保存的事件时间；
- `d(u,v)` 是采样时保存的边延迟；
- `scale` 和 `add_ms` 来自本次 replay 的 override；
- 根节点保持原时间，表示请求到达和外部事件不变。

这等价于在 DAG 上做最长路动态规划。每个节点只依赖它的父节点，因此一次拓扑序遍历即可。

### 1.3 什么时候有效

有效条件：

- DAG 拓扑不变；
- 事件先后顺序不变；
- 资源占用顺序不变；
- 变化只体现为已有边的延迟变化；
- 请求到达过程不变。

如果时长变化导致 batching、admission、preemption、事件生成顺序或 PD-AF overlap 顺序改变，就必须重新跑完整仿真。

### 1.4 主要能力

| 能力       | 命令 / API                                 | 说明                               |
| ---------- | ------------------------------------------ | ---------------------------------- |
| 采样       | `record` / `record_simulation`             | 运行一次 sequential 仿真，保存 DAG |
| 压缩       | `compress` / `compress_event_dag`          | 重复子图折叠成 motif 模板          |
| 展开       | `expand` / `EventDAG.load`                 | 压缩图恢复成完整 DAG               |
| 重放       | `replay` / `replay_event_dag`              | 只改 duration，重算事件时间        |
| 压缩图重放 | `replay_compressed_event_dag`              | 不展开完整 DAG                     |
| 对比       | `compare` / `compare_replay_to_reference`  | 与完整仿真 reference 比较误差      |
| 批量扫描   | `sweep` / `sweep_event_dag`                | 一个 DAG 跑多个 duration case      |
| Qwen 集成  | `examples.run_experiments.event_dag_sweep` | 固定 Qwen3-4B/HPP2 矩阵            |

---

## 2. 环境准备

### 2.1 基本环境

从仓库根目录运行：

```bash
cd Frontier
export PYTHONPATH=$PWD
```

依赖：

- Python 3.10+；
- `plotly`：只有输出 Pareto HTML 时需要；
- `pytest`：运行测试时需要；
- 完整仿真所需的 profiling 数据和 predictor cache：只有 `record` 时需要，replay 不需要。

### 2.2 是否需要 GPU

不需要。DAG replay 是纯 CPU 的图计算，不调用 GPU，也不查询 execution time predictor。

### 2.3 是否需要 predictor cache

- `record`：需要，和正常仿真一样；
- `replay` / `sweep`：不需要；
- `--validate-reference`：需要，因为会重跑完整仿真。

如果只是做结构冒烟，可以用 `--dummy` 跳过 predictor 训练和查询。

### 2.4 磁盘和内存

以 Qwen3-4B/HPP2 PD-AF、2 请求为例：

```text
完整 DAG JSON   约 56.7MB
压缩 DAG JSON   约 20.3MB
```

128 请求的完整 DAG 会大很多，建议：

- 使用压缩格式保存；
- 只保留需要的 reference DAG；
- 定期清理 `outputs/event_dag_sweep/` 下的历史目录。

---

## 3. 快速开始

### 3.1 Qwen3-4B / HPP2 一键流程

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --no-compress \
  --output-dir /tmp/qwen_dag_sweep
```

输出：

```text
/tmp/qwen_dag_sweep/
├── event_dag.json
├── sweep_results.json
├── sweep_results.csv
└── sweep_pareto.html
```

### 3.2 复用已采样 DAG

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --reuse-graph \
  --no-compress \
  --cases-file /tmp/my_cases.json \
  --output-dir /tmp/qwen_dag_sweep
```

### 3.3 通用 CLI

```bash
# 1. 采样
python -m frontier.analysis.event_dag record \
  --graph /tmp/run_dag.json -- \
  --simulation_mode offline \
  --sys_arch co-location \
  ...

# 2. 单次重放
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --scale-all 1.05 \
  --out /tmp/replay.json

# 3. 批量扫描
python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --csv /tmp/sweep_results.csv \
  --html /tmp/sweep_pareto.html
```

---

## 4. record：采样事件 DAG

### 4.1 命令格式

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/run_dag.json \
  [--no-resource-edges] \
  -- <frontier.main 的完整参数>
```

说明：

- `--graph`：输出 DAG JSON 路径；
- `--no-resource-edges`：只记录因果边，不记录资源边；
- `--` 后面的参数原样传给 Frontier，和平时运行 `python -m frontier.main` 的参数一致；
- 只支持 sequential 仿真；parallel cluster processing 会报错。

### 4.2 参数表

| 参数                  | 必填 | 说明                               |
| --------------------- | ---- | ---------------------------------- |
| `--graph PATH`        | 是   | 输出 EventDAG JSON                 |
| `--no-resource-edges` | 否   | 禁用资源边，只保留因果边           |
| `--fingerprint VALUE` | 否   | 写入复用指纹；Qwen harness 使用    |
| `--`                  | 建议 | 分隔 recorder 参数和 Frontier 参数 |

### 4.3 如何得到 Frontier 参数

最可靠的方式是从现有实验脚本复制：

```bash
# 查看脚本里实际执行的 frontier.main 参数
sed -n '1,220p' examples/architecture/co-location/offline/dense_model_basic.sh
```

然后把 `python -m frontier.main` 后面的参数原样放到 `record --graph ... --` 后面。

例如一个最小 co-location dummy 配置：

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/coloc_dag.json -- \
  --simulation_mode offline \
  --sys_arch co-location \
  --cc_backend_config_type analytical \
  --cluster_config_num_replicas 1 \
  --replica_config_device a800 \
  --replica_config_model_name meta-llama/Llama-2-7b-hf \
  --replica_config_attn_tensor_parallel_size 1 \
  --replica_config_num_pipeline_stages 1 \
  --replica_scheduler_config_type vllm_v1 \
  --no-vllm_v1_scheduler_config_enable_chunked_prefill \
  --vllm_v1_scheduler_config_max_tokens_in_batch 1024 \
  --vllm_v1_scheduler_config_long_prefill_token_threshold 0 \
  --vllm_v1_scheduler_config_block_size 16 \
  --vllm_v1_scheduler_config_num_blocks 128 \
  --request_generator_config_type synthetic \
  --synthetic_request_generator_config_num_requests 2 \
  --length_generator_config_type fixed \
  --fixed_request_length_generator_config_prefill_tokens 16 \
  --fixed_request_length_generator_config_decode_tokens 2 \
  --interval_generator_config_type poisson \
  --poisson_request_interval_generator_config_qps 1.0 \
  --random_forrest_execution_time_predictor_config_enable_dummy_mode \
  --random_forrest_execution_time_predictor_config_dummy_execution_time_ms 1.0 \
  --metrics_config_output_dir /tmp/coloc_metrics \
  --metrics_config_run_id dag_coloc \
  --no-metrics_config_write_metrics \
  --no-metrics_config_store_request_metrics \
  --no-metrics_config_store_plots \
  --no-metrics_config_enable_chrome_trace \
  --no-metrics_config_write_json_trace \
  --no-metrics_config_store_utilization_metrics \
  --no-enable_cluster_event_logging \
  --log_level ERROR
```

### 4.4 输出结构

`EventDAG.to_dict()` 产生：

```json
{
  "schema_version": 1,
  "metadata": {
    "event_count": 15,
    "edge_count": 17,
    "simulation_time": 1.2,
    "sys_arch": "co-location",
    "simulation_mode": "offline"
  },
  "nodes": [
    {
      "id": 1,
      "type": "GlobalScheduleEvent",
      "time": 0.0,
      "target": "MONOLITHIC",
      "details": {},
      "order": 0
    }
  ],
  "edges": [
    {
      "parent": 1,
      "child": 2,
      "delay": 0.1,
      "kind": "causal"
    }
  ],
  "roots": [1],
  "request_arrivals": {"0": 0.0},
  "request_completions": {"0": 1.2},
  "request_completion_events": {"0": 14},
  "unhandled_event_ids": [],
  "dispatch_order": [1, 2, 3, 4]
}
```

字段说明：

| 字段                        | 说明                                         |
| --------------------------- | -------------------------------------------- |
| `schema_version`            | DAG 格式版本，当前为 1                       |
| `metadata`                  | 仿真元数据                                   |
| `nodes`                     | 事件节点                                     |
| `edges`                     | 因果边和资源边                               |
| `roots`                     | 初始事件 id                                  |
| `request_arrivals`          | 每个请求的到达时间                           |
| `request_completions`       | 每个请求的完成时间；未完成可能为 `null`      |
| `request_completion_events` | 请求 -> 实际应用完成状态的事件 id            |
| `unhandled_event_ids`       | 已入队但未处理的事件 id；不计入 replay 结束时间 |
| `dispatch_order`            | 实际处理事件的顺序；用于精确检测换序         |

`request_completion_events` 用于 vLLM DP sync：

- `GlobalBatchEndEvent` 可能只是把输出暂存；
- 真正应用输出、把 `request.completed` 置为 true 的可能是后续的
  `ReplicaScheduleEvent`；
- 记录器在每次事件处理后扫描请求完成状态，把完成映射到真正处理该事件上。

`unhandled_event_ids` 用于 `--time_limit` 截断：仍在队列中的事件不会参与
replay 的结束时间和顺序判断。

`kind` 只有两种：

```text
causal     因果边
resource   资源边，延迟为 0
```

### 4.5 资源边

资源边连接同一执行作用域内连续发生的两个事件。作用域由 `_event_resource_scope()` 决定，优先使用：

```text
(target_cluster_type, target_execution_replica_id,
 target_execution_replica_local_id, pipeline_stage, layer_id)
```

否则退化为：

```text
(cluster_type, replica_id, replica_local_id, stage_id)
```

作用：

- 调度队列里没有显式因果边时，资源边保证事件顺序；
- 一个事件被延迟后，后续同资源事件不会“穿过”它。

如果怀疑资源边引入过多约束，可以用 `--no-resource-edges` 对比。

### 4.6 请求完成时间

`finalize()` 从 simulator 的 `_all_requests` 读取：

```text
request_arrivals[request_id] = request.arrived_at
request_completions[request_id] = request.completed_at 或 null
```

replay 时，请求完成时间不直接使用这里的值，而是从 `GlobalBatchEndEvent` 的 `request_ids` 重新计算：

```text
completion[request_id] = max(该请求所有 GlobalBatchEndEvent 的时间)
e2e[request_id] = completion - arrival
```

因此，DAG 必须包含 `GlobalBatchEndEvent` 及其 `request_ids` 细节，才能正确重算 E2E。

### 4.7 注意事项

- 事件 id 在不同进程中从相同起点分配；如果两次仿真的事件创建顺序不同，id 对应的逻辑事件可能不同。
- 事件时间是事件发生时间，不是持续时长；时长变化通常通过边延迟 override 表达。
- `record` 会保存完整的 `details`，这是压缩和请求完成计算的基础。
- 采样本身仍然是一次完整仿真，耗时和正常仿真相同。

---

## 5. compress / expand：模体压缩与展开

### 5.1 为什么压缩

PD-AF 每个 layer 的 A/F 循环会重复很多次。压缩把这些重复窗口折叠成：

- 一个 motif 模板；
- 多个 motif 实例；
- 少量 loose 节点和 loose 边。

压缩图可以直接 replay 和 sweep，不需要先展开。

### 5.2 压缩命令

```bash
python -m frontier.analysis.event_dag compress \
  --graph /tmp/run_dag.json \
  --out /tmp/run_dag_motifs.json \
  --motif-size 18 \
  --min-occurrences 4
```

参数：

| 参数                | 默认 | 说明                       |
| ------------------- | ---: | -------------------------- |
| `--graph`           | 必填 | 输入完整 DAG               |
| `--out`             | 必填 | 输出压缩 DAG               |
| `--motif-size`      |   10 | 每个窗口包含的事件数       |
| `--min-occurrences` |    4 | 至少重复多少次才选为 motif |

### 5.3 压缩算法

当前实现：

1. 按 `(time, id)` 排序节点；
2. 对每个长度为 `motif_size` 的连续窗口计算签名：

   ```text
   事件类型序列 + 窗口内部边的 (parent_index, child_index, delay, kind)
   ```

3. 按签名分组，出现次数达到 `min_occurrences` 的作为候选；
4. 候选按收益从大到小排序；
5. 贪心选择不重叠窗口；
6. 每个签名保存一个模板，每个窗口保存一个实例；
7. 模板内部的边保存为模板内部边；
8. 跨 motif 边界的边和未进入 motif 的节点保存为 loose 数据。

### 5.4 输出统计

`compress` 会打印轻量统计和实际文件大小：

```json
{
  "original_nodes": 81800,
  "original_edges": 126981,
  "motifs": 13,
  "instances": 4526,
  "loose_nodes": 332,
  "loose_edges": 42629,
  "expanded_nodes": 81800,
  "expanded_edges": 126981,
  "original_file_bytes": 56714002,
  "compressed_file_bytes": 20328563,
  "file_compression_ratio": 0.3584399316415724
}
```

说明：

- `compress` CLI 不再为了打印精确 JSON 字节数而展开整图；
- `original_file_bytes` / `compressed_file_bytes` 是实际保存文件大小；
- Qwen PD-AF 实测：完整文件约 56.7MB，压缩文件约 20.3MB，文件比约 35.8%；
- 需要无缩进 JSON 字节数时，使用 Python API 的
  `compressed.compression_stats()`；该调用会展开并序列化，较慢。

### 5.5 展开命令

```bash
python -m frontier.analysis.event_dag expand \
  --graph /tmp/run_dag_motifs.json \
  --out /tmp/run_dag_expanded.json
```

展开在浮点容差内是无损的：节点、边、details、时间戳都会恢复。由于实例时间
按 `base_time + relative_times` 重建，个别时间戳可能有约 `1e-16` 量级的
浮点差异；`structure_equal` 和 replay 基线容差都是 `1e-9`。

`EventDAG.load()` 也会自动识别并展开压缩文件：

```python
from frontier.analysis.event_dag import EventDAG

dag = EventDAG.load("/tmp/run_dag_motifs.json")  # 自动展开
```

### 5.6 计算耗时

当前压缩实现预先构建节点出边邻接表，每个窗口只扫描窗口内节点的出边，
并用实例内部边集合过滤 loose edges。复杂度约为：

```text
O(窗口数 × 窗口平均出边数 + |E| + 实例内部边数)
```

不再是旧实现的 `O(窗口数 × |E|)`。

Qwen3-4B/HPP2 PD-AF、81,800 节点、126,981 条边、`motif-size=18`：

```text
纯压缩       约 1.4s
压缩 CLI     约 3.6s（含加载、保存和统计）
```

旧实现对同一张图曾需要约 29 分钟。当前版本不需要为了压缩而避开默认配置；
如果目的只是做 sweep，仍然可以使用 `--no-compress` 跳过压缩文件。

### 5.7 什么时候值得压缩

适合：

- 需要长期保存大量 DAG；
- 需要跨机器传输；
- 反复从磁盘加载同一个图；
- 想研究 motif 结构；
- 需要压缩图 replay 路径。

不一定适合：

- 只做一次 sweep；
- 对加载时间不敏感；
- 图的重复模式不明显，压缩率低；
- 压缩耗时远大于收益。

注意：压缩 replay 并不一定比完整 DAG replay 快，因为仍然要遍历全部边，并从模板/实例重建节点视图。它主要节省磁盘和加载时间。

---

## 6. replay：duration-only 重放

### 6.1 命令格式

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  [override 参数] \
  [--out /tmp/replay.json] \
  [--no-validate-baseline]
```

如果 `--graph` 是压缩文件，会自动使用压缩 replay 路径，不展开完整 DAG。

### 6.2 Override 参数

| 参数                                | 示例                                            | 作用                       |
| ----------------------------------- | ----------------------------------------------- | -------------------------- |
| `--scale-all FACTOR`                | `--scale-all 1.05`                              | 缩放所有边延迟             |
| `--add-all-ms MS`                   | `--add-all-ms 0.1`                              | 给所有边加固定延迟         |
| `--scale-parent TYPE=FACTOR`        | `--scale-parent ReplicaStageScheduleEvent=1.2`  | 缩放某类事件的所有出边     |
| `--add-parent-ms TYPE=MS`           | `--add-parent-ms ReplicaStageScheduleEvent=0.1` | 给某类事件的所有出边加延迟 |
| `--scale-edge PARENT->CHILD=FACTOR` | `--scale-edge A->B=1.1`                         | 缩放某一类边               |
| `--add-edge-ms PARENT->CHILD=MS`    | `--add-edge-ms A->B=0.1`                        | 给某一类边加延迟           |
| `--no-validate-baseline`            |                                                 | 跳过 baseline 精确自检     |

### 6.3 优先级

```text
edge-specific  >  parent event type  >  global
```

即：

```text
scale_edge[(parent_type, child_type)]
  > scale_parent[parent_type]
  > scale_all

add_edge_ms[(parent_type, child_type)]
  > add_parent_ms[parent_type]
  > add_all_ms
```

### 6.4 常用示例

#### 全局缩放 5%

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --scale-all 1.05
```

#### M2N 延迟增加 0.1ms

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.1'
```

#### KV 延迟增加 0.1ms

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'KVCacheTransferStartEvent->KVCacheTransferEndEvent=0.1'
```

#### 计算相关出边整体缩放 10%

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --scale-parent ReplicaStageScheduleEvent=1.10
```

#### 多个 override 同时生效

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.05' \
  --scale-parent ReplicaStageScheduleEvent=1.02 \
  --scale-all 1.001
```

#### 压缩图直接 replay

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag_motifs.json \
  --scale-all 1.05
```

### 6.5 baseline 自检

默认会先用恒等 override 重算一遍：

```text
t'(v) 与保存的 t(v) 比较，容差 1e-9
```

如果某个节点不满足，会抛出：

```text
ValueError: EventDAG baseline replay mismatch ...
```

原因通常是：

- DAG 没有编码足够的依赖；
- 没有记录资源边；
- DAG 文件被手动修改；
- 使用了不兼容的 schema 版本。

不要随意用 `--no-validate-baseline` 跳过这个检查，除非你明确知道自己在做什么。

### 6.6 order_changed

replay 会比较 baseline 和 replay 的节点顺序：

- baseline 使用录制时实际出队顺序 `dispatch_order`；
- replay 使用精确的 `(event_time, id)`，不再按纳秒取整；
- 因此亚纳秒级的换序也能被发现。

如果不同：

```json
{
  "order_changed": true,
  "first_order_change": [原节点, 新节点]
}
```

资源边还会单独检查“因果就绪顺序”和原资源顺序是否冲突：

- 计算忽略 resource 边的 causal-only 时间；
- 按 `(causal_time, id)` 得到真实队列可能采用的顺序；
- 如果与 baseline 顺序不同，设置 `resource_order_conflict=true`；
- `order_changed` 也会变为 true。

这样即使完整的 resource 约束把子事件推迟、最终排序看起来没变，也能发现资源边掩盖了换序。

这是警告，不是重新调度。它表示原来的处理顺序可能已经失效，应该用 `compare` 或完整仿真验证。

### 6.7 ReplayResult 字段

`replay --out` 输出：

```json
{
  "simulation_end_time": 1.2,
  "order_changed": false,
  "first_order_change": null,
  "resource_order_conflict": false,
  "first_resource_order_change": null,
  "truncation_invalid": false,
  "truncation_reason": null,
  "baseline_valid": true,
  "request_completions": {"0": 1.1},
  "request_e2e": {"0": 1.1},
  "event_times": {"1": 0.0, "2": 1.1}
}
```

| 字段                          | 说明                                      |
| ----------------------------- | ----------------------------------------- |
| `event_times`                 | 所有事件的重放时间                        |
| `request_completions`         | 每个请求的完成时间                        |
| `request_e2e`                 | 每个请求的端到端时间                      |
| `simulation_end_time`         | 已处理事件的最大时间                      |
| `order_changed`               | 完整顺序或资源顺序是否变化                |
| `first_order_change`          | 完整重放顺序的第一个变化                  |
| `resource_order_conflict`     | 因果就绪顺序是否与资源顺序冲突            |
| `first_resource_order_change` | 资源顺序冲突的第一个位置                  |
| `truncation_invalid`          | 重放是否跨越录制时的 time limit           |
| `truncation_reason`           | 截断失效原因                              |
| `baseline_valid`              | 是否执行并通过 baseline 自检              |

`baseline_valid` 只在真正执行了 baseline 自检时为 true；使用
`--no-validate-baseline` 时返回 false。

`event_times` 可能很大。CLI 会同时打印到 stdout；建议使用 `--out` 并重定向 stdout：

```bash
python -m frontier.analysis.event_dag replay \
  --graph /tmp/run_dag.json \
  --scale-all 1.05 \
  --out /tmp/replay.json > /dev/null
```

### 6.8 语义细节

边延迟是：

```text
child.time - parent.time
```

它表示两个事件时间戳之间的间隔，不等于单独的算子 duration。缩放一条边会同时缩放这段间隔里的等待时间。

因此：

- 想改某个具体操作，优先用 edge-specific override；
- 想改一类事件的所有出边，用 parent override；
- 想粗略看整体趋势，用 `scale_all`；
- `add_all_ms` 会给每条边都加延迟，对有多个子节点的事件可能重复计数，尽量少用。

---

## 7. compare：与完整仿真对比

### 7.1 目的

`compare` 用来回答：

> 我在 DAG 上做的 duration replay，和真正跑一次修改后参数的完整仿真，差多少？

它不会自动重跑仿真。你需要先准备两个 DAG：

1. baseline DAG：原始参数；
2. reference DAG：已经包含目标参数变化的完整仿真。

### 7.2 准备 reference

先正常记录 baseline：

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/baseline_dag.json -- \
  <原始 Frontier 参数>
```

再用修改后的参数记录 reference：

```bash
python -m frontier.analysis.event_dag record \
  --graph /tmp/reference_dag.json -- \
  <修改后的 Frontier 参数>
```

两次运行要求：

- 使用相同的 resource-edge 设置；
- 尽量使用相同的请求生成器、seed 和 batch 配置；
- 尽量在独立进程中运行，保证事件 id 从相同起点分配；
- reference 的完整仿真应该成功完成所有请求。

### 7.3 执行对比

```bash
python -m frontier.analysis.event_dag compare \
  --graph /tmp/baseline_dag.json \
  --reference /tmp/reference_dag.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.7916666667' \
  --out /tmp/comparison.json
```

`compare` 支持和 `replay` 相同的 override 参数。

### 7.4 输出字段

| 字段                                      | 说明                                        |
| ----------------------------------------- | ------------------------------------------- |
| `structure_equal`                         | 节点 id、类型、边和边类型是否完全一致       |
| `event_id_aligned`                        | id、类型和语义身份字段是否都对齐            |
| `event_alignment`                         | `event_id` 或 `request_level`                |
| `event_type_counts_equal`                 | 事件类型计数是否一致                        |
| `event_type_mismatch_count`               | 相同 id 但类型不同的节点数                  |
| `event_identity_mismatch_count`           | 相同 id 但 replica/lane/layer/请求身份不同的节点数 |
| `node_count_delta`                        | reference 节点数 - baseline 节点数          |
| `edge_count_delta`                        | reference 边数 - baseline 边数              |
| `nodes_missing_in_reference`              | baseline 有、reference 没有的节点           |
| `nodes_extra_in_reference`                | reference 有、baseline 没有的节点           |
| `max_event_time_error_ms`                 | 逐事件时间最大绝对误差；仅语义对齐时有意义  |
| `max_event_time_error_event_id`           | 最大误差对应的事件 id                       |
| `event_time_error_by_id_ms`               | 不对齐时保留的原始 id 对齐误差，仅调试用    |
| `event_time_error_by_id_event_id`         | 原始 id 对齐误差对应的事件 id               |
| `max_request_completion_error_ms`         | 逐请求完成时间最大误差；无交集时为 `null`   |
| `max_request_completion_error_request_id` | 最大完成误差对应的请求 id                   |
| `common_request_count`                    | 双方共同出现的请求数（交集）                |
| `common_completed_request_count`          | 双方都完成的公共请求数                      |
| `baseline_request_count`                  | baseline 请求总数                           |
| `reference_request_count`                 | reference 请求总数                          |
| `baseline_completed_request_count`        | baseline 已完成请求数                       |
| `reference_completed_request_count`       | reference 已完成请求数                      |
| `request_ids_missing_in_reference`        | baseline 有、reference 没有的请求 id        |
| `request_ids_extra_in_reference`          | reference 有、baseline 没有的请求 id        |
| `request_completion_status_mismatches`    | 一侧完成、另一侧未完成的请求 id             |
| `request_completion_status_mismatch_count`| 完成状态不一致的请求数                      |
| `request_completion_errors_ms`            | 每个请求的完成误差                          |
| `replay_simulation_end_time`              | replay 的结束时间                           |
| `reference_simulation_end_time`           | reference 的结束时间                        |
| `simulation_end_error_ms`                 | replay - reference，单位 ms                 |
| `order_changed`                           | replay 中事件顺序是否变化                   |
| `replay_resource_order_conflict`          | replay 是否检测到资源序冲突                 |
| `replay_truncation_invalid`               | replay 是否跨越录制时的 time limit          |
| `replay_truncation_reason`                | 截断失效原因                                |

### 7.5 如何解读

#### 情况 A：id 对齐，结构一致，误差很小

```text
structure_equal = true
event_id_aligned = true
max_event_time_error_ms ≈ 0
max_request_completion_error_ms ≈ 0
simulation_end_error_ms ≈ 0
```

这是最强的验证结果：逐事件、逐请求、结束时间都对上了。`event_id_aligned`
不仅要求 id 和类型一致，也要求 replica、lane、layer、请求身份等语义字段一致。

如果 `resource_order_conflict=true`，说明忽略 resource 边后的因果顺序已经与原
资源顺序不同。即使完整的 resource 约束把子事件推迟、最终 id 排序看起来没变，
也应该用完整仿真复核。

如果 `truncation_invalid=true`，说明重放后事件跨越了录制时的 `time_limit`，
或者原本在队列中的事件会在新时长下被处理。此时完成时间可能被置空，结果需要
完整仿真验证。

#### 情况 B：id 不对齐，但类型计数一致，请求/结束误差很小

```text
structure_equal = false
event_id_aligned = false
event_type_counts_equal = true
max_event_time_error_ms = null
max_request_completion_error_ms ≈ 0
simulation_end_error_ms ≈ 0
```

这在 PD-AF 中很常见。原因是微小的 duration 变化会改变事件创建的交错顺序，但事件类型集合和请求结果不变。此时：

- 逐事件 id 对齐没有意义；
- 请求完成时间和结束时间是有效的验证指标；
- 可以认为 duration replay 在请求级是正确的。

#### 情况 C：类型计数不一致

```text
event_type_counts_equal = false
```

说明完整仿真产生了不同种类或数量的事件，通常意味着：

- batching、admission、preemption 或 overlap 顺序变了；
- replay 的拓扑假设不再成立；
- 应该使用完整仿真，而不是 DAG replay。

#### 情况 D：完成时间或结束时间误差大

```text
max_request_completion_error_ms 很大
simulation_end_error_ms 很大
```

说明 duration replay 不可用。优先检查：

- 是否正确使用了 edge-specific override；
- 是否只改了 duration，没有改其他配置；
- resource edge 是否足够；
- 是否存在 PD-AF overlap 顺序变化。

#### 情况 E：reference 请求不完整

```text
baseline_request_count != reference_request_count
或 baseline_completed_request_count != reference_completed_request_count
或 request_completion_status_mismatch_count > 0
```

说明 reference 仿真没有完成全部请求，或者请求 id 对不上。此时完成误差只覆盖
少数请求，不能作为通过依据。Qwen harness 的 `_within_tolerance()` 要求：

```text
baseline_request_count
== reference_request_count
== baseline_completed_request_count
== reference_completed_request_count
== common_completed_request_count
```

并且没有缺失/额外请求，没有完成状态不一致。

### 7.6 实测示例

Qwen3-4B/HPP2 PD-AF、2 请求、dummy predictor：

| Case      | event id 对齐 | 类型计数一致 | 请求完成误差 |  结束时间误差 |
| --------- | ------------- | ------------ | ------------ | ------------: |
| M2N +20us | 否            | 是           | `4.28e-9 ms` | `-4.28e-9 ms` |
| KV +100us | 否            | 是           | `0.0 ms`     |      `0.0 ms` |

两次 reference 都是完整仿真。事件 id 发生重排，但请求级结果几乎完全一致。

### 7.7 注意

- `compare` CLI 总是返回 0，不会因为误差大而失败；
- 如果需要通过/失败判定，用 Qwen harness 的 `--reference-tolerance-ms` 和 `--fail-on-reference-mismatch`；
- `common_request_count=0` 时，完成误差没有意义；harness 会把这种情况判为失败；
- reference DAG 必须和 baseline 使用相同的 resource-edge 设置，否则 `structure_equal` 会失败。

---

## 8. sweep：批量扫描

### 8.1 cases 文件格式

```json
{
  "cases": [
    {"name": "baseline", "scale_all": 1.0},
    {
      "name": "scale_all_1_05",
      "scale_all": 1.05
    },
    {
      "name": "m2n_plus_100us",
      "add_edge_ms": {
        "M2NTransferStartEvent->M2NTransferEndEvent": 0.1
      }
    },
    {
      "name": "kv_plus_100us",
      "add_edge_ms": {
        "KVCacheTransferStartEvent->KVCacheTransferEndEvent": 0.1
      }
    },
    {
      "name": "compute_plus_5pct",
      "scale_parent": {
        "ReplicaStageScheduleEvent": 1.05
      }
    }
  ]
}
```

每个 case 支持：

| 字段             | 类型   | 说明                                                       |
| ---------------- | ------ | ---------------------------------------------------------- |
| `name`           | string | case 名称；省略时自动 `case_000`                           |
| `scale_all`      | number | 全局缩放                                                   |
| `add_all_ms`     | number | 全局加延迟                                                 |
| `scale_parent`   | object | 按父事件类型缩放                                           |
| `add_parent_ms`  | object | 按父事件类型加延迟                                         |
| `scale_edge`     | object | 按边缩放，key 为 `PARENT->CHILD`                           |
| `add_edge_ms`    | object | 按边加延迟，key 为 `PARENT->CHILD`                         |
| `reference_args` | array  | 仅 Qwen harness 使用，给完整仿真 reference 的额外 CLI 参数 |
| `note`           | string | 备注，可忽略                                               |

`reference_args` 不参与 DAG replay，只用于 `--validate-reference`。

### 8.2 执行

```bash
python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --out /tmp/sweep_results.json \
  --csv /tmp/sweep_results.csv \
  --html /tmp/sweep_pareto.html
```

参数：

| 参数      | 说明                |
| --------- | ------------------- |
| `--graph` | 完整 DAG 或压缩 DAG |
| `--cases` | cases JSON          |
| `--out`   | 结果 JSON           |
| `--csv`   | 扁平 CSV 表格       |
| `--html`  | Pareto HTML         |

### 8.3 行为

- 先对 baseline 做一次精确自检；
- 之后每个 case 使用 `validate_baseline=False` 重放；
- 某个 case 失败不会中断其他 case；
- 所有 case 成功时返回 0，否则返回 1；
- 如果 `--graph` 是压缩 DAG，使用压缩 replay 路径。

### 8.4 输出 JSON

```json
{
  "graph": "/tmp/run_dag.json",
  "cases": [
    {
      "name": "m2n_plus_100us",
      "status": "ok",
      "simulation_end_time": 1.23,
      "request_completions": {"0": 1.1},
      "request_e2e": {"0": 1.1},
      "order_changed": false,
      "first_order_change": null,
      "resource_order_conflict": false,
      "first_resource_order_change": null,
      "truncation_invalid": false,
      "truncation_reason": null
    }
  ],
  "table": [
    {
      "name": "m2n_plus_100us",
      "status": "ok",
      "simulation_end_time": 1.23,
      "mean_request_e2e": 1.1,
      "max_request_e2e": 1.1,
      "order_changed": false,
      "resource_order_conflict": false,
      "truncation_invalid": false,
      "truncation_reason": null,
      "error": null
    }
  ]
}
```

失败 case：

```json
{
  "name": "bad",
  "status": "error",
  "error": "ValueError: ..."
}
```

### 8.5 CSV 表格

列：

```text
name,status,simulation_end_time,mean_request_e2e,max_request_e2e,
order_changed,resource_order_conflict,truncation_invalid,truncation_reason,error
```

说明：

- `simulation_end_time`：已处理事件的最大时间；
- `mean_request_e2e`：所有已完成请求 E2E 的均值；
- `max_request_e2e`：最大请求 E2E；
- `order_changed`：是否检测到完整顺序或资源顺序变化；
- `resource_order_conflict`：是否检测到资源边掩盖换序；
- `truncation_invalid`：是否跨越录制时的 time limit；
- 失败 case 的这些数值为空。

### 8.6 Pareto HTML

`--html` 输出一个 Plotly 散点图：

- x 轴：`simulation_end_time`，越低越好；
- y 轴：`mean_request_e2e`，越低越好；
- 非支配点会连成 Pareto frontier；
- `order_changed=true`、`resource_order_conflict=true` 或
  `truncation_invalid=true` 的 case 不参与 frontier 计算，会用叉号标出；
- 失败 case 不参与绘图。

要求：

- 安装 `plotly`；
- 至少有一个成功 case，否则报错。

### 8.7 示例

```bash
cat > /tmp/sweep_cases.json <<'EOF'
{
  "cases": [
    {"name": "baseline", "scale_all": 1.0},
    {"name": "m2n_20us", "add_edge_ms": {
      "M2NTransferStartEvent->M2NTransferEndEvent": 0.020
    }},
    {"name": "m2n_100us", "add_edge_ms": {
      "M2NTransferStartEvent->M2NTransferEndEvent": 0.100
    }},
    {"name": "kv_100us", "add_edge_ms": {
      "KVCacheTransferStartEvent->KVCacheTransferEndEvent": 0.100
    }}
  ]
}
EOF

python -m frontier.analysis.event_dag sweep \
  --graph /tmp/run_dag.json \
  --cases /tmp/sweep_cases.json \
  --out /tmp/sweep.json \
  --csv /tmp/sweep.csv \
  --html /tmp/sweep.html
```

---

## 9. Qwen3-4B / HPP2 集成

### 9.1 位置

```text
examples/run_experiments/event_dag_sweep.py
```

相关实验脚本说明见
[README_RERUN.md](../../examples/run_experiments/README_RERUN.md) 的 8.5 节。

它复用 `run_pdaf_experiments.build_all_configs()` 的固定 Qwen3-4B/HPP2 PD-AF 矩阵，负责：

1. 选择实验 case；
2. 用 `build_command()` 生成标准 Frontier 命令；
3. 采样一次 event DAG；
4. 可选压缩；
5. sweep 默认或自定义 duration case；
6. 可选重跑完整仿真做 reference 验证；
7. 输出 JSON / CSV / HTML。

### 9.2 基本命令

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --output-dir outputs/event_dag_sweep/p4d4_tp2
```

默认：

- 使用 `build_all_configs()` 里的 128 请求配置；
- 使用真实 execution time predictor；
- 记录 baseline、压缩、sweep 7 个默认 case。

### 9.3 参数表

| 参数                           | 默认           | 说明                        |
| ------------------------------ | -------------- | --------------------------- |
| `--case NAME`                  | `p4d4_tp2`     | Qwen3-4B/HPP2 case 名称     |
| `--output-dir PATH`            | 自动时间戳目录 | 输出目录                    |
| `--num-requests N`             | 实验默认 128   | 覆盖请求数，适合冒烟        |
| `--training-threads N`         | 1              | predictor 训练线程          |
| `--motif-size N`               | 18             | 压缩窗口大小                |
| `--min-occurrences N`          | 4              | motif 最小重复次数          |
| `--cases-file PATH`            | 默认 cases     | 自定义 sweep case           |
| `--reuse-graph`                | 关             | 复用已有 DAG，不重新仿真    |
| `--no-compress`                | 关             | 不压缩，直接 sweep 完整 DAG |
| `--dummy`                      | 关             | 使用 dummy predictor        |
| `--dummy-execution-time-ms MS` | 1.0            | dummy 执行时间              |
| `--validate-reference`         | 关             | 重跑完整仿真并比较误差      |
| `--reference-cases A,B`        | 自动选择       | 只验证指定 case             |
| `--reuse-reference`            | 关             | 复用已有 reference DAG      |
| `--reference-tolerance-ms MS`  | 1e-3           | reference 通过/失败容差     |
| `--fail-on-reference-mismatch` | 关             | 超差时返回非零              |
| `--no-html`                    | 关             | 跳过 Pareto HTML，不要求 plotly |
| `--dry-run`                    | 关             | 只打印命令，不执行          |

复用校验：

- baseline DAG 的 `metadata.simulation_fingerprint` 必须与当前 Frontier 参数一致；
- reference DAG 的指纹还必须包含最终应用的 `reference_args`；
- 指纹同时包含源码身份（commit / dirty diff / untracked hash）和
  `REQUIRED_DATA` 中 profiling 输入的内容哈希；
- 指纹不一致或旧文件没有指纹时，harness 会重新录制，而不是复用旧负载；
- 输出路径、run id、log level 不参与指纹。

### 9.4 默认 sweep cases

| 名称                     | Override                               | 说明        |
| ------------------------ | -------------------------------------- | ----------- |
| `baseline`               | `scale_all=1.0`                        | 基线        |
| `m2n_latency_plus_20us`  | M2N 边 +0.020ms                        | M2N 延迟    |
| `m2n_latency_plus_100us` | M2N 边 +0.100ms                        | M2N 延迟    |
| `kv_latency_plus_100us`  | KV 边 +0.100ms                         | KV 传输延迟 |
| `compute_plus_5pct`      | `ReplicaStageScheduleEvent` 出边 ×1.05 | 计算相关    |
| `compute_plus_10pct`     | `ReplicaStageScheduleEvent` 出边 ×1.10 | 计算相关    |
| `all_duration_plus_5pct` | `scale_all=1.05`                       | 全局        |

### 9.5 输出目录

```text
outputs/event_dag_sweep/<run>/
├── event_dag.json
├── event_dag_motifs.json          # --no-compress 时不生成
├── sweep_results.json
├── sweep_results.csv
├── sweep_pareto.html
├── simulation/                    # baseline metrics
├── predictor_cache/
└── reference/                     # --validate-reference 时
    └── <case>/
        ├── event_dag.json
        ├── record.log
        └── simulation/
```

如果 `--validate-reference`：

```text
reference_validation.json
reference_validation.csv
```

### 9.6 推荐工作流

#### A. 冒烟：验证流程能否跑通

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --no-compress \
  --output-dir /tmp/qwen_dag_smoke
```

特点：

- 不训练 predictor；
- 不压缩；
- 几分钟内完成；
- 检查 `event_dag.json`、`sweep_results.csv`、`sweep_pareto.html` 是否生成。

#### B. 复用 DAG 做快速 sweep

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --reuse-graph \
  --no-compress \
  --cases-file /tmp/my_cases.json \
  --output-dir /tmp/qwen_dag_smoke
```

特点：

- 不重新仿真；
- 不重新压缩；
- 每个 case 约 0.6s（以 81.8k 事件 DAG 为例）。

#### C. reference 验证

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --reuse-graph \
  --no-compress \
  --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --output-dir /tmp/qwen_dag_smoke \
  --fail-on-reference-mismatch
```

特点：

- 会为指定 case 重跑完整仿真；
- 每个 reference 约 17–22s（2 请求 dummy）；
- 输出误差报告；
- 适合确认 replay 是否可信。

#### D. 正式 128 请求

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --output-dir outputs/event_dag_sweep/p4d4_tp2_128
```

特点：

- 使用真实 predictor；
- 默认 128 请求；
- 首次可能需要加载或训练 predictor cache；
- 建议先跑 A/B/C，再跑正式实验。

### 9.7 reference 映射

`--validate-reference` 默认只自动映射两类 case：

#### M2N

```text
add_edge_ms["M2NTransferStartEvent->M2NTransferEndEvent"]
  -> --analytical_m2_n_transfer_config_network_latency_ms
```

映射公式：

```text
新 latency = 当前命令中的 analytical M2N latency + add_ms
```

当前值直接从 `frontier_args` 里的
`--analytical_m2_n_transfer_config_network_latency_ms` 读取，不再依赖
`Experiment` 字段或硬编码常量。映射还要求：

```text
--m2n_transfer_config_type analytical
```

注意：`build_command()` 默认传入：

```text
--no-analytical_m2_n_transfer_config_enable_p2p_optimization
```

所以配置 latency 和边延迟是 1:1。如果未来启用了 p2p optimization，predictor 会除以 1.2，此时配置增量需要乘以 1.2。

#### KV

```text
add_edge_ms["KVCacheTransferStartEvent->KVCacheTransferEndEvent"]
  -> --analytical_kv_cache_transfer_config_network_latency_ms
```

映射公式：

```text
新 latency = 当前命令中的 analytical KV latency + add_ms
```

当前值直接从 `frontier_args` 里的
`--analytical_kv_cache_transfer_config_network_latency_ms` 读取，并要求：

```text
--kv_cache_transfer_config_type analytical
```

这样 `run_pdaf_experiments.py` 调整 KV 基线时，reference 映射不会静默漂移。

#### 不能自动映射的 case

`compute_*` 和 `all_duration_*` 没有单一真实配置开关，默认跳过。需要显式提供 `reference_args`：

```json
{
  "cases": [
    {
      "name": "my_compute_case",
      "scale_all": 1.05,
      "reference_args": [
        "--some_frontier_flag",
        "value"
      ]
    }
  ]
}
```

`reference_args` 是 Frontier CLI token 列表，不是 shell 字符串。

规则：

- 已存在的 value flag 会原地替换；
- 不存在的 flag 会追加到命令末尾；
- harness 会强制替换 reference 的 metrics 输出目录和 run id，避免覆盖 baseline；
- reference 在独立进程中运行，保证 event/request id 计数从相同起点开始。

### 9.8 reference 输出与判定

`reference_validation.json`：

```json
{
  "case": "p4d4_tp2",
  "graph": ".../event_dag.json",
  "tolerance_ms": 0.001,
  "cases": [
    {
      "name": "m2n_latency_plus_100us",
      "status": "ok",
      "reference_graph": ".../reference/m2n_latency_plus_100us/event_dag.json",
      "comparison": {},
      "within_tolerance": true,
      "error": null
    }
  ],
  "skipped": []
}
```

`reference_validation.csv` 列：

```text
name,status,within_tolerance,structure_equal,event_id_aligned,
event_alignment,event_type_counts_equal,event_type_mismatch_count,
event_identity_mismatch_count,node_count_delta,edge_count_delta,
max_event_time_error_ms,max_event_time_error_event_id,
max_request_completion_error_ms,max_request_completion_error_request_id,
common_request_count,common_completed_request_count,baseline_request_count,
reference_request_count,baseline_completed_request_count,
reference_completed_request_count,request_completion_status_mismatch_count,
requests_missing_in_reference_count,requests_extra_in_reference_count,
simulation_end_error_ms,order_changed,replay_resource_order_conflict,
replay_truncation_invalid,replay_truncation_reason,reference_graph,error
```

`within_tolerance` 判定：

1. `event_type_counts_equal` 必须为 true；
2. 如果 `event_id_aligned` 为 true，`max_event_time_error_ms` 必须存在且
   `<= tolerance`；
3. 请求集合和完成状态必须完整一致：

   ```text
   baseline_request_count
   == reference_request_count
   == baseline_completed_request_count
   == reference_completed_request_count
   == common_completed_request_count
   > 0
   ```

4. `request_ids_missing_in_reference` 和
   `request_ids_extra_in_reference` 必须为空；
5. `request_completion_status_mismatch_count == 0`；
6. `max_request_completion_error_ms` 必须存在且 `<= tolerance`；
7. `|simulation_end_error_ms| <= tolerance`；
8. `replay_resource_order_conflict` 必须为 false；
9. `replay_truncation_invalid` 必须为 false。

只要 reference 只完成了一部分请求，上述条件就会失败，不会因为少数公共请求
误差很小而误判通过。

退出码：

- reference 仿真失败：非零；
- `--fail-on-reference-mismatch` 且任一 case 超差：非零；
- 否则为 0。

### 9.9 event id 重排

PD-AF 中，很小的 duration 变化也可能改变事件创建的交错顺序。表现为：

```text
event_id_aligned = false
event_type_counts_equal = true
max_event_time_error_ms = null
event_time_error_by_id_ms = 一个可能很大的值
max_request_completion_error_ms ≈ 0
simulation_end_error_ms ≈ 0
```

此时：

- 不要看 `max_event_time_error_ms`，它被刻意置空；
- `event_time_error_by_id_ms` 只是调试值，不是有效误差；
- 用 `event_type_counts_equal`、完成误差、结束时间误差判断；
- 用 `event_type_mismatch_count`、`event_identity_mismatch_count`、
  `node_count_delta`、`edge_count_delta` 观察结构差异。
- 即使两个同类事件交换了 id，只要 replica/lane/layer/请求身份不同，
  `event_id_aligned` 也会是 false，不会拿不同事件的时间相减。

实测（旧 2 请求 DAG）：

| Case      | event id 对齐 | 类型计数一致 | 完成误差     |      结束误差 |
| --------- | ------------- | ------------ | ------------ | ------------: |
| M2N +20us | 否            | 是           | `4.28e-9 ms` | `-4.28e-9 ms` |
| KV +100us | 否            | 是           | `0.0 ms`     |      `0.0 ms` |

重新录制的 1 请求 PD-AF DAG 在 M2N +20us 下 `event_id_aligned=true`，
`structure_equal=true`，逐事件误差 `4.28e-9 ms`，完成误差 `4.28e-9 ms`。

### 9.10 dry-run

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --dummy \
  --num-requests 2 \
  --no-compress \
  --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --dry-run
```

会打印：

- baseline Frontier 命令；
- 每个 reference 的 `record` 命令；
- 被跳过的 case。

适合检查参数和路径，不会真的跑仿真。

---

## 10. reference 验证

### 10.1 两种方式

| 方式                                | 适用场景                                    |
| ----------------------------------- | ------------------------------------------- |
| `compare` CLI                       | 已经有 baseline/reference DAG，手工对比     |
| Qwen harness `--validate-reference` | 自动重跑 reference、输出报告、通过/失败判定 |

### 10.2 手工验证流程

```bash
# 1. baseline
python -m frontier.analysis.event_dag record \
  --graph /tmp/baseline.json -- \
  <原始参数>

# 2. reference
python -m frontier.analysis.event_dag record \
  --graph /tmp/reference.json -- \
  <修改后的参数>

# 3. 对比
python -m frontier.analysis.event_dag compare \
  --graph /tmp/baseline.json \
  --reference /tmp/reference.json \
  --add-edge-ms 'M2NTransferStartEvent->M2NTransferEndEvent=0.7916666667' \
  --out /tmp/comparison.json
```

### 10.3 自动验证流程

```bash
python -m examples.run_experiments.event_dag_sweep \
  --case p4d4_tp2 \
  --no-compress \
  --validate-reference \
  --reference-cases m2n_latency_plus_100us \
  --output-dir /tmp/qwen_validation
```

### 10.4 建议

- 每个新的 override 类型，至少验证一次；
- 每个新的 Qwen case，至少验证一次；
- 如果 `order_changed=true`，必须验证；
- 如果 `structure_equal=false`，先看 `event_id_aligned` 和类型计数；
- 如果 `event_type_counts_equal=false`，直接判定 replay 不可用；
- 如果完成误差或结束误差大，不要使用该 replay 结果。

---

## 11. Python API

### 11.1 采样

```python
import sys

from frontier.analysis.event_dag import record_simulation
from frontier.config import SimulationConfig

frontier_args = [
    "--simulation_mode", "offline",
    "--sys_arch", "co-location",
    # ... 其余参数
]

old_argv = sys.argv
sys.argv = ["frontier.main", *frontier_args]
try:
    config = SimulationConfig.create_from_cli_args()
finally:
    sys.argv = old_argv

dag = record_simulation(
    config,
    metadata={"case": "my_case"},
    record_resource_edges=True,
)
dag.save("/tmp/run_dag.json")
```

### 11.2 重放

```python
from frontier.analysis.event_dag import (
    DurationOverrides,
    EventDAG,
    replay_event_dag,
)

dag = EventDAG.load("/tmp/run_dag.json")

result = replay_event_dag(
    dag,
    DurationOverrides(
        add_edge_ms={
            ("M2NTransferStartEvent", "M2NTransferEndEvent"): 0.1,
        },
    ),
    validate_baseline=True,
)

print(result.simulation_end_time)
print(result.request_e2e)
print(result.order_changed)
```

### 11.3 压缩图重放

```python
from frontier.analysis.event_dag import DurationOverrides
from frontier.analysis.event_dag_motifs import (
    CompressedEventDAG,
    replay_compressed_event_dag,
)

compressed = CompressedEventDAG.load("/tmp/run_dag_motifs.json")
result = replay_compressed_event_dag(
    compressed,
    DurationOverrides(scale_all=1.05),
)
```

或者：

```python
result = compressed.replay(DurationOverrides(scale_all=1.05))
```

### 11.4 展开与统计

```python
dag = compressed.expand()

# 轻量统计：不展开、不序列化
summary = compressed.summary_stats()

# 完整统计：会展开并序列化，较慢
stats = compressed.compression_stats()
```

### 11.5 compare

```python
from frontier.analysis.event_dag import (
    compare_replay_to_reference,
    replay_event_dag,
)

baseline = EventDAG.load("/tmp/baseline.json")
reference = EventDAG.load("/tmp/reference.json")
result = replay_event_dag(
    baseline,
    DurationOverrides(add_edge_ms={
        ("M2NTransferStartEvent", "M2NTransferEndEvent"): 0.1,
    }),
)
comparison = compare_replay_to_reference(baseline, result, reference)

print(comparison["event_id_aligned"])
print(comparison["event_type_counts_equal"])
print(comparison["max_request_completion_error_ms"])
```

### 11.6 sweep

```python
from frontier.analysis.event_dag import (
    duration_overrides_from_case,
    sweep_event_dag,
)

cases = [
    {"name": "scale", "scale_all": 1.05},
    {"name": "m2n", "add_edge_ms": {
        "M2NTransferStartEvent->M2NTransferEndEvent": 0.1,
    }},
]

results = sweep_event_dag(dag, cases)
for row in results:
    print(row["name"], row["status"], row.get("simulation_end_time"))
```

### 11.7 CSV / Pareto

```python
from frontier.analysis.event_dag import (
    pareto_frontier,
    summarize_sweep_results,
    write_sweep_csv,
    write_sweep_pareto_html,
)

rows = summarize_sweep_results(results)
write_sweep_csv(results, "/tmp/sweep.csv")
write_sweep_pareto_html(results, "/tmp/sweep.html")

points = [
    (row["name"], row["simulation_end_time"], row["mean_request_e2e"])
    for row in rows
    if row["status"] == "ok"
    and row["simulation_end_time"] is not None
    and row["mean_request_e2e"] is not None
]
frontier = pareto_frontier(points)
```

### 11.8 case override 构造

```python
from frontier.analysis.event_dag import duration_overrides_from_case

overrides = duration_overrides_from_case({
    "scale_all": 1.02,
    "add_edge_ms": {
        "M2NTransferStartEvent->M2NTransferEndEvent": 0.05,
    },
})
```

---

## 12. JSON 与 CSV 格式

### 12.1 完整 EventDAG

```json
{
  "schema_version": 1,
  "metadata": {},
  "nodes": [
    {
      "id": 1,
      "type": "GlobalScheduleEvent",
      "time": 0.0,
      "target": "MONOLITHIC",
      "details": {},
      "order": 0
    }
  ],
  "edges": [
    {
      "parent": 1,
      "child": 2,
      "delay": 0.1,
      "kind": "causal"
    }
  ],
  "roots": [1],
  "request_arrivals": {"0": 0.0},
  "request_completions": {"0": 1.2},
  "request_completion_events": {"0": 1},
  "unhandled_event_ids": [],
  "dispatch_order": [1]
}
```

### 12.2 压缩 EventDAG

```json
{
  "format": "frontier.event_dag.compressed",
  "schema_version": 1,
  "metadata": {},
  "motifs": [
    {
      "types": ["A", "B"],
      "internal_edges": [
        {
          "parent_index": 0,
          "child_index": 1,
          "delay": 0.1,
          "kind": "causal"
        }
      ],
      "relative_times": [0.0, 0.1],
      "details": [{}, {}]
    }
  ],
  "instances": [
    {
      "motif_index": 0,
      "node_ids": [10, 11],
      "base_time": 1.0,
      "relative_times": null,
      "targets": ["MONOLITHIC", "MONOLITHIC"],
      "orders": [10, 11],
      "detail_diffs": [{}, {}]
    }
  ],
  "loose_nodes": [],
  "loose_edges": [],
  "roots": [1],
  "request_arrivals": {"0": 0.0},
  "request_completions": {"0": 1.2},
  "request_completion_events": {"0": 10},
  "unhandled_event_ids": [],
  "dispatch_order": [10, 11],
  "original_node_count": 2,
  "original_edge_count": 1
}
```

实际字段以代码为准；这里只展示结构。

### 12.3 ReplayResult

```json
{
  "simulation_end_time": 1.2,
  "order_changed": false,
  "first_order_change": null,
  "resource_order_conflict": false,
  "first_resource_order_change": null,
  "truncation_invalid": false,
  "truncation_reason": null,
  "baseline_valid": true,
  "request_completions": {"0": 1.1},
  "request_e2e": {"0": 1.1},
  "event_times": {"1": 0.0, "2": 1.1}
}
```

### 12.4 sweep 结果

```json
{
  "graph": "/tmp/run_dag.json",
  "cases": [],
  "table": []
}
```

### 12.5 reference validation CSV

列：

```text
name,status,within_tolerance,structure_equal,event_id_aligned,
event_alignment,event_type_counts_equal,event_type_mismatch_count,
event_identity_mismatch_count,node_count_delta,edge_count_delta,
max_event_time_error_ms,max_event_time_error_event_id,
max_request_completion_error_ms,max_request_completion_error_request_id,
common_request_count,common_completed_request_count,baseline_request_count,
reference_request_count,baseline_completed_request_count,
reference_completed_request_count,request_completion_status_mismatch_count,
requests_missing_in_reference_count,requests_extra_in_reference_count,
simulation_end_error_ms,order_changed,replay_resource_order_conflict,
replay_truncation_invalid,replay_truncation_reason,reference_graph,error
```

---

## 13. 性能与复杂度

### 13.1 复杂度

```text
拓扑排序: O(V + E)
最长路传播: O(V + E)
请求完成提取: O(V)
顺序变化检查: O(V log V)
```

单次 replay 总体：

```text
O(V + E + V log V)
```

内存：

```text
O(V + E)
```

### 13.2 Qwen3-4B/HPP2 实测

DAG：

- 81,800 事件；
- 126,981 条边；
- 2 请求；
- dummy predictor。

| 操作                      |      耗时 |
| ------------------------- | --------: |
| 完整 DAG JSON 加载        |  约 1.05s |
| 压缩 DAG JSON 加载        |  约 0.27s |
| 纯压缩（motif-size=18）   |  约 1.4s |
| 压缩 CLI（含加载/保存）   |  约 3.6s |
| 压缩展开                  |  约 0.68s |
| 完整 DAG replay（无自检） |  约 0.60s |
| 完整 DAG replay（带自检） |  约 0.74s |
| 压缩 DAG replay（无自检） |  约 0.66s |
| 压缩 DAG replay（带自检） |  约 0.78s |
| 7 case sweep（内存中）    |   约 5.2s |
| 7 case sweep（端到端）    |     约 7s |
| 命令行单次 replay（全量） |  约 2.64s |
| 命令行单次 replay（压缩） |  约 1.24s |
| 完整仿真（2 请求 dummy）  | 约 17–22s |

### 13.3 加速比

```text
纯 replay:        约 28–36×
命令行单次 replay: 约 7×（全量）/ 约 14×（压缩）
7 case sweep:     约 17×
```

### 13.4 scaling 估算

约：

```text
7.3 微秒 / 事件
```

粗略：

```text
100 万事件  -> 约 7.4s
500 万事件  -> 约 37s
```

实际受内存、Python 对象数量和边密度影响。

### 13.5 压缩的收益

- 文件：56.7MB -> 20.3MB；
- 加载：1.05s -> 0.27s；
- 压缩：纯压缩约 1.4s，CLI 约 3.6s；
- replay CPU：没有明显变快，甚至可能略慢；
- sweep 端到端：当前实现两者接近，约 7s/7 cases。

如果主要目标是反复从磁盘加载，压缩有价值；如果只是内存中跑很多 case，完整 DAG 也可以。

### 13.6 压缩耗时

当前压缩实现使用节点出边邻接表，复杂度约为：

```text
O(窗口数 × 窗口平均出边数 + |E| + 实例内部边数)
```

Qwen3-4B/HPP2 PD-AF、81,800 节点、126,981 边、`motif-size=18`：

```text
纯压缩       约 1.4s
压缩 CLI     约 3.6s（含加载、保存和统计）
```

旧实现对同一张图约需 29 分钟。当前版本不再有该规模瓶颈。

建议：

- 只是 sweep：`--no-compress` 仍然更快跳过压缩文件；
- 需要压缩：先用小图调 `motif-size` / `min-occurrences`；
- 压缩一次后复用压缩文件。

---

## 14. 限制与正确性边界

### 14.1 只支持 sequential

recorder 不支持 parallel cluster processing。PD-AF/PDD 运行需要：

```text
--no-enable_parallel_clusters
```

### 14.2 只支持 duration-only

不能改变：

- 请求到达过程；
- batch 组成；
- admission 策略；
- preemption；
- 路由；
- 事件生成逻辑；
- PD-AF overlap 顺序。

### 14.3 事件顺序变化

如果 `order_changed=true`，保存的 DAG 可能不再代表新调度。必须用 reference 验证。

### 14.4 资源顺序

资源边只能编码同一执行作用域内的顺序。如果真实系统还有跨作用域的资源依赖，DAG 可能缺少约束。

PD-AF 的 overlapped A/F pipeline 尤其需要验证。

### 14.5 event id 重排

即使事件类型和数量一致，event id 也可能因为事件创建顺序变化而重排。此时逐事件 id 误差没有意义，应该看：

- `event_type_counts_equal`；
- `max_request_completion_error_ms`；
- `simulation_end_error_ms`。

### 14.6 add_all_ms

`--add-all-ms` 会给每条边都加延迟。一个有多个子节点的事件会被重复计数。优先使用：

- `--add-edge-ms`；
- `--add-parent-ms`。

### 14.7 压缩 replay 不一定更快

压缩主要节省磁盘和加载时间。压缩 replay 仍然要遍历全部边，并重建节点视图。

### 14.8 reference 验证成本

`--validate-reference` 会重跑完整仿真，每个 case 约几十秒到几分钟（取决于请求数和 predictor）。它不是快速 what-if 路径。

### 14.9 predictor cache

真实 `record` 需要 predictor cache。首次运行可能需要训练，耗时可能很长。`--dummy` 只适合结构冒烟，不适合数值结论。

### 14.10 `--time_limit` 截断

`--time_limit` 到达时，队列里可能还有未处理事件。录制器会把初始事件、
PD-AF 补调度事件，以及处理器返回但尚未执行的普通子事件都记录到
`unhandled_event_ids`；replay 不会把它们计入结束时间和顺序判断。

但截断运行的 DAG 只代表已经处理的部分：

- 未完成请求保持 `None`；
- 不要用它推断完整 workload 的吞吐或 E2E；
- 如果需要完整结果，使用足够大的 time limit 或减少请求数。

### 14.11 DP sync 完成时间

vLLM DP sync 可能把 `GlobalBatchEndEvent` 的输出暂存到后续调度轮次才应用。
录制器通过扫描 `request.completed` 把完成映射到真正应用输出的
`ReplicaScheduleEvent`，而不是简单地取最后一个 `GlobalBatchEndEvent`。

如果手工修改 DAG 或使用旧格式文件，没有 `request_completion_events` 时，
replay 会回退到旧的“最后一个 GlobalBatchEndEvent”逻辑；此时 baseline 完成
时间自检不会强制启用，建议重新 record。

---

## 15. 常见问题与排错

### Q1: `baseline replay mismatch` 怎么办？

说明 DAG 没有编码足够多的依赖，或者 DAG 被修改过。

排查：

1. 确认 record 时没有使用 `--no-resource-edges`（除非你明确知道不需要）；
2. 确认使用的是同一次 record 生成的 DAG；
3. 确认 schema version 匹配；
4. 重新 record 一次；
5. 不要直接跳过自检，除非只是调试。

### Q2: `EventDAG contains a cycle`

DAG 中存在环，duration replay 不合法。

可能原因：

- DAG 文件损坏；
- 手工修改；
- 不兼容的旧格式。

重新 record。

### Q3: parallel cluster processing 报错

recorder 只支持 sequential。使用：

```text
--no-enable_parallel_clusters
```

并确认 `sys_arch` 和运行模式受支持。

### Q4: `order_changed=true`

这是警告。说明时长变化后事件顺序可能变了。

处理：

- 用 `compare` 或 `--validate-reference` 验证；
- 如果完成时间和结束时间误差很小，可以继续；
- 如果误差大，重新跑完整仿真。

### Q5: `structure_equal=false` 但完成时间一样

先看：

```text
event_id_aligned
event_type_counts_equal
event_type_mismatch_count
node_count_delta
edge_count_delta
```

如果是：

```text
event_id_aligned=false
event_type_counts_equal=true
completion error ≈ 0
end error ≈ 0
```

说明只是事件 id 重排，请求级结果仍然有效。

### Q6: `event_type_counts_equal=false`

说明完整仿真产生了不同的事件集合。通常 replay 不可用，需要完整仿真。

### Q7: `max_event_time_error_ms` 是 null

因为 `event_id_aligned=false`。这是有意为之，避免给出误导性的逐事件误差。

看：

- `event_time_error_by_id_ms`：调试值；
- `max_request_completion_error_ms`；
- `simulation_end_error_ms`。

### Q8: `--validate-reference` 跳过了 compute case

`compute_*` 和 `all_duration_*` 没有单一真实配置开关。需要在 cases 文件里提供 `reference_args`：

```json
{
  "name": "my_compute",
  "scale_all": 1.05,
  "reference_args": ["--some_frontier_flag", "value"]
}
```

### Q9: `--validate-reference` 报 reference simulation failed

查看：

```text
outputs/.../reference/<case>/record.log
```

常见原因：

- `reference_args` 里的 flag 不存在；
- predictor cache 缺失；
- 请求没有全部完成；
- 配置冲突。

### Q10: `plotly` 缺失

Pareto HTML 需要 plotly：

```bash
pip install plotly
```

或者使用 Qwen harness 的 `--no-html` 跳过 HTML，只输出 JSON/CSV；
缺少 plotly 时 harness 会打印警告并继续 reference 验证，不会中断。

### Q11: 压缩需要很久吗？

当前实现使用节点出边邻接表。Qwen3-4B/HPP2 PD-AF、81,800 节点、
126,981 边、`motif-size=18` 的实测：

```text
纯压缩   约 1.4s
压缩 CLI 约 3.6s
```

如果图更大或只是做 sweep，仍然可以使用：

```bash
--no-compress
```

### Q12: DAG 文件太大

- 使用压缩；
- 清理不需要的 reference DAG；
- 只保留 sweep 结果；
- 128 请求 DAG 可能达到 GB 级，注意磁盘。

### Q13: replay 内存占用高

完整 DAG 会加载所有节点和边。81.8k 事件时峰值 RSS 约 550MB；更大的图需要更多内存。压缩图 replay 仍然会构建节点视图，不一定省内存。

### Q14: 为什么 replay 比压缩文件加载还慢？

加载只是 JSON 解析；replay 还要：

- 拓扑排序；
- 遍历所有边；
- 计算最长路；
- 提取请求完成时间；
- 检查顺序变化。

所以加载快不等于 replay 快。

### Q15: `event_identity_mismatch_count` 很大

说明相同 event id 上的 replica、lane、layer、请求/批次身份等语义字段不一致。
常见于 PD-AF 同类事件交换 id 或事件创建顺序变化。

处理：

- 如果 `event_type_counts_equal=true`，完成时间和结束时间误差很小，可以按
  请求级结果判断；
- 如果身份不一致且完成误差大，使用完整仿真；
- 不要用 `event_time_error_by_id_ms` 作为有效误差。

### Q16: `--reuse-graph` 用了旧负载

如果同一输出目录先录制 128 请求，再用 `--no-compress` 录制 2 请求，旧
`event_dag_motifs.json` 可能仍在。

当前版本会在重新录制时删除旧压缩文件；复用前还会比较
`event_dag.json` 和压缩文件的 mtime，压缩文件更旧时自动改用完整 DAG。

### Q17: `--time_limit` 后 DAG 里还有事件

这些是队列中未处理的事件，记录在 `unhandled_event_ids`。replay 不会把它们
计入结束时间和顺序判断，但也不代表它们已经被执行。

### Q18: 修改 `--dummy-execution-time-ms` 后还能 `--reuse-graph` 吗？

不能继续复用旧图。harness 会在 DAG 的 `metadata.simulation_fingerprint` 中
保存仿真参数、源码状态和 profiling 数据指纹；参数、代码或 profiling 输入
变化后指纹不一致，会自动重新录制 baseline/reference。旧版本录制的 DAG 没有
指纹，也会被重新录制。

### Q19: `baseline_valid=false` 是什么意思？

表示本次 replay 没有执行 baseline 自检（使用了 `--no-validate-baseline`），
而不是“自检失败”。如果自检失败，命令会直接抛出 `baseline replay mismatch`。

### Q20: case 名称重复或包含特殊字符怎么办？

- 原始 case 名称重复会被拒绝；
- reference 目录名会经过 sanitize，`.`、`..`、路径分隔符不会造成路径穿越；
- 两个不同名称如果 sanitize 后相同（例如 `m2n+20us` 和 `m2n 20us`），
  reference 验证会报冲突并拒绝执行。

---

## 16. 推荐工作流

### 16.1 新功能 / 新 override 类型

```text
1. record baseline
2. replay 一个 case
3. 检查 order_changed
4. record reference（真实参数）
5. compare
6. 确认 event_id_aligned / 类型计数 / 完成误差 / 结束误差
```

### 16.2 日常 what-if

```text
1. 复用已有 DAG
2. sweep 多个 case
3. 看 CSV / Pareto
4. 对关键 case 做 reference 验证
```

### 16.3 Qwen 实验矩阵

```text
1. dummy + 2 请求冒烟
2. 确认 sweep 输出
3. 选 1-2 个 case 做 reference 验证
4. 正式 128 请求
5. 对关键结论做完整仿真复核
```

### 16.4 生产环境

```text
- 固定 DAG 版本和 case 矩阵
- 记录 git commit
- 保存 sweep JSON/CSV
- 保存 reference validation 报告
- 对关键决策保留完整仿真结果
```

---

## 17. 术语表

| 术语            | 含义                                             |
| --------------- | ------------------------------------------------ |
| Event DAG       | 事件依赖图，节点是事件，边是时间约束             |
| causal edge     | 因果边，parent 处理时生成 child                  |
| resource edge   | 资源边，同执行作用域内连续事件的零延迟约束       |
| baseline        | 原始参数的采样 DAG                               |
| reference       | 修改参数后完整仿真的 DAG                         |
| replay          | 在 DAG 上重算事件时间                            |
| override        | 对边延迟的缩放或加值                             |
| motif           | 重复出现的事件子图模板                           |
| loose node/edge | 未进入 motif 的节点/边                           |
| order_changed   | replay 后事件顺序是否变化                        |
| E2E             | 端到端时间，completion - arrival                 |
| Pareto frontier | 两个指标下不被支配的 case 集合                   |
| dummy predictor | 固定执行时间的冒烟 predictor                     |
| PD-AF           | Prefill / Decode-Attention / Decode-FFN 分离架构 |
| M2N             | Decode Attention 与 Decode FFN 之间的激活传输    |
| KV transfer     | Prefill 到 Decode 的 KV cache 传输               |
