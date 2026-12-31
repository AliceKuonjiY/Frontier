# KV 服务校准与 Qwen2.5-3B 换模核查

## 现有数据能回答什么

Qwen3-4B、512 输入、64 输出、BF16 KV、P 与 D 各 TP2，每请求共 72 MiB，均分后每 Rank 36 MiB。现有 H200 轻量 Trace 的统计范围包含连接器提交到接收确认。带宽模型覆盖的范围更小。

| 历史路径 | 线时估算（ms） | D 副本每请求有效服务（ms） | 历史采集拓扑 |
| --- | ---: | ---: | --- |
| 机内 | 0.112146 | 8.110233 | 4P + 4D |
| 跨机 | 1.158627 | 1.607689 | 8P + 8D |

旧机内深度 Trace 每个 Rank 每请求有 2,304 次 16 KiB 的 P2P 拷贝。小块拷贝、间隙、提交和进度推进都可能影响有效服务。两条路径采集环境和副本数不同，不能据此判断 NVLink 硬件比 RDMA 慢。请先用回填包 01 的 L22、X22 做相同卡数及负载的配对，再做固定总字节、改变分块的微测。

TP4→TP1 的 V06 留出轮观测到每个 D 副本约 31.20 ms/请求。该部署有一个 P 副本和四个 D 副本。若 P 也逐请求独占 31.20 ms，仅 64 次交接就要约 1,997 ms，对应至多 2,051 TPS，低于实测约 4,901 TPS。因此保留 V06 做留出检查，独立采集 L41。没有把 31.20 或四倍系数写入模型。

## 如何运行

所有命令从 Frontier-V7.1 目录运行。三种服务模式均保留原有的 Prefill 提交、ready、首 token 到客户端等独立开销。A–F 的 Direct M2N 另计。

| 参数 | 含义 |
| --- | --- |
| `--kv-mode trace` | 默认。每组 N 条按 N × max(每请求线时, 历史路径服务中位数) 计接收服务。非 2→2 的旧服务值在 `case` 的 `kv_timing.source` 标为外推。 |
| `--kv-mode wire` | 仅把接收服务改成线时，作为敏感性对照。网络参数和其余时延仍有假设。 |
| `--kv-mode profile --kv-profile FILE` | 读取 04 与同目录 02，按路径和 P、D 的 TP 组合选取新测服务中位数，保留线时下限。缺少匹配组合就终止。 |
| `--kv-link local` 或 `cross` | 显式指定 P→D 或 P→A 的逻辑路径。AF16 默认 cross。普通 PD 仍用 `--placement` 确定原卡数，路径可独立覆盖，如八卡分两机各四卡。逻辑路径不会检查单机容量，整套配比强制 local 只能做敏感性实验。 |
| `--kv-sender serial` 或 `wire` | serial 将 P 独占到接收服务结束，wire 仅独占预计线时。后者允许不同 D 的接收窗口并行。同一 D 仍然串行。profile 模式须明确指定。 |
| `--kv-blocking 0..1` | D 的占用从接收开始，阻止新步启动和已发出步提交的时长为服务时间乘以此比例。默认 1。置 0 时旧请求可继续，新请求仍须等接收完成再加 ready。这个前缀是实验假设，不能把重叠比例直接换算成阻塞比例。 |

```powershell
python run.py case --deployment PD-P4TP4-D4TP1 --batch 64
python run.py case --deployment PD-P4TP2-D4TP2 --batch 16 --kv-link cross
python run.py case --af16 4 4 8 --ffn-device hpp2 --batch 48 --kv-link local --kv-mode wire
python run.py poisson --qps 25 150 250 --seeds 42 43 44 45 46 --kv-link cross --kv-sender wire --kv-blocking 0.5
```

上述最后一条用于试验敏感性。正式泊松横轴按每轮 1000 / 平均 TPOT（ms）计算，纵轴按 [5 s, 35 s) 内实际发出的所有输出 token 除以 30 秒计算，分别取五轮中位数。自定义 KV 参数保存在 parameters.json 中，续跑或重绘须给出相同参数和文件。图中的 P 表示发送端占用假设，D 百分比表示阻塞前缀。容量筛查仍取 P、A、F 的乐观服务上界，忽略 KV 等待。

## 读入回填与验证

建议把两份回填文件夹放在仓库之外。下例假设终端中的 `$dir` 指向已回填的 KV 通信专项目录。Excel 工作表按原名导出为 UTF-8 CSV，保留原列名。仅有原始事件时先合并同一 D 副本的拉取区间生成 04。

```powershell
$dir = "../Frontier_V71_AILab_回填包/01_KV通信专项"
$profile = Join-Path $dir "04_replica_service.csv"
python run.py case --deployment PD-P4TP4-D4TP1 --batch 64 --kv-mode profile --kv-profile $profile --kv-sender wire
python run.py kv-validate --kv-profile $profile --kv-sender wire
```

1. 02 和 04 按 run_id 关联。校准只用 K01–K05 中两表均为 ok 的 calibration/light，每轮核对卡数、批量、轮询分配、无失败和独立输入。不能将漏采的整轮标成成功。相同路径与 TP 的不同环境需要分开处理。
2. 每请求取 D 侧各 Rank 最早提交至最晚确认的区间。同副本同轮求并集，用并集时长除以请求数。对这些副本轮次的值取中位数。线时已经包含在服务中，不能重复累加。历史模型的 P 端提交、ready 和主机开销尚未按新环境重拟合。
3. P0 可生成候选值。用 P1 的 K06、K07、K08 独立 validation/baseline，分别计算各指标的实测中位数。报告给出轮数、原始 trace 预测、指定 profile 预测和带符号相对误差。缺测明确列出。请依据传输证据预先选择发送与阻塞假设。不得用留出误差挑选参数后仍将其称作独立验证。
4. `case` 和 `poisson` 支持这些选项。历史 `all`、`accuracy`、`qps` 和 Timeline 保留既有复现口径。默认校准不会被回填文件覆写。若 P/A 副本数、拓扑或软件栈与校准试验不同，结果仍属外推。

## 为什么把 3B 列为优先验证候选

```powershell
python run.py model-check --split 4 4 8
python run.py model-check --split 7 4 5
```

根据 [Qwen3-4B 参数](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) 和 [Qwen2.5-3B 参数](https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/config.json)，按项目假设分别计算 36 层 FFN 的 Gate、Up、Down 三组 FP8 权重。下表只考虑 F 侧权重和现有激活缓冲，忽略额外量化元数据、编译器工作区、内存碎片等。每 die 可用 170 MiB，另预留 0。P4/A4/F8 下有两个 A 副本，每个最多 32 个活跃请求。

| 指标 | Qwen3-4B | Qwen2.5-3B |
| --- | ---: | ---: |
| 36 层 FP8 FFN 权重总量（MiB） | 2,565 | 2,322 |
| TP16 每 die 权重（MiB） | 160.3125 | 145.125 |
| 计入 64 槽 BF16 激活后每 die 余量（MiB） | 8.53 | 23.87 |
| TP2 每 Rank、每请求逻辑 KV（MiB） | 36 | 9 |
| A–F 每解码 token 跨 36 层往返（KiB） | 360 | 288 |

3B 的 F5 只有 10 个 die，即便权重可理想均分也需 232.2 MiB/die，且 P7 不可按 TP2 整分。现有全驻留实验可对比 P2/A6/F8、P4/A4/F8、P6/A2/F8。缓冲空间变大不会自行降低固定批宽的算子时间。KV、Attention、A–F 数据量和主机开销也随模型或负载变化。

将 Qwen3-4B 的单波仿真按原图的卡数和 C 复算，V7.1 对首 token 后 63 个间隔按请求加权，分子为 FFN 设备时间（含 TP 规约和已建模的内部间隙），分母为同一请求集合的总解码间隔。P6/A6/F4、C=48 的占比为 30.61%，P2/A8/F6、C=1 为 35.41%。原图分别为 45.7% 和 42.8%。差异可能来自分母、硬件和时延假设，需先核对原始定义。

首轮配对建议固定 P4/A4/F8。Qwen3-4B 在 C=48 时，全 H200 与混合组仿真的每用户速度分别为 215.85 和 300.65 tok/s，整机吞吐分别为 7,169 和 8,915 tok/s。后者依赖理想 HPP2 SOL。分别对每个模型计算混合组相对同模型全 H200 的速度及吞吐倍数，再跨模型比较，单列 TTFT 与排队。按相同负载做泊松扫描后再判断持续负载下的收益。不要用原图跨模型的 1.81 或 2.01 当作 LPU 加速比。

`model-check` 不输出新模型的性能预测。换模需要新的 H200 算子与整图时间、服务端时序和独立验证样本。若有实机 HPP2，请提供同模型同负载数据。仅有 SOL 时保持仿真标记。
