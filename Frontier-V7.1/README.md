# Frontier V7.1

本项目用于 Qwen3-4B 的 H200 实测回放、H200 与 HPP2 的 16 卡对比，以及解码排队和 FFN 用时分析。克隆仓库后，先执行 `cd Frontier-V7.1`。本页命令均从这个目录运行。所有标准实验都调用同一套仿真引擎和性能模型，无需连接 GPU 服务器。

## 帕累托前沿作图规范

1. **请求到达**采用泊松过程。同一目标 QPS 和随机种子下，各硬件配置共用相同的请求到达时刻。
2. **统计口径**为每轮预热 5 秒，再统计 30 秒，即 [5 s, 35 s)。每个配置与 QPS 运行 5 个随机种子，各指标分别取 5 轮的中位数。
3. **横轴**为每用户解码速度（TPS/user），按 `1000 / 平均 TPOT (ms)` 计算。**纵轴**为整机吞吐（TPS），按 `统计窗口内所有请求发出的输出 token 总数 / 30 秒` 计算。
4. **请求长度**固定为输入 512 token、输出 64 token。

详见[作图规范与复现命令](experiments/pareto/README.md)。使用 `python run.py poisson` 生成这套图。历史单波并发扫描和固定请求数的 QPS 实验保留各自的统计口径。

## KV 校准与换模预检

`case` 和 `poisson` 支持把 KV 接收服务、发送端占用和 Decode 阻塞分开做敏感性实验。默认保留历史校准。回填后可用 `kv-validate` 比较独立验证集上的 TPS、TTFT 和 TPOT。用 `python run.py model-check --split 4 4 8` 查看两个模型的容量和通信数据量。Qwen2.5-3B 还没有独立的 H200 性能校准。

详见 [KV 计时模式、回填验收和 Qwen2.5-3B 对照](experiments/accuracy/KV_AND_MODEL.md)。

## 先看已有结果

| 要看的内容 | 文件 |
| --- | --- |
| 持续泊松到达，标注目标 QPS 和平均并发数 C | [离线交互图](results/poisson_qps_c/explorer.html) · [全配置](results/poisson_qps_c/pareto_poisson.png) · [两组 F=8](results/poisson_qps_c/paired_f8/pareto_poisson.png) · [两组 P4/A4/F8](results/poisson_qps_c/fixed_p4a4f8/pareto_poisson.png) |
| 查看每个浅色散点的 QPS / C | [分配比图册](results/poisson_qps_c/all_points_qps_c.pdf) · [全部点位 CSV](results/poisson_qps_c/points.csv) |
| 25 QPS 两个混合组前沿点的逐请求对照 | [离线 Timeline](results/Timeline_25QPS.html) · [配比与复现方法](visualization/README.md#25-qps-双配置对照) |
| 39 组吞吐、TTFT、TPOT 预测误差 | [汇总图](results/accuracy/accuracy39.png) · [逐组结果](results/accuracy/accuracy39.csv) · [统计表](results/accuracy/accuracy39_summary.csv) |
| 全 H200 和混合组各自的最佳配比 | [交互图](results/af16/explorer.html) · [静态图](results/af16/pareto_af16.png) · [峰值表](results/af16/peaks.csv) |
| 限定双方 F=8，或完全固定 P4/A4/F8 | [双方 F=8](results/af16/paired_f8/explorer.html) · [相同配比](results/af16/fixed_p4a4f8/explorer.html) |
| 并发变化下的最优配置 | [各并发档对比](results/af16/by_concurrency.csv) |
| 泊松到达、批宽与吞吐 | [QPS 图](results/qps/qps_pareto.png) · [汇总](results/qps/summary.csv) · [逐批宽统计](results/qps/widths.csv) |
| FFN 用时占比 | [汇总](results/ffn/summary.csv) · [阶段拆分](results/ffn/ffn_stages.csv) · [计算方法](experiments/heterogeneous/FFN.md) |
| 单请求、解码步及逐层 FFN | [离线 Timeline](results/Timeline.html) · [操作说明](visualization/README.md) |

请先下载 HTML 文件，再用 Chrome 或 Edge 离线打开。两个页面都可以单独分享。`Timeline_25QPS.html` 对照 P4/A4/F8 和 P2/A6/F8 的调度过程，`Timeline.html` 则对照相同配比下实际批宽与人为取档的计时差异。

## 运行

建议使用 Python 3.11。在本目录打开终端，执行以下命令。

```powershell
python -m pip install -r requirements.txt
python run.py --version
python run.py --help
python run.py verify
python run.py case --af16 4 4 8 --ffn-device hpp2 --batch 128
```

`verify` 核对已有的 71 份标准 CSV。比对基准为迁移目录前保存的 V7.1 文件 SHA-256，位于 `tests/reference.json`。单个场景的输出为 JSON，查看 `metrics.tps` 可得到约 12,672.87 TPS。

完整复算和复算后的核对可使用下面两条命令。输出参数请填尚不存在的目录名，避免覆盖已有结果。

```powershell
python run.py all --output results/reproduction
python run.py verify --results results/reproduction
```

省略 `--output` 时，整套实验和分项实验写入 `results/runs/任务名_时间戳/`。单场景 `case` 默认打印摘要，可用 `--output 文件名.json` 保存明细，文件名须未被使用。画图需要系统安装微软雅黑或 Noto Sans CJK SC 等中文字体。仅重算数值时可使用 `python run.py all --no-plots`，仍会生成供核对的 CSV。推荐使用 UTF-8 终端。

### 分项复现

| 命令 | 用途 |
| --- | --- |
| `python run.py accuracy` | 39 组 H200 对齐，每组 5 轮，另存历史消融和回放明细 |
| `python run.py heterogeneous` | 16 卡配置与并发联合扫描，输出 456 个点、三种配比视图及前沿 |
| `python run.py poisson --workers 12` | 持续泊松到达，默认 29 个目标速率 × 24 种配比 × 5 个种子。单独运行，不计入历史 all 回归基准 |
| `python run.py poisson --redraw results/poisson_qps_c` | 用包含平均并发数的结果重绘前沿、分配比图册和离线页面 |
| `python run.py qps --qps 200 250 --seeds 42 --requests 128` | 固定 P4/A4/F8，使用配对泊松到达轨迹 |
| `python run.py concurrency --split 4 4 8 --counts 8 32 64 128` | 固定相同配比，改变同时到达的请求数 |
| `python run.py pareto --af16 results/af16` | 从完整的全驻留 AF16 扫描重算前沿并绘图 |
| `python run.py ffn --af16 results/af16` | 重放两组峰值与同配比对照，计算 FFN 分项耗时 |
| `python run.py timeline` | 重新采集时间线并生成可单独分享的 HTML |
| `python run.py case --deployment PD-P4TP2-D4TP2 --batch 64` | 单次 H200 仿真 |

`all` 中的异构实验已包含 19 档并发扫描和帕累托筛选。默认 QPS 扫描覆盖 28 档、3 个种子、6 个方案，共 504 轮。QPS 图只展示全 H200 和理想 HPP2 两条基线，自定义参数的结果请在 CSV 中筛选 `hpp2_custom`，其他敏感性方案也在同一表中。固定请求数实验包含末尾排空时间，不能直接视为稳态容量。

要修改 HPP2 假设，可在相应实验后添加 `--compute-efficiency 0.8 --memory-efficiency 0.8 --overlap 0.5`。自定义参数运行 `all` 时加上 `--skip-diagnostics`，因为 FFN 分解与默认时间线的对照使用固定假设。此时请按新假设分析结果，`verify` 只适用于完整的默认实验。

## 泊松到达与 QPS / C 标注

例如，标签 `260 / 95.1` 表示目标到达率每秒 260 个请求，平均有 95.1 个请求已到达且尚未完成。并发数 C 包含排队、预填充、传输、解码等阶段的请求。它随时间变化，所以平均值可有小数。它与单个副本执行时的批大小不同。

每轮把每个请求从到达到客户端完成的时间区间与统计窗 [5 s, 35 s) 取交集，累加重叠时长，除以 30 s，得到时间加权平均并发数 `c_mean`。预热阶段已到达的请求只计入窗内部分，结束时尚未完成的请求只计至窗口末。取同一配比和 QPS 下 5 个种子的中位数，图中保留一位小数。单波实验中的 C 仍指同一时刻提交的请求总数。

本次图表使用 `python run.py poisson`。旧的 `qps` 按固定请求数统计整轮，`heterogeneous` 按同时到达的请求数 C 扫描。三者使用同一组核心调度与性能模型，各自的到达模式和吞吐统计区间不同。

* 模型为 Qwen3-4B，输入 512、输出 64 token。全 H200 保留 21 种偶数配比。混合组的 P、A 使用 H200，F 为 8 张双 die HPP2，TP16，每 die 170 MiB。36 层 FP8 FFN 权重和 BF16 激活均驻留片上。A–F 仅计 Direct M2N，每个 A 副本每方向 18 GB/s，固定延迟 0 μs。异构使用理想 SOL 估算，未经实机验证。
* 目标 QPS 是单位时间的平均到达率。包含首个请求在内的相邻到达间隔独立采样自指数分布，从同一单位速率过程按 QPS 缩放。同一 QPS 与种子下，所有硬件配置共用到达时间，按各自 P、A 副本数轮询分配。活跃请求数和 batch 由调度产生。
* 预热 5 秒，统计第 5 秒起至第 35 秒前实际发出的所有 token，除以 30 秒得到整机 TPS。对这个区间到达的请求，跟踪至完成并统计 TTFT、TPOT、端到端时延均值、P95、P99。窗口后继续发请求 2 秒再排空。每个请求的 TPOT 为首末 token 时间差除以 63。横轴速度为 1000 除以平均 TPOT（ms）。每项取种子 42 至 46 的轮次统计量中位数。
* 在 5、15、25、35 秒分别记录已到达但未完成的请求数。一轮通过筛查需满足在途净增量不超过窗口到达数的 2%，且窗口输出 token 数达到窗口到达需求的 98%。若在途数与三个 10 秒分段的平均 TTFT 都逐段上升，增量门槛收紧为 0.5%。一个点至少 4/5 轮通过且目标 QPS 未超过乐观理论上界才参与前沿。上界取 P、A、F 各自最大服务率的最小值，忽略额外排队与 KV 阻塞。筛查阈值为本实验约定，不能保证长期稳态或业务时延达标。
* 三种视图分别筛选每组在 TPS/user 与 TPS 两个方向上的非支配点。相同 QPS 可对应多个硬件配比，点旁数字因此可能重复。前沿连线只用于读图。不同配比会产生略有差异的窗口边界输出，接近的数值应结合逐种子数据解读。

`results/poisson_qps_c/runs.csv` 保留每轮实际到达数、完成数、输出量、平均并发数、在途数快照、轨迹 SHA-256 和时延。`points.csv` 保留每种配置的统计量、通过轮数和筛选标志。每个视图另附 `group_frontier.csv`、`joint_frontier.csv` 和 `peaks.csv`。可单独分享离线文件 `explorer.html`，选择目标 QPS 后该档各点都会标注 QPS / C。早期的 `results/poisson` 保留原有仅标 QPS 的图表。

## 代码与数据

```text
Frontier-V7.1/
├── frontier/
│   ├── engine/           请求到达、Prefill、Attention、FFN 调度和事件队列
│   └── performance/      H200 校准、HPP2 SOL、SRAM、Direct M2N 和 KV 传输
├── experiments/
│   ├── accuracy/         实测回放、误差计算与校准工具
│   ├── heterogeneous/    16 卡实验与 FFN 用时分解
│   ├── qps/              泊松到达扫描
│   ├── concurrency/      并发数扫描
│   └── pareto/           前沿计算、静态图与交互图
├── visualization/        时间线采集、前端源码和离线 HTML 构建
├── data/                 回放输入、校准表、硬件和模型参数
├── tests/                回归测试和默认结果校验值
├── results/              本次复算的标准实验结果
├── run.py                统一入口
├── requirements.txt
└── README.md
```

- 调度从 `frontier/engine/engine.py` 的 `Engine` 开始，设备和链路计时从 `frontier/performance/performance.py` 的 `PerformanceModel` 进入。各实验复用相同的调度与计时实现。
- `data/fixtures/` 保存复现所需的请求到达、路由和实测指标。原始采集与重新拟合工具需要另外提供原始实验日志。标准实验直接使用随包数据。模型与 SRAM 参数位于 `data/config/` 和 `data/profiles/`，算子与通信参考表位于 `data/profiling/`。
- 版本标记以实验元数据中的 `model_revision = V7.1` 为准。为与历史对比表逐字节核对，保留 `v6.csv`、`v7.csv`、`v7_replay.csv` 及 `version=7` 等历史名称。它们对应消融或兼容字段，运行时无需旧版工程。许可见 [frontier/LICENSE](frontier/LICENSE)。

## 默认实验口径

- 输入 512、输出 64 token。P 是 Prefill，A 是 Decode Attention，F 是 Decode FFN。P、A 使用 H200。全 H200 组有 21 种配比，混合组固定 F 为 8 张双 die HPP2，共 3 种配比。比较硬件时优先查看固定 P4/A4/F8 的对照。
- H200 使用实测校准。HPP2 的 36 层 FP8 FFN 权重常驻，BF16 激活放在片上，每个 die 可用 170 MiB，理想场景额外预留 0 MiB。每个 A 副本每方向 18 GB/s，单跳固定延迟 0 μs。A–F 仅计 Direct M2N，无权重流式加载和 PCIe 激活搬运。P–A 的 KV 传输单独计时。
- HPP2 按实际活跃批宽计算算子和 TP 规约耗时。默认算力效率、SRAM 带宽效率、计算与访存重叠率都为 100%。HPP2 输出是理想 SOL 估算，尚未实机验证。时间线中的取档属于人为敏感性对照。
- 单波和固定请求数实验的整机 TPS 为输出 token 总数除以首请求到达到所有请求完成的秒数。持续泊松实验按 [5 s, 35 s) 窗口内输出的 token 数除以 30 秒。TPS/user 为 1000 除以平均 TPOT 毫秒数。每个请求的 TTFT 从到达到首 token，TPOT 取首 token 后的 63 个间隔的平均值。帕累托前沿同时最大化 TPS 和 TPS/user，图中连线只连接离散点。

## 开发校验

```powershell
python -B -m pytest -q -p no:cacheprovider tests
python -B -m frontier.performance.build_direct_m2n --check
```

只有额外执行浏览器自动化检查时才需要 Playwright 和 Chromium，详见 [时间线说明](visualization/README.md)。
