# Frontier V7.1 离线时间线

两个页面都内置了仿真数据。将所需的 HTML 文件保存到本地，用近期版本的 Edge 或 Chrome 打开即可。查看时无需网络、Python 或服务器。

## 25 QPS 双配置对照

[Timeline_25QPS.html](../results/Timeline_25QPS.html) 对比持续泊松前沿上的两个混合组点。左侧为 25 / 4.4（P4/A4/F8），右侧为 25 / 4.5（P2/A6/F8）。标签表示目标 QPS 和时间加权平均并发数。每轮两组共用同一条到达轨迹。

默认种子 46 的两组 TPS、TPS/user 和平均并发数分别与各自五轮中位数一致。选择“五轮中位数”只切换汇总指标，时间线始终显示所选轮次。点击“35 秒边界”可查看请求 #851 在统计窗口关闭时的输出进度。该轮两组在 5 秒和 35 秒时的累计输出差分别为 1 和 7 个 token，窗口内净差为 6 个 token，折合 0.2 TPS。

如需复现，请在 `Frontier-V7.1` 目录下执行下列命令，使用新的输出目录和文件名。采集器逐轮核对 `results/poisson_qps_c/runs.csv`，构建器读取同目录的 `points.csv` 并将五轮轨迹打包。最后一条为可选的离线界面检查，需安装 Playwright 和 Chromium。

```powershell
python -B -m visualization.poisson_pair --out results/replay_25qps
python -B visualization/pair/build.py results/replay_25qps results/replay_25qps/Timeline.html
python -B visualization/pair/verify.py results/replay_25qps/Timeline.html
```

## 固定配比的批宽计时对照

下文介绍 [Timeline.html](../results/Timeline.html)。两种计时方案共用 P4/A4/F8 配置。

## 怎样看

- **局部对照**可切换轨迹、A0 / A1 和解码步，使用放大、缩小、平移或 Ctrl + 滚轮调整窗口。点击解码色块定位到同一步号，点击预填充或 KV 色块可查看请求列表。步号按 A 副本内的执行次序从 0 开始。两种计时的批次可能随调度变化，比较时需同时核对请求编号。
- **整轮**呈现首个请求到达到最后请求结束的时段，统计当前 A 副本的延后提交。图中斜纹表示解码执行结束到实际提交之间的等待。已启动的步可和 KV 传输重叠，各轨道不能直接相加。
- **单请求**按到达时刻对齐，展示 TTFT、平均 TPOT、端到端时延和后续 63 个输出间隔。点击第 2–64 个 token 的柱子或选编号，再选择“定位原版解码步”即可回查对应步。
- **FFN 逐层服务**可选择计时方案和 1–36 层。分解条按持续时间显示该步的总体构成，各段的位置不表示执行顺序。设备服务包含算子计算、片上访存和 TP 规约，独立列出 FFN 排队与 A–F 通信。逐层表的绝对时刻单位为 ms，排队与服务耗时为 μs。
- 推荐先看 QPS 260、种子 44、A0 的步 61，再看请求 126 的等待入批和请求 14 的第 58 个 token。页内快捷按钮可以直接定位这三处。

## 数据范围

内置 QPS / 种子为 260 / 44、200 / 63、220 / 45、200 / 42 和 250 / 42。5 组轨迹各含 1 轮原版和 1 轮人为计时对照，共 1,280 条请求、4,577 个解码步、164,772 条逐层 FFN 服务记录和 81,920 个输出时间戳。每轮 128 条请求，输入 512、输出 64 token。所有组均为 P4/A4/F8，P 与 A 各 4 张 H200，F 为 8 片双 die HPP2 组成 TP16，权重全驻留，A–F 只保留 Direct M2N。H200 使用实测校准，HPP2 仍是理想 SOL 估算。这里的两条轨迹用于检验人为取档对 FFN 和端到端时延的影响。

每轮正式计时和对照使用相同的到达时间和路由。正式计时根据实际批宽计算 HPP2 算子和规约，H200 使用捕获图宽。200 / 63 的对照仅将 26–29 按 30 计时。其他组将 18–25 按 20、26–30 按 30 计时。`replay_batch.py` 只在独立的敏感性对照实例内替换设备时间，当前步的请求数和通信字节数仍按实际批宽计算。后续批次可随服务时刻改变。

## 从统一引擎生成时间线

在项目根目录运行下列命令，重新生成默认轨迹和独立页面。

```powershell
python run.py timeline
```

采集器使用 `frontier.engine.arrivals` 生成到达轨迹，通过 `Engine.for_af16` 开启 `keep_steps` 和 `keep_details`。逐层服务取自 `ffn_layers`，提交时刻取自 `commits`，输出时间取自 `tokens`，调度阻塞取自 `launch_blocks`。前端只读取导出结果。

## 单独生成和导入轨迹

以下命令要求新的输出目录和文件。显式指定 `--qps` 后，省略 `--compare` 只运行正常计时。需要对照时可选 `ffn20_30`、`high_only` 或 `ops20_30`。最后一种只改变三个算子的耗时，TP 规约仍按真实批宽计算。

```powershell
python -B -m visualization.timeline --qps 250 --seed 42 --compare ffn20_30 --out results/trace_250
python -B -m visualization.build --data results/trace_250 --json results/q250_s42.timeline.json
```

用页面的“打开数据”载入完整的 `.timeline.json` 或采集器输出的 `compact.json`。精简模式按解码步提交时刻与首个 token 的偏移复算各输出时刻，受精简数据中时间舍入影响，且缺少分段计时和逐层 FFN。导入数据只在本地内存中生效，刷新页面即可返回内置数据。

## 构建和检查

`build.py` 只使用标准库，读取 CSV 并检查每条请求的 64 个 token、每步的 36 个 FFN 层、设备和排队时间及配对到达时刻。它把 `template.html`、`styles.css`、`viewer.js` 与数据合并成单文件。可选的离线界面检查要求安装 Playwright 和 Chromium，适用于默认五组数据。

```powershell
python -B -m visualization.verify_offline results/Timeline.html --compact results/timeline/compact.json
```
