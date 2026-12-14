# 纯 8 卡 H200 的 PD 准确度

在引擎基线 `a1afa39` 的 Frontier 仓库根目录运行。下方的 `DATA` 指向示例自带的 `inputs/` 目录。

```bash
python examples/run_experiments/qwen3_4b_h200_hpp2/pd/run_pd.py --data DATA --output results/pd
```

默认使用 1210 canonical 表。复现 2026-12-09 的 1209 基线并运行 `verify.py pd` 时，显式选择归档输入：

```bash
python examples/run_experiments/qwen3_4b_h200_hpp2/pd/run_pd.py \
  --data DATA --output results/pd-archive --profile-source archive
python examples/run_experiments/qwen3_4b_h200_hpp2/verify.py pd \
  --output results/pd-archive
```

`verify.py pd` 的 `1e-6` 参考值对应 archive 基线；canonical 1210 结果不应与旧参考表直接比对。

### 1210 canonical 的 PD 数值影响

`1209 archive` 是 `inputs/profiles` 的未修正 `kernel_gap`，也是 `verify.py pd` 的 reference。`1209 corrected` 是先前 A/B 使用的修正 `kernel_gap`/CPU 表，不是 reference。下表为 5 轮中位数：

| Batch | measured TPS | 1209 archive TPS | 1209 corrected TPS | 1210 canonical TPS |
|---:|---:|---:|---:|---:|
| B16 | 2955.03 | 2006.03 | 3267.46 | 3009.09 |
| B32 | 4652.24 | 3382.06 | 5159.49 | 4766.81 |
| B64 | 6807.32 | 4803.91 | 6728.34 | 6421.42 |

`1209 corrected` 与 `1210 canonical` 的时延中位数（TTFT / TPOT / E2E，ms）：

| Batch | 1209 corrected | 1210 canonical |
|---:|---|---|
| B16 | 39.47 / 4.199 / 309.22 | 40.83 / 4.580 / 335.29 |
| B32 | 53.53 / 5.046 / 377.79 | 54.99 / 5.475 / 406.51 |
| B64 | 81.11 / 7.604 / 568.75 | 84.74 / 7.908 / 592.15 |

相对 `1209 corrected`，canonical 表降低 B16/B32 的吞吐高估，但 B64 从低误差转为吞吐低估（6421.42 vs 6807.32 TPS）。因此默认数值与旧 reference 不可混用。

复核一个指定轮次时使用独立输出目录。可以重复传入 `--run-id` 选择多轮。当前 canonical 单轮：

```bash
python examples/run_experiments/qwen3_4b_h200_hpp2/pd/run_pd.py --data DATA --output results/pd-b16-r01 --run-id PD-B16-R01 --workers 8
```

复现旧基线单轮时同样加 `--profile-source archive`：

```bash
python examples/run_experiments/qwen3_4b_h200_hpp2/pd/run_pd.py \
  --data DATA --output results/pd-b16-r01-archive --profile-source archive \
  --run-id PD-B16-R01 --workers 8
```

`requests.csv` 提供请求相对到达时间、输入输出长度、Prefill 和 Decode 副本。默认从仓库 canonical `data/profiling/` 读取 1210 H200 表；`inputs/profiles/` 只是 1209 归档副本，供 `tables.json`/`check_data.py` 和旧结果复现使用。`pd_measured.csv` 提供同轮实测吞吐，用于评分。每轮独立启动 Frontier。每端使用 2 个 TP2 副本，保留原生 vLLM V1 单副本调度、事件时序、算子估时和默认 RF 网格，仅按实测记录指定每个请求在两个阶段的服务副本。种子为 42，随机森林使用三折交叉验证。B32 参与预测和诊断，各档共用由算子 profiling 训练的模型。

`config.json` 是完整的 Frontier CLI 配置模板。新输出目录会建立独立模型缓存，各轮复用同一缓存。`--workers` 设置训练并行度。Windows 可用环境变量 `JOBLIB_TEMP_FOLDER` 指定 ASCII 临时目录。添加 `--prepare-only` 可以先生成轨迹、路由和各轮的 `command.json`。在仓库外执行脚本时可以用 `--repo` 指向仓库根目录。

| 输出文件 | 含义 |
|---|---|
| `route_pd_rounds.csv` | 逐轮实测吞吐、预测吞吐、输出 token 总数和绝对相对误差 |
| `pd_strict_grouped.csv` | 按 B 分组，对所选轮次分别取实测中位数和预测中位数，然后计算两者的绝对相对误差。完整对照中每档五轮 |
| `pd_request_audit.csv` | 逐请求核对到达、P/D 副本、512 个 Prefill token 与 64 个单 token Decode 步（首个输出在 D） |
| `PD-B*/` | 该轮的轨迹、配置、路由、原生日志及指标 |

仿真吞吐取原生 `system_metrics.json` 的 `decode_tokens_per_second`。AI Lab 的对应实测以客户端首发到最后一次 SSE 完成为窗口，单位均为输出 token/s。
