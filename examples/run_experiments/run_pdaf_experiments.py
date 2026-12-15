#!/usr/bin/env python3
"""Qwen3-4B PD-AF 一键实验脚本。

设计目标
========
1. 对当前工作树里的 ``Frontier`` 直接跑，不依赖已安装包，方便改完模拟器立即复跑。
2. 每次运行写到独立的 ``outputs/runs/<时间戳>_<commit>/``，不会覆盖旧结果。
3. 记录 git commit / dirty 状态、Python 环境、完整配置和失败原因，便于审计。
4. 支持按 profile / stage / 单个实验名筛选，支持断点续跑。
5. 运行结束自动生成 ``summary.md``，可直接作为写报告的数据底稿。

常用命令
========
    # 默认 core：8 卡并行策略 + M2N/AllReduce 通信敏感性 + HPP2 流式
    ./run_experiments.sh

    # 全量（额外包含 AF2/AF4 对照，不含 400 请求长跑）
    ./run_experiments.sh --profile full --workers 3

    # 只重跑并行策略
    ./run_experiments.sh --stage parallelism --workers 3

    # 只跑一个配置
    ./run_experiments.sh --name p4d4_tp2

    # M2N 带宽/延迟/协议敏感性
    ./run_experiments.sh --stage comm_m2n

    # DECODE_FFN SuperLink AllReduce 固定延迟敏感性
    ./run_experiments.sh --stage comm_allreduce

    # 只跑 HPP2 stream2 vs stream3
    ./run_experiments.sh --stage hpp2_memory

    # 400 请求 × 3 种子长跑（显式指定 stage）
    ./run_experiments.sh --stage poisson_long --workers 2

    # 只打印将执行的命令，不跑仿真
    ./run_experiments.sh --dry-run

注意
====
- 默认 PD-AF 实验矩阵固定为 **8 张 H200（P+D 合计）+ 8 张 HPP2（1 个 FFN
  replica，TP16 ranks）**；`--stage h200_colocated` 额外提供 8/16 卡纯 H200
  co-location 端到端基线（零 CE/KO 混用）。
- 默认短跑固定为 **Poisson QPS 250、128 请求**；`poisson_long` 为 400 请求 × 3 种子；
  `--stage online_capacity` 为 2000 请求 × 5 种子（可用 `--capacity-requests` 覆盖）。
- AF2/AF4 目前仍受 issue #6 影响：attention 按微批串行执行，overlap
  收益远小于拆分成本。默认推荐 AF1，AF 只作为 full profile 的对照点。
- M2N 默认使用 HostBounce 分段口径：``p2p_protocol=host_bounce``，
  144 Gbps 只计 IB 段，PCIe 段由 HPP2 CPU-overhead 表按层计。
- AllReduce 仍用 analytical CC 的 ring 公式；``comm_allreduce``
  只作用于 DECODE_FFN，当前只保留 SuperLink 144 Gbps 链路。
- 8 张 H200 的 P+D 总量不超过单节点，KV 固定按 NVLink 3172.5 Gbps 计；
  跨节点 KV 不在本实验矩阵内。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version as package_version
from importlib.util import find_spec

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from capacity_analysis import (
    SteadyStateWindowConfig,
    aggregate_multiseed_capacity,
    analyze_steady_state_requests,
    atomic_save_csv,
    export_online_capacity_csv,
    fmt_num as _fmt,
    md_table as _table,
    render_colocated_and_capacity_sections,
    to_float as _to_float,
)

# examples/run_experiments -> examples -> Frontier
REPO_ROOT = HERE.parents[1]
RUNS_ROOT = REPO_ROOT / "outputs" / "runs"
DEFAULT_WORKERS = 3
DEFAULT_TRAINING_THREADS = 1
DEFAULT_TIMEOUT_S = 7200
NO_GIT_SESSION_ID = uuid.uuid4().hex

# main() 会根据 --output-dir 重新绑定这些全局变量；模块级默认值只为
# --dry-run / --list 时 build_command() 能正常构造命令。
OUT_ROOT = RUNS_ROOT / "_unset" / "outputs"
METRICS_ROOT = OUT_ROOT / "qwen3_4b" / "offline_batch"
ATTEMPTS_ROOT = RUNS_ROOT / "_unset" / "attempts"
RESULTS_CSV = RUNS_ROOT / "_unset" / "sweep_results.csv"

# Used by the Ctrl-C path: running children get terminated, queued futures
# get cancelled, and the checkpoint keeps only results written before the
# interrupt.
CANCEL_EVENT = threading.Event()
_RUNNING_LOCK = threading.Lock()
_RUNNING_PROCS: set[subprocess.Popen] = set()
_GIT_LOCK = threading.Lock()

RUNTIME_MODULES = (
    "ddsketch",
    "fasteners",
    "numpy",
    "pandas",
    "plotly",
    "yaml",
    "sklearn",
    "scipy",
    "tqdm",
)

REQUIRED_DATA = [
    "data/config/models/Qwen3-4B.json",
    "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv",
    "data/profiling/compute/h200/Qwen3-4B/linear_op.csv",
    "data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv",
    "data/profiling/compute/h200/Qwen3-4B/attention.csv",
    "data/profiling/compute/h200/Qwen3-4B/attention_kernel_only.csv",
    "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv",
    "data/profiling/network/a2f_h200_to_hpp2/m2n_transfer_lut.csv",
    "data/profiling/network/hpp2_16rank/all_reduce.csv",
    "data/profiling/network/hpp2_16rank/weight_stream_lut.csv",
    "data/profiling/network/h200_prefill_to_decode_attn/kv_cache_transfer_lut.csv",
]


# ---------------------------------------------------------------------------
# 实验定义
# ---------------------------------------------------------------------------

# Fixed request policy for the redesigned 8-card matrix.
POISSON_QPS = 250.0
POISSON_REQUESTS = 128
CAPACITY_REQUESTS = 2000
CAPACITY_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)
DEFAULT_VLLM_V1_MAX_TOKENS = 16384
SCHEDULER_DEFAULT_MAX_TOKENS = {"vllm_v1": 16384, "sglang": 16384, "vllm": 4096, "lightllm": 4096}


@dataclass(frozen=True)
class Experiment:
    name: str
    stage: str
    p_rep: int
    p_tp: int
    d_rep: int
    d_tp: int
    attn_pp: int = 1
    f_rep: int = 1
    f_tp: int = 16
    af_mb: int = 1
    d_batch: int = 8
    max_tokens_in_batch: int = 16384
    num_req: int = POISSON_REQUESTS
    prefill_tokens: int = 512
    decode_tokens: int = 64
    arrival_pattern: str = "poisson"
    qps: float = POISSON_QPS
    seed: int = 42
    weight_stream_layers: int = 2
    m2n_bw_gbps: float = 144.0
    m2n_latency_ms: float = 0.0
    m2n_protocol: str = "host_bounce"
    skip_cpu_overhead: bool = False
    comm_label: str = "HostBounce_IB144G"
    cc_latency_us: float = 0.0
    cc_allreduce_scale: float = 1.0
    cc_intra_node_bandwidth_gbps: float = 2128.0
    cc_network_bandwidth_gbps: float = 144.0
    cc_model: str = "ring"
    tier: str = "core"
    note: str = ""
    sys_arch: str = "pd-af-disaggregation"
    replica_scheduler_type: str = ""
    batch_size_cap: int = 0
    decode_cuda_graph_mode: str = "none"
    capacity_group: str = ""
    hpp2_usable_memory_mb: float | None = None
    hpp2_planning_overhead_mb: float | None = None

    @property
    def h200_prefill_cards(self) -> int:
        return 0 if self.sys_arch == "co-location" else self.p_rep * self.p_tp

    @property
    def h200_decode_cards(self) -> int:
        return 0 if self.sys_arch == "co-location" else self.d_rep * self.d_tp * self.attn_pp

    @property
    def h200_total_cards(self) -> int:
        return self.p_rep * self.p_tp if self.sys_arch == "co-location" else self.h200_prefill_cards + self.h200_decode_cards

    @property
    def hpp2_total_cards(self) -> int:
        return 0 if self.sys_arch == "co-location" else self.f_rep * (self.f_tp // 2)

    @property
    def p_card_ratio(self) -> float:
        if self.sys_arch == "co-location":
            return 0.0
        return self.h200_prefill_cards / self.h200_total_cards if self.h200_total_cards else 0.0


def _add(
    cfgs: list[Experiment],
    name: str,
    stage: str,
    prefill: tuple[int, int],
    decode: tuple[int, int],
    **kwargs: Any,
) -> None:
    cfgs.append(
        Experiment(
            name=name,
            stage=stage,
            p_rep=prefill[0],
            p_tp=prefill[1],
            d_rep=decode[0],
            d_tp=decode[1],
            **kwargs,
        )
    )


# All experiments use exactly 8 H200 cards (P+D) and 8 HPP2 cards
# (one DECODE_FFN replica, TP16 ranks).  The only varying dimensions are the
# P/D split, H200 TP-vs-DP layout, HPP2 memory streaming, and communication
# sensitivity knobs.
BASE_PREFILL = (2, 2)
BASE_DECODE = (2, 2)

# name, prefill (replicas, TP), decode (replicas, TP), note
PARALLEL_SPECS: list[tuple[str, tuple[int, int], tuple[int, int], str]] = [
    ("p1d7_tp1", (1, 1), (7, 1), "1P:7D，全部 TP1；decode 侧 7 个 replica"),
    ("p2d6_tp1", (2, 1), (6, 1), "2P:6D，全部 TP1"),
    ("p2d6_tp2", (1, 2), (3, 2), "2P:6D，P/D 各自 TP2"),
    ("p3d5_tp1", (3, 1), (5, 1), "3P:5D，全部 TP1"),
    ("p4d4_tp1", (4, 1), (4, 1), "4P:4D，全部 TP1；DP 优先"),
    ("p4d4_tp2", (2, 2), (2, 2), "4P:4D，P/D 各自 TP2；基准拓扑"),
    ("p4d4_tp4", (1, 4), (1, 4), "4P:4D，P/D 各自 TP4；TP 优先"),
    ("p4d4_ptp4_dtp2", (1, 4), (2, 2), "4P:4D，P TP4 + D 2×TP2"),
    ("p4d4_ptp2_dtp4", (2, 2), (1, 4), "4P:4D，P 2×TP2 + D TP4"),
    ("p5d3_tp1", (5, 1), (3, 1), "5P:3D，全部 TP1"),
    ("p6d2_tp1", (6, 1), (2, 1), "6P:2D，全部 TP1"),
    ("p6d2_tp2", (3, 2), (1, 2), "6P:2D，P/D 各自 TP2"),
    ("p7d1_tp1", (7, 1), (1, 1), "7P:1D，全部 TP1；prefill 侧 7 个 replica"),
]

# name, protocol, IB Gbps, latency ms, skip CPU overhead, label
M2N_SPECS: list[tuple[str, str, float, float, bool, str]] = [
    ("m2n_hostbounce_144_lat0us", "host_bounce", 144.0, 0.0, False, "HostBounce_IB144G"),
    ("m2n_hostbounce_100_lat0us", "host_bounce", 100.0, 0.0, False, "HostBounce_100G"),
    ("m2n_hostbounce_50_lat0us", "host_bounce", 50.0, 0.0, False, "HostBounce_50G"),
    ("m2n_hostbounce_144_lat20us", "host_bounce", 144.0, 0.020, False, "HostBounce_IB144G"),
    ("m2n_hostbounce_144_lat50us", "host_bounce", 144.0, 0.050, False, "HostBounce_IB144G"),
]

# name, intra-node Gbps, model, time scale, latency us
ALLREDUCE_SPECS: list[tuple[str, float, str, float, float]] = [
    ("ar_superlink_ring_lat0us", 144.0, "ring", 1.0, 0.0),
    ("ar_superlink_ring_lat5us", 144.0, "ring", 1.0, 5.0),
    ("ar_superlink_ring_lat20us", 144.0, "ring", 1.0, 20.0),
]

# name, streamed layers, note
MEMORY_SPECS: list[tuple[str, int, str]] = [
    ("mem_stream2_p4d4_tp2", 2, "HPP2 最小可行流式层数；默认"),
    ("mem_stream3_p4d4_tp2", 3, "多流一层，比较 FFN residence"),
]

# Opt-in architectural upper-bound study (--stage direct_m2n):
# removes weight streaming (Items 1-2) and HostBounce PCIe activation bounce (Item 3),
# while sweeping M2N bandwidth (9/18/36 GB/s = 72/144/288 Gbps) and per-hop fixed
# startup latency (Item 5: 0..20 us/hop). Keeps default 170 MiB / stream2 guard intact
# by using the explicit diagnostic relaxed SRAM override (192 MiB usable, 10 MiB overhead).
# name, protocol, bw_gbps, lat_ms, skip_cpu, comm_label, note
DIRECT_M2N_SPECS: list[tuple[str, str, float, float, bool, str, str]] = [
    (
        "direct_m2n_full_sram_keep_pcie_144",
        "host_bounce",
        144.0,
        0.0,
        False,
        "FullSRAM_PCIeAct_18GBs",
        "消融 S2：全 SRAM 常驻（去两层权重流式），保留 PCIe 激活搬运，18 GB/s",
    ),
    (
        "direct_m2n_full_sram_keep_pcie_288",
        "host_bounce",
        288.0,
        0.0,
        False,
        "FullSRAM_PCIeAct_36GBs",
        "消融 S2：全 SRAM 常驻（去两层权重流式），保留 PCIe 激活搬运，36 GB/s",
    ),
    (
        "direct_m2n_72_lat0us",
        "rdma",
        72.0,
        0.0,
        True,
        "DirectM2N_9GBs_0us",
        "S3 去前三项（endpoint=0）：全 SRAM + Direct M2N，9 GB/s，0 us/hop",
    ),
    (
        "direct_m2n_144_lat0us",
        "rdma",
        144.0,
        0.0,
        True,
        "DirectM2N_18GBs_0us",
        "S3 去前三项（endpoint=0）：全 SRAM + Direct M2N，18 GB/s，0 us/hop",
    ),
    (
        "direct_m2n_144_lat2us",
        "rdma",
        144.0,
        0.002,
        True,
        "DirectM2N_18GBs_2us",
        "S3 去前三项 + 第 5 项延迟扫描：18 GB/s，2 us/hop（+0.144 ms/step）",
    ),
    (
        "direct_m2n_144_lat5us",
        "rdma",
        144.0,
        0.005,
        True,
        "DirectM2N_18GBs_5us",
        "S3 去前三项 + 第 5 项延迟扫描：18 GB/s，5 us/hop（+0.360 ms/step）",
    ),
    (
        "direct_m2n_144_lat10us",
        "rdma",
        144.0,
        0.010,
        True,
        "DirectM2N_18GBs_10us",
        "S3 去前三项 + 第 5 项延迟扫描：18 GB/s，10 us/hop（+0.720 ms/step）",
    ),
    (
        "direct_m2n_144_lat15us",
        "rdma",
        144.0,
        0.015,
        True,
        "DirectM2N_18GBs_15us",
        "S3 去前三项 + 第 5 项延迟扫描：18 GB/s，15 us/hop（+1.080 ms/step）",
    ),
    (
        "direct_m2n_144_lat20us",
        "rdma",
        144.0,
        0.020,
        True,
        "DirectM2N_18GBs_20us",
        "S3 去前三项 + 第 5 项延迟扫描：18 GB/s，20 us/hop（+1.440 ms/step）",
    ),
    (
        "direct_m2n_288_lat0us",
        "rdma",
        288.0,
        0.0,
        True,
        "DirectM2N_36GBs_0us",
        "S3 去前三项（endpoint=0）：全 SRAM + Direct M2N，36 GB/s，0 us/hop",
    ),
    (
        "direct_m2n_288_lat2us",
        "rdma",
        288.0,
        0.002,
        True,
        "DirectM2N_36GBs_2us",
        "S3 去前三项 + 第 5 项延迟扫描：36 GB/s，2 us/hop（+0.144 ms/step）",
    ),
    (
        "direct_m2n_288_lat5us",
        "rdma",
        288.0,
        0.005,
        True,
        "DirectM2N_36GBs_5us",
        "S3 去前三项 + 第 5 项延迟扫描：36 GB/s，5 us/hop（+0.360 ms/step）",
    ),
    (
        "direct_m2n_288_lat10us",
        "rdma",
        288.0,
        0.010,
        True,
        "DirectM2N_36GBs_10us",
        "S3 去前三项 + 第 5 项延迟扫描：36 GB/s，10 us/hop（+0.720 ms/step）",
    ),
    (
        "direct_m2n_288_lat15us",
        "rdma",
        288.0,
        0.015,
        True,
        "DirectM2N_36GBs_15us",
        "S3 去前三项 + 第 5 项延迟扫描：36 GB/s，15 us/hop（+1.080 ms/step）",
    ),
    (
        "direct_m2n_288_lat20us",
        "rdma",
        288.0,
        0.020,
        True,
        "DirectM2N_36GBs_20us",
        "S3 去前三项 + 第 5 项延迟扫描：36 GB/s，20 us/hop（+1.440 ms/step）",
    ),
]

# Eight fixed 8-card regression cases; all use the default communication
# profile so before/after publishes have one consistent bandwidth signature.
CALIBRATION8_NAMES = {
    "p4d4_tp1",
    "p4d4_tp2",
    "p4d4_tp4",
    "p4d4_ptp4_dtp2",
    "p2d6_tp1",
    "p2d6_tp2",
    "p6d2_tp2",
    "mem_stream3_p4d4_tp2",
}


H200_COLOCATED_SPECS: list[tuple[str, int, int, int, str]] = [
    ("h200_coloc_8x_tp1", 8, 1, 128, "纯 H200 8 卡 co-location，8×TP1"),
    ("h200_coloc_4x_tp2", 4, 2, 128, "纯 H200 8 卡 co-location，4×TP2 基准"),
    ("h200_coloc_2x_tp4", 2, 4, 128, "纯 H200 8 卡 co-location，2×TP4"),
    ("h200_coloc_1x_tp8", 1, 8, 128, "纯 H200 8 卡 co-location，1×TP8"),
    ("h200_coloc_4x_tp2_bs8", 4, 2, 8, "纯 H200 8 卡 4×TP2，batch_cap=8"),
    ("h200_coloc_4x_tp2_bs16", 4, 2, 16, "纯 H200 8 卡 4×TP2，batch_cap=16"),
    ("h200_coloc_4x_tp2_bs32", 4, 2, 32, "纯 H200 8 卡 4×TP2，batch_cap=32"),
    ("h200_coloc_16card_8x_tp2", 8, 2, 128, "纯 H200 16 卡对照，8×TP2"),
    ("h200_coloc_16card_2x_tp8", 2, 8, 128, "纯 H200 16 卡对照，2×TP8"),
]

ONLINE_CAPACITY_PDAF_SPECS: list[tuple[str, tuple[int, int], tuple[int, int], str]] = [
    ("p4d4_tp2", (2, 2), (2, 2), "4P:4D TP2 多种子稳态容量"),
    ("p4d4_tp1", (4, 1), (4, 1), "4P:4D TP1 多种子稳态容量"),
    ("p2d6_tp1", (2, 1), (6, 1), "2P:6D TP1 多种子稳态容量"),
]


def _add_colocated(
    cfgs: list[Experiment], name: str, stage: str, rep: int, tp: int, *, batch_cap: int = 128, **kwargs: Any
) -> None:
    sched = kwargs.pop("replica_scheduler_type", "vllm")
    cfgs.append(
        Experiment(
            name=name, stage=stage, p_rep=rep, p_tp=tp, d_rep=0, d_tp=0, f_rep=0, f_tp=0,
            d_batch=batch_cap, weight_stream_layers=0, m2n_bw_gbps=0.0, m2n_protocol="none",
            skip_cpu_overhead=True, comm_label="H200_NVLink_2984G",
            cc_intra_node_bandwidth_gbps=2984.0, cc_network_bandwidth_gbps=292.8,
            sys_arch="co-location", replica_scheduler_type=sched,
            batch_size_cap=batch_cap, decode_cuda_graph_mode="none", **kwargs,
        )
    )


def build_all_configs(capacity_requests: int = CAPACITY_REQUESTS) -> list[Experiment]:
    cfgs: list[Experiment] = []

    # 1) H200 parallelism: P/D split, TP vs DP replicas.
    for name, prefill, decode, note in PARALLEL_SPECS:
        _add(
            cfgs,
            name,
            "parallelism",
            prefill,
            decode,
            note=note,
            tier="core",
        )

    # AF2/AF4 are kept as secondary pipeline-depth comparisons only.
    for af in (2, 4):
        _add(
            cfgs,
            f"p4d4_tp2_af{af}",
            "parallelism",
            BASE_PREFILL,
            BASE_DECODE,
            af_mb=af,
            tier="full",
            note=f"AF{af} 对照；attention 按微批串行，当前不是加速项",
        )

    # 2) M2N communication sensitivity on the base topology.
    for name, protocol, bandwidth, latency_ms, skip_cpu, label in M2N_SPECS:
        _add(
            cfgs,
            name,
            "comm_m2n",
            BASE_PREFILL,
            BASE_DECODE,
            m2n_bw_gbps=bandwidth,
            m2n_latency_ms=latency_ms,
            m2n_protocol=protocol,
            skip_cpu_overhead=skip_cpu,
            comm_label=label,
            tier="core",
        )

    # 3) DECODE_FFN AllReduce sensitivity: SuperLink ring latency only.
    for name, bandwidth, model, scale, latency_us in ALLREDUCE_SPECS:
        _add(
            cfgs,
            name,
            "comm_allreduce",
            BASE_PREFILL,
            BASE_DECODE,
            cc_intra_node_bandwidth_gbps=bandwidth,
            cc_model=model,
            cc_allreduce_scale=scale,
            cc_latency_us=latency_us,
            tier="core",
            note=f"ring all-reduce；intra-node {bandwidth:g} Gbps",
        )

    # 4) HPP2 SRAM/weight-streaming strategy at the same topology.
    for name, streamed, note in MEMORY_SPECS:
        _add(
            cfgs,
            name,
            "hpp2_memory",
            BASE_PREFILL,
            BASE_DECODE,
            weight_stream_layers=streamed,
            tier="core",
            note=note,
        )

    # 4b) Opt-in Full-SRAM + Direct-M2N (zero weight-stream & PCIe endpoint) sensitivity.
    for name, protocol, bandwidth, latency_ms, skip_cpu, label, note in DIRECT_M2N_SPECS:
        _add(
            cfgs,
            name,
            "direct_m2n",
            BASE_PREFILL,
            BASE_DECODE,
            weight_stream_layers=0,
            m2n_bw_gbps=bandwidth,
            m2n_latency_ms=latency_ms,
            m2n_protocol=protocol,
            skip_cpu_overhead=skip_cpu,
            comm_label=label,
            tier="direct_m2n",
            hpp2_usable_memory_mb=192.0,
            hpp2_planning_overhead_mb=10.0,
            note=note,
        )

    # 5) Pure H200 co-location end-to-end baselines (explicit --stage h200_colocated).
    for name, rep, tp, batch_cap, note in H200_COLOCATED_SPECS:
        _add_colocated(cfgs, name, "h200_colocated", rep, tp, batch_cap=batch_cap, tier="baseline", note=note)

    # 6) Long Poisson run for quick 3-seed check; explicit stage only.
    for seed in (1, 2, 3):
        _add(
            cfgs,
            f"long_p4d4_tp2_qps250_req400_seed{seed}",
            "poisson_long",
            BASE_PREFILL,
            BASE_DECODE,
            num_req=400,
            seed=seed,
            tier="long",
            note="400 请求 × 3 种子；仅 --stage poisson_long 或显式 --name",
        )

    # 7) Multi-seed steady-state online capacity (>=5 seeds x >=2000 req; opt-in).
    for group_name, prefill, decode, note in ONLINE_CAPACITY_PDAF_SPECS:
        for seed in CAPACITY_SEEDS:
            _add(
                cfgs, f"cap_{group_name}_qps250_seed{seed}", "online_capacity", prefill, decode,
                num_req=capacity_requests, seed=seed, tier="capacity", note=note, capacity_group=group_name,
            )
    for seed in CAPACITY_SEEDS:
        _add_colocated(
            cfgs, f"cap_h200_coloc_4x_tp2_qps250_seed{seed}", "online_capacity", 4, 2,
            batch_cap=128, num_req=capacity_requests, seed=seed, tier="capacity",
            note="纯 H200 4×TP2 多种子稳态容量", capacity_group="h200_coloc_4x_tp2",
        )

    return cfgs


PROFILE_STAGES = {
    "smoke": {"parallelism", "comm_m2n"},
    "core": {"parallelism", "comm_m2n", "comm_allreduce", "hpp2_memory"},
    "full": {"parallelism", "comm_m2n", "comm_allreduce", "hpp2_memory"},
}

SMOKE_NAMES = {
    "p4d4_tp2",
    "p4d4_tp4",
    "p2d6_tp1",
    "m2n_hostbounce_144_lat0us",
    "m2n_hostbounce_100_lat0us",
}


# ---------------------------------------------------------------------------
# 命令与指标
# ---------------------------------------------------------------------------


def _append_arrival_and_cpu_flags(cmd: list[str], exp: Experiment) -> list[str]:
    if exp.arrival_pattern == "burst":
        cmd.extend(["--interval_generator_config_type", "static", "--static_request_interval_generator_config_seed", str(exp.seed)])
    elif exp.arrival_pattern == "poisson":
        cmd.extend([
            "--interval_generator_config_type", "poisson",
            "--poisson_request_interval_generator_config_qps", str(exp.qps),
            "--poisson_request_interval_generator_config_seed", str(exp.seed),
            "--offline_use_generated_request_arrivals",
        ])
    else:
        raise ValueError(f"unknown arrival_pattern={exp.arrival_pattern!r}")
    if exp.skip_cpu_overhead:
        cmd.append("--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling")
    else:
        cmd.append("--no-random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling")
        if exp.sys_arch == "pd-af-disaggregation":
            if exp.weight_stream_layers == 0:
                # Do not leave the kernel-only table unset: the predictor would
                # auto-discover the new H200 canonical table and add host time only
                # in the non-streaming arm. H200 TP8 does not match this TP16 table,
                # so H200 host terms remain zero.
                cpu_table = (
                    "./data/profiling/cpu_overhead/hpp2_16rank/{MODEL}/"
                    "cpu_overheads_kernel_only.csv"
                )
            elif exp.weight_stream_layers in (1, 2, 3):
                cpu_table = (
                    "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/"
                    f"cpu_overheads_kernel_only_stream{exp.weight_stream_layers}.csv"
                )
            else:
                raise ValueError(
                    "weight_stream_layers must be 0, 1, 2, or 3; "
                    f"got {exp.weight_stream_layers}"
                )
            cmd.extend(
                [
                    "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
                    cpu_table,
                ]
            )
    return cmd


def _build_colocated_command(
    exp: Experiment,
    metrics_output_dir: Path | None,
    training_threads: int,
    cache_dir: Path | None,
) -> list[str]:
    sched = (exp.replica_scheduler_type or "vllm").lower()
    cap = exp.batch_size_cap if exp.batch_size_cap > 0 else 128
    cmd = [
        sys.executable, "-m", "frontier.main", "--simulation_mode", "offline", "--sys_arch", "co-location",
        "--cluster_config_num_replicas", str(exp.p_rep), "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_tensor_parallel_size", str(exp.p_tp), "--replica_config_moe_tensor_parallel_size", str(exp.p_tp),
        "--replica_config_moe_expert_parallel_size", "1", "--replica_config_total_expert_num", "1", "--replica_config_router_topk", "1",
        "--replica_config_device", "h200", "--replica_config_network_device", "h200_dgx", "--replica_config_memory_margin_fraction", "0.2",
        "--decode_cuda_graph_mode", exp.decode_cuda_graph_mode, "--replica_scheduler_config_type", sched,
        f"--{sched}_scheduler_config_max_tokens_in_batch", str(exp.max_tokens_in_batch),
        f"--{sched}_scheduler_config_batch_size_cap", str(cap), f"--{sched}_scheduler_config_block_size", "16",
        "--cc_backend_config_type", "analytical",
        "--analytical_cc_backend_config_intra_node_bandwidth_gbps", str(exp.cc_intra_node_bandwidth_gbps),
        "--analytical_cc_backend_config_network_bandwidth_gbps", str(exp.cc_network_bandwidth_gbps),
        "--analytical_cc_backend_config_network_latency_us", str(exp.cc_latency_us),
        "--analytical_cc_backend_config_all_reduce_time_scale", str(exp.cc_allreduce_scale),
        "--replica_config_model_name", "Qwen3-4B", "--replica_config_moe_routing_distribution_type", "balanced", "--replica_config_moe_routing_seed", "42",
        "--request_generator_config_type", "synthetic", "--synthetic_request_generator_config_num_requests", str(exp.num_req),
        "--synthetic_request_generator_config_seed", str(exp.seed), "--length_generator_config_type", "fixed",
        "--fixed_request_length_generator_config_prefill_tokens", str(exp.prefill_tokens),
        "--fixed_request_length_generator_config_decode_tokens", str(exp.decode_tokens),
        "--fixed_request_length_generator_config_seed", str(exp.seed),
        "--random_forrest_execution_time_predictor_config_k_fold_cv_splits", "3",
        "--random_forrest_execution_time_predictor_config_num_training_job_threads", str(training_threads),
        "--metrics_config_output_dir", str(metrics_output_dir or OUT_ROOT),
        "--metrics_config_cache_dir", str(cache_dir or (OUT_ROOT.parent / "predictor_cache")),
        "--metrics_config_run_id", exp.name, "--metrics_config_write_metrics", "--metrics_config_store_request_metrics",
        "--metrics_config_store_batch_metrics", "--metrics_config_store_token_completion_metrics",
        "--metrics_config_store_utilization_metrics", "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace", "--no-metrics_config_write_json_trace", "--log_level", "warning",
    ]
    if sched == "vllm_v1":
        cmd.extend(["--vllm_v1_scheduler_config_long_prefill_token_threshold", "64", "--vllm_v1_scheduler_config_enable_chunked_prefill"])
    elif sched == "sglang":
        cmd.append("--no-sglang_scheduler_config_enable_chunked_prefill")
    return _append_arrival_and_cpu_flags(cmd, exp)


def build_command(
    exp: Experiment,
    metrics_output_dir: Path | None = None,
    training_threads: int = DEFAULT_TRAINING_THREADS,
    cache_dir: Path | None = None,
) -> list[str]:
    if exp.sys_arch == "co-location":
        return _build_colocated_command(exp, metrics_output_dir, training_threads, cache_dir)
    cmd = [
        sys.executable,
        "-m",
        "frontier.main",
        "--simulation_mode",
        "offline",
        "--sys_arch",
        "pd-af-disaggregation",
        "--no-enable_parallel_clusters",
        "--cluster_config_prefill_cluster_num_replicas",
        str(exp.p_rep),
        "--cluster_config_decode_attn_cluster_num_replicas",
        str(exp.d_rep),
        "--cluster_config_decode_ffn_cluster_num_replicas",
        str(exp.f_rep),
        "--cluster_config_decode_attn_af_pipeline_num_micro_batch",
        str(exp.af_mb),
        "--cluster_config_decode_ffn_af_pipeline_num_micro_batch",
        str(exp.af_mb),
        "--cluster_config_decode_attn_micro_batch_size",
        str(exp.d_batch),
        # PREFILL
        "--cluster_config_prefill_replica_config_num_pipeline_stages",
        "1",
        "--cluster_config_prefill_replica_config_attn_tensor_parallel_size",
        str(exp.p_tp),
        "--cluster_config_prefill_replica_config_moe_tensor_parallel_size",
        str(exp.p_tp),
        "--cluster_config_prefill_replica_config_moe_expert_parallel_size",
        "1",
        "--cluster_config_prefill_replica_config_total_expert_num",
        "1",
        "--cluster_config_prefill_replica_config_router_topk",
        "1",
        "--cluster_config_prefill_replica_config_device",
        "h200",
        "--cluster_config_prefill_replica_config_network_device",
        "h200_dgx",
        "--cluster_config_prefill_replica_config_memory_margin_fraction",
        "0.2",
        # DECODE_ATTN
        "--cluster_config_decode_attn_replica_config_attn_tensor_parallel_size",
        str(exp.d_tp),
        "--cluster_config_decode_attn_replica_config_num_pipeline_stages",
        str(exp.attn_pp),
        "--cluster_config_decode_attn_replica_config_device",
        "h200",
        "--cluster_config_decode_attn_replica_config_network_device",
        "h200_dgx",
        "--cluster_config_decode_attn_replica_config_memory_margin_fraction",
        "0.2",
        # DECODE_FFN
        "--cluster_config_decode_ffn_replica_config_num_pipeline_stages",
        "1",
        "--cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size",
        str(exp.f_tp),
        "--cluster_config_decode_ffn_replica_config_moe_expert_parallel_size",
        "1",
        "--cluster_config_decode_ffn_replica_config_total_expert_num",
        "1",
        "--cluster_config_decode_ffn_replica_config_router_topk",
        "1",
        "--cluster_config_decode_ffn_replica_config_device",
        "hpp2",
        "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers",
        str(exp.weight_stream_layers),
        "--cluster_config_decode_ffn_replica_config_network_device",
        "hpp2_16rank",
        "--cluster_config_decode_ffn_replica_config_memory_margin_fraction",
        "0.0",
    ]
    if exp.hpp2_usable_memory_mb is not None:
        cmd.extend([
            "--cluster_config_decode_ffn_replica_config_usable_memory_mb",
            str(exp.hpp2_usable_memory_mb),
        ])
    if exp.hpp2_planning_overhead_mb is not None:
        cmd.extend([
            "--cluster_config_decode_ffn_replica_config_planning_overhead_mb",
            str(exp.hpp2_planning_overhead_mb),
        ])
    cmd.extend([
        # Schedulers
        "--cluster_config_prefill_replica_scheduler_config_type",
        "vllm_v1",
        "--cluster_config_prefill_replica_scheduler_config_max_tokens_in_batch",
        str(exp.max_tokens_in_batch),
        "--cluster_config_decode_attn_replica_scheduler_config_type",
        "vllm_v1",
        "--cluster_config_decode_attn_replica_scheduler_config_max_tokens_in_batch",
        str(exp.max_tokens_in_batch),
        "--cluster_config_decode_ffn_replica_scheduler_config_type",
        "orca",
        # Communication
        "--cc_backend_config_type",
        "analytical",
        "--m2n_transfer_config_type",
        "analytical",
        "--kv_cache_transfer_config_type",
        "analytical",
        "--analytical_m2_n_transfer_config_memory_bandwidth_gbps",
        str(exp.m2n_bw_gbps),
        "--analytical_m2_n_transfer_config_network_latency_ms",
        str(exp.m2n_latency_ms),
        "--analytical_m2_n_transfer_config_p2p_protocol",
        exp.m2n_protocol,
        "--no-analytical_m2_n_transfer_config_enable_p2p_optimization",
        "--analytical_kv_cache_transfer_config_network_bandwidth_gbps",
        "3172.5",
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        "0.0208",
        "--analytical_kv_cache_transfer_config_transfer_protocol",
        "nvlink",
        "--analytical_cc_backend_config_intra_node_bandwidth_gbps",
        "2984.0",
        "--analytical_cc_backend_config_network_bandwidth_gbps",
        "292.8",
        "--analytical_cc_backend_config_network_latency_us",
        "0.0",
        "--analytical_cc_backend_config_all_reduce_time_scale",
        "1.0",
        # DECODE_FFN uses the 18 GB/s HPP2 profile.  The global 2984 Gbps
        # remains the H200 cluster setting; the FFN-specific override must
        # match the all_reduce.csv ring table (die2die 266 GB/s = 2128 Gbps).
        "--cluster_config_decode_ffn_cc_backend_config_intra_node_bandwidth_gbps",
        str(exp.cc_intra_node_bandwidth_gbps),
        "--cluster_config_decode_ffn_cc_backend_config_network_bandwidth_gbps",
        str(exp.cc_network_bandwidth_gbps),
        # AllReduce sensitivity is HPP2 FFN-specific: keep attention/prefill
        # all-reduce at the ring/zero-latency baseline.
        "--cluster_config_decode_ffn_cc_backend_config_network_latency_us",
        str(exp.cc_latency_us),
        "--cluster_config_decode_ffn_cc_backend_config_all_reduce_time_scale",
        str(exp.cc_allreduce_scale),
        # Model / routing
        "--replica_config_model_name",
        "Qwen3-4B",
        "--replica_config_moe_routing_distribution_type",
        "balanced",
        "--replica_config_moe_routing_seed",
        "42",
        # Workload
        "--request_generator_config_type",
        "synthetic",
        "--synthetic_request_generator_config_num_requests",
        str(exp.num_req),
        "--synthetic_request_generator_config_seed",
        str(exp.seed),
        "--length_generator_config_type",
        "fixed",
        "--fixed_request_length_generator_config_prefill_tokens",
        str(exp.prefill_tokens),
        "--fixed_request_length_generator_config_decode_tokens",
        str(exp.decode_tokens),
        "--fixed_request_length_generator_config_seed",
        str(exp.seed),
        "--random_forrest_execution_time_predictor_config_k_fold_cv_splits",
        "3",
        "--random_forrest_execution_time_predictor_config_num_training_job_threads",
        str(training_threads),
        # PD-AF rejects any existing kernel_gap table. The canonical
        # Qwen3-4B H200 table is for CO/PD; use an empty path here.
        "--random_forrest_execution_time_predictor_config_kernel_gap_input_file",
        "",
        # The canonical CUDA_EVENT CPU table carries forward_launch, which
        # PD-AF rejects; keep the kernel-only table and disable this one.
        "--random_forrest_execution_time_predictor_config_cpu_overhead_input_file",
        "",
        # Metrics
        "--metrics_config_output_dir",
        str(metrics_output_dir or OUT_ROOT),
        "--metrics_config_cache_dir",
        str(cache_dir or (OUT_ROOT.parent / "predictor_cache")),
        "--metrics_config_run_id",
        exp.name,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--metrics_config_store_batch_metrics",
        "--metrics_config_store_token_completion_metrics",
        "--metrics_config_store_utilization_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--log_level",
        "warning",
    ])

    return _append_arrival_and_cpu_flags(cmd, exp)


def _deep_get(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


class IncompleteRunError(RuntimeError):
    """The simulator exited successfully but did not finish every request."""


def _resolve_effective_max_tokens(
    system: dict[str, Any], run_config: dict[str, Any] | None, exp: Experiment
) -> tuple[float, float, float]:
    def _pos_int(v: Any) -> int | None:
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v > 0 else None

    eff = system.get("effective_replica_scheduler_configs") or _deep_get(
        system, "system_architecture_info.effective_replica_scheduler_configs"
    )

    def _from_eff(names: tuple[str, ...]) -> int | None:
        if isinstance(eff, dict):
            for n in names:
                e = eff.get(n) or eff.get(n.lower())
                if isinstance(e, dict) and _pos_int(e.get("max_tokens_in_batch")) is not None:
                    return _pos_int(e.get("max_tokens_in_batch"))
        return None

    base_sched = _deep_get(run_config, "cluster_config.replica_scheduler_config") if isinstance(run_config, dict) else None
    base_max = _pos_int(base_sched.get("max_tokens_in_batch")) if isinstance(base_sched, dict) else None
    fallback = _pos_int(exp.max_tokens_in_batch) or DEFAULT_VLLM_V1_MAX_TOKENS
    nan = float("nan")

    if exp.sys_arch == "co-location":
        mono = _from_eff(("MONOLITHIC", "COLOCATED")) or base_max or fallback
        return nan, nan, mono

    def _role(prefix: str, names: tuple[str, ...]) -> int:
        val = _from_eff(names)
        if val is not None:
            return val
        if isinstance(run_config, dict):
            ov = _pos_int(_deep_get(run_config, f"cluster_config.{prefix}_replica_scheduler_config_max_tokens_in_batch"))
            if ov is not None:
                return ov
            rtype = str(_deep_get(run_config, f"cluster_config.{prefix}_replica_scheduler_config_type") or "").lower()
            if base_max is not None and (not rtype or rtype in SCHEDULER_DEFAULT_MAX_TOKENS):
                return base_max
            if rtype in SCHEDULER_DEFAULT_MAX_TOKENS:
                return SCHEDULER_DEFAULT_MAX_TOKENS[rtype]
        return fallback

    return _role("prefill", ("PREFILL",)), _role("decode_attn", ("DECODE_ATTN",)), nan


def extract_metrics(
    exp: Experiment,
    metrics_root: Path | None = None,
    window_config: SteadyStateWindowConfig | None = None,
) -> dict[str, Any] | None:
    base = (metrics_root or METRICS_ROOT) / exp.name
    sys_path = base / "system_metrics.json"
    req_path = base / "request_metrics.csv"
    if not sys_path.exists() or not req_path.exists():
        return None

    with sys_path.open(encoding="utf-8") as f:
        system = json.load(f)
    with req_path.open(encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    def mean_col(key: str) -> float:
        vals: list[float] = []
        for request in requests:
            text = request.get(key)
            if text in (None, ""):
                continue
            try:
                value = float(text)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                vals.append(value)
        return sum(vals) / len(vals) if vals else float("nan")

    def numeric(value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise IncompleteRunError(f"{label} is not numeric: {value!r}")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise IncompleteRunError(f"{label} is not finite: {value!r}")
        return parsed

    def stat_section(name: str, required_keys: tuple[str, ...], required: bool) -> dict[str, Any]:
        section = system.get(name)
        if not isinstance(section, dict):
            if required:
                raise IncompleteRunError(f"{name} missing")
            return {}
        if "error" in section:
            if required:
                raise IncompleteRunError(f"{name} error: {section.get('error')}")
            return {}
        for key in required_keys:
            numeric(section.get(key), f"{name}.{key}")
        return section

    def stat(section: dict[str, Any], key: str) -> float:
        try:
            return numeric(section.get(key), key)
        except IncompleteRunError:
            return float("nan")

    sim = system.get("simulation_metadata", {})
    preempt = system.get("preemption_statistics", {})

    total_raw = sim.get("total_requests")
    completed_raw = sim.get("completed_requests")
    if total_raw is None or completed_raw is None:
        raise IncompleteRunError(
            "simulation_metadata missing total_requests/completed_requests"
        )
    total_requests = int(total_raw)
    completed_requests = int(completed_raw)
    if total_requests != exp.num_req:
        raise IncompleteRunError(
            f"simulated {total_requests} requests, expected {exp.num_req}"
        )
    if completed_requests != exp.num_req:
        raise IncompleteRunError(
            f"completed {completed_requests}/{exp.num_req} requests"
        )

    ttft = stat_section("ttft_statistics", ("mean",), required=True)
    tpot_required = exp.decode_tokens > 1
    tpot = stat_section("tpot_statistics", ("mean",), required=tpot_required)
    e2e = stat_section("request_e2e_time_statistics", ("mean",), required=True)
    tp = stat_section(
        "throughput_metrics",
        (
            "total_duration_ms",
            "requests_per_second",
            "tokens_per_second",
            "decode_tokens_per_second",
        ),
        required=True,
    )
    ttft_mean_ms = stat(ttft, "mean")
    prefill_request_mean = mean_col("prefill_e2e_time")
    # Frontier defines both prefill_e2e_time and ttft as prefill_completed_at - arrived_at.
    if (
        (not math.isfinite(prefill_request_mean) or prefill_request_mean <= 0)
        and exp.prefill_tokens > 0
        and math.isfinite(ttft_mean_ms)
        and ttft_mean_ms > 0
    ):
        req_ttft = mean_col("ttft")
        if math.isfinite(req_ttft) and req_ttft > 0:
            prefill_request_mean = req_ttft

    request_time_scale = 1.0
    if (
        math.isfinite(prefill_request_mean)
        and prefill_request_mean > 0
        and math.isfinite(ttft_mean_ms)
        and ttft_mean_ms > 0
        and prefill_request_mean < ttft_mean_ms / 100.0
    ):
        request_time_scale = 1000.0
    prefill_e2e_mean_ms = prefill_request_mean * request_time_scale
    if (
        exp.prefill_tokens > 0
        and math.isfinite(ttft_mean_ms)
        and ttft_mean_ms > 0
        and (not math.isfinite(prefill_e2e_mean_ms) or prefill_e2e_mean_ms <= 0)
    ):
        raise IncompleteRunError(
            f"prefill_e2e_mean_ms resolved to {prefill_e2e_mean_ms!r} while ttft_mean_ms={ttft_mean_ms:.3f}ms"
        )

    m2n = system.get("m2n_transfer_statistics", {})
    kv = system.get("kv_cache_transfer_statistics", {})
    af = system.get("af_pipeline_overlap_statistics", {})

    # 缺测写 NaN（CSV 中为 NA），绝不写假 0；兼容 avg_memory_usage_percent 与 MONOLITHIC。
    util = system.get("cluster_utilization") or system.get("utilization_metrics")
    prefill_util = decode_attn_util = decode_ffn_util = colocated_util = float("nan")
    if isinstance(util, dict):
        for key, value in util.items():
            key_l = str(key).lower()
            if isinstance(value, dict):
                raw = value.get("mean", value.get("utilization"))
                if raw is None and "avg_memory_usage_percent" in value:
                    pct = value.get("avg_memory_usage_percent")
                    raw = (float(pct) / 100.0) if isinstance(pct, (int, float)) and not isinstance(pct, bool) else None
            else:
                raw = value
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                continue
            if "prefill" in key_l:
                prefill_util = float(raw)
            elif "attn" in key_l:
                decode_attn_util = float(raw)
            elif "ffn" in key_l:
                decode_ffn_util = float(raw)
            elif "monolithic" in key_l or "coloc" in key_l:
                colocated_util = float(raw)

    config_path = base / "config.json"
    run_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
    effective_prefill_max, effective_decode_attn_max, effective_colocated_max = _resolve_effective_max_tokens(
        system, run_config, exp
    )

    makespan_ms = numeric(tp.get("total_duration_ms"), "throughput_metrics.total_duration_ms")
    out_tps = numeric(
        tp.get("decode_tokens_per_second"),
        "throughput_metrics.decode_tokens_per_second",
    )
    steady = analyze_steady_state_requests(
        requests,
        offered_qps=float(exp.qps) if exp.arrival_pattern == "poisson" else float("nan"),
        window_config=window_config,
        total_duration_ms=makespan_ms,
        request_time_scale=request_time_scale,
    )
    row = asdict(exp)
    row.update(
        {
            "h200_prefill_cards": exp.h200_prefill_cards,
            "h200_decode_cards": exp.h200_decode_cards,
            "h200_total_cards": exp.h200_total_cards,
            "hpp2_total_cards": exp.hpp2_total_cards,
            "p_card_ratio": round(exp.p_card_ratio, 4),
            "effective_prefill_max_tokens": effective_prefill_max,
            "effective_decode_attn_max_tokens": effective_decode_attn_max,
            "effective_colocated_max_tokens": effective_colocated_max,
            "ttft_mean_ms": ttft_mean_ms,
            "ttft_p50_ms": stat(ttft, "p50"),
            "ttft_p90_ms": stat(ttft, "p90"),
            "ttft_p99_ms": stat(ttft, "p99"),
            "tpot_mean_ms": stat(tpot, "mean"),
            "tpot_p50_ms": stat(tpot, "p50"),
            "tpot_p90_ms": stat(tpot, "p90"),
            "tpot_p99_ms": stat(tpot, "p99"),
            "e2e_mean_ms": stat(e2e, "mean"),
            "e2e_p90_ms": stat(e2e, "p90"),
            "e2e_max_ms": stat(e2e, "max"),
            "requests_per_second": stat(tp, "requests_per_second"),
            "tokens_per_second": stat(tp, "tokens_per_second"),
            "decode_tokens_per_second": out_tps,
            "decode_tps_per_gpu": out_tps / exp.h200_total_cards if exp.h200_total_cards else float("nan"),
            "total_duration_ms": makespan_ms,
            "decode_attn_e2e_mean_ms": mean_col("cluster_decode_attn_e2e_time") * request_time_scale,
            "decode_ffn_e2e_mean_ms": mean_col("cluster_decode_ffn_e2e_time") * request_time_scale,
            "prefill_e2e_mean_ms": prefill_e2e_mean_ms,
            "ttft_kv_transfer_mean_ms": mean_col("ttft_kv_transfer") * request_time_scale,
            "tpot_transfer_mean_ms": mean_col("tpot_transfer") * request_time_scale,
            "request_time_scale": request_time_scale,
            "m2n_total_ms": float(m2n.get("total_transfer_time_ms", 0.0)),
            "m2n_bytes": int(m2n.get("total_data_transferred_bytes", 0)),
            "m2n_transfers": int(m2n.get("total_transfers", 0)),
            "kv_total_ms": float(kv.get("total_transfer_time_ms", 0.0)),
            "kv_transfers": int(kv.get("total_transfers", 0)),
            "prefill_util": prefill_util,
            "decode_attn_util": decode_attn_util,
            "decode_ffn_util": decode_ffn_util,
            "colocated_util": colocated_util,
            "total_requests": total_requests,
            "completed_requests": completed_requests,
            "preemption_events": int(preempt.get("total_preemption_events", 0)),
            "af_attn_active_ms": float(af.get("decode_attn_active_time_ms", 0.0)),
            "af_ffn_active_ms": float(af.get("decode_ffn_active_time_ms", 0.0)),
            "af_m2n_active_ms": float(af.get("m2n_active_time_ms", 0.0)),
            "af_overlap_savings_ms": float(af.get("pipeline_overlap_savings_ms", 0.0)),
            "af_ffn_hidden_ratio": float(af.get("ffn_hidden_ratio", 0.0)),
            **steady,
        }
    )
    return row


def _terminate_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, OSError):
        return
    try:
        proc.wait(timeout=3)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def _terminate_all() -> None:
    with _RUNNING_LOCK:
        procs = list(_RUNNING_PROCS)
    for proc in procs:
        _terminate_proc(proc)


def write_publish_marker(row: dict[str, Any]) -> None:
    dst = Path(row["published_dir"])
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "publish_metadata.json").write_text(
        json.dumps(
            {
                "attempt_dir": row.get("metrics_dir"),
                "run_fingerprint": row.get("run_fingerprint"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def metrics_complete(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "system_metrics.json").is_file()
        and (path / "request_metrics.csv").is_file()
    )


def safe_row_paths(
    row: dict[str, Any],
    output_dir: Path,
    exp: Experiment,
) -> tuple[Path, Path] | None:
    """Validate historical row paths against the current output root."""
    if not row:
        return None
    raw_src = row.get("metrics_dir")
    raw_dst = row.get("published_dir")
    if (
        not isinstance(raw_src, str)
        or not raw_src.strip()
        or not isinstance(raw_dst, str)
        or not raw_dst.strip()
    ):
        return None
    try:
        src = Path(raw_src).resolve()
        dst = Path(raw_dst).resolve()
        attempts_root = (output_dir / "attempts").resolve()
        expected_dst = (METRICS_ROOT / exp.name).resolve()
    except (OSError, ValueError):
        return None
    if dst != expected_dst:
        return None
    try:
        src.relative_to(attempts_root)
    except ValueError:
        return None
    if not metrics_complete(src):
        return None
    return src, dst


def published_matches(
    row: dict[str, Any],
    output_dir: Path,
    exp: Experiment,
) -> bool:
    paths = safe_row_paths(row, output_dir, exp)
    if paths is None:
        return False
    _, dst = paths
    if not metrics_complete(dst):
        return False
    meta_path = dst / "publish_metadata.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        meta.get("attempt_dir") == row.get("metrics_dir")
        and meta.get("run_fingerprint") == row.get("run_fingerprint")
    )


def ensure_published(
    row: dict[str, Any],
    output_dir: Path,
    exp: Experiment,
) -> bool:
    if not row:
        return False
    if published_matches(row, output_dir, exp):
        return True
    paths = safe_row_paths(row, output_dir, exp)
    if paths is None:
        return False
    src, dst = paths
    try:
        publish_metrics(src, dst)
        write_publish_marker(row)
    except Exception:
        return False
    return True


def withdraw_published(exp: Experiment, output_dir: Path) -> None:
    """Remove the stable published copy while a rerun is pending.

    Historical artifacts stay under attempts/; readers of the fixed
    outputs/.../<name> path must not see the previous successful run while the
    replacement is in progress.
    """
    published = METRICS_ROOT / exp.name
    if not published.exists():
        return
    withdrawn = output_dir / "withdrawn" / f"{exp.name}.{time.time_ns()}"
    withdrawn.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(published, withdrawn)
    except FileNotFoundError:
        pass


def publish_metrics(src: Path, dst: Path) -> None:
    """Copy one validated attempt to the stable published path.

    The attempt directory stays immutable so an older CSV row keeps pointing
    at the exact metrics it was produced from.  The published copy is built in
    a staging directory and renamed into place; a crash cannot expose a
    partially copied result.
    """
    if not src.is_dir():
        raise FileNotFoundError(f"attempt metrics directory missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.with_name(f".{dst.name}.new.{time.time_ns()}")
    backup: Path | None = None
    try:
        shutil.copytree(src, staging)
        if dst.exists():
            backup = dst.with_name(f".{dst.name}.old.{time.time_ns()}")
            os.replace(dst, backup)
        os.replace(staging, dst)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup is not None and not dst.exists():
            os.replace(backup, dst)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def resolve_validation_configs(
    all_cfgs: list[Experiment],
    selected: list[Experiment],
    rows_by_name: dict[str, dict[str, Any]],
    *,
    capacity_requests_explicit: bool = False,
) -> dict[str, Experiment]:
    """Resolve per-name Experiment specs for validating existing rows on resume.

    When running another stage in an existing output directory without
    explicitly overriding ``--capacity-requests``, keep unselected
    ``online_capacity`` groups whose recorded ``num_req`` is consistent across
    their latest rows so custom-request capacity runs are not silently
    invalidated and withdrawn.
    """
    cfg_by_name = {c.name: c for c in all_cfgs}
    if capacity_requests_explicit:
        return cfg_by_name
    selected_cap_groups = {
        c.capacity_group
        for c in selected
        if c.stage == "online_capacity" and c.capacity_group
    }
    group_rows: dict[str, list[tuple[str, Experiment, int]]] = {}
    for name, row in rows_by_name.items():
        exp = cfg_by_name.get(name)
        if (
            exp is None
            or exp.stage != "online_capacity"
            or not exp.capacity_group
            or exp.capacity_group in selected_cap_groups
        ):
            continue
        raw_n = _to_float(row.get("num_req"), -1.0)
        rec_n = (
            int(raw_n)
            if math.isfinite(raw_n) and raw_n == int(raw_n) and int(raw_n) >= 1
            else -1
        )
        group_rows.setdefault(exp.capacity_group, []).append((name, exp, rec_n))
    for entries in group_rows.values():
        recorded = {rec_n for _, _, rec_n in entries}
        if len(recorded) == 1 and -1 not in recorded:
            rec_n = next(iter(recorded))
            for name, exp, _ in entries:
                cfg_by_name[name] = replace(exp, num_req=rec_n)
    return cfg_by_name


def publish_capacity_summary(
    rows: list[dict[str, Any]], cap_csv: Path
) -> list[dict[str, Any]]:
    """Publish ``online_capacity_summary.csv`` for current rows or remove stale file."""
    cap_rows = [r for r in rows if r.get("stage") == "online_capacity"]
    cap_summary = aggregate_multiseed_capacity(cap_rows) if cap_rows else []
    if cap_summary:
        export_online_capacity_csv(cap_summary, cap_csv)
    else:
        cap_csv.unlink(missing_ok=True)
    return cap_summary


def row_matches_experiment(
    row: dict[str, Any], exp: Experiment, expected_config_fp: str | None = None
) -> bool:
    """Reject stale cached rows whose workload/config parameters differ from ``exp``."""
    if int(_to_float(row.get("num_req"), -1)) != exp.num_req:
        return False
    comp = row.get("completed_requests")
    if comp not in (None, "") and int(_to_float(comp, -1)) != exp.num_req:
        return False
    if str(row.get("sys_arch") or "pd-af-disaggregation") != exp.sys_arch:
        return False
    if abs(_to_float(row.get("qps"), -1.0) - exp.qps) > 1e-9:
        return False
    if int(_to_float(row.get("seed"), -1)) != exp.seed:
        return False
    if expected_config_fp and row.get("config_fingerprint") and row.get("config_fingerprint") != expected_config_fp:
        return False
    return True


def refresh_row_steady_window(
    row: dict[str, Any],
    exp: Experiment,
    window_config: SteadyStateWindowConfig,
    metrics_root: Path,
) -> dict[str, Any] | None:
    """Recompute steady-state window metrics from published CSV if window args changed."""
    if row.get("steady_window_fingerprint") == window_config.fingerprint():
        return row
    req_path = metrics_root / exp.name / "request_metrics.csv"
    if not req_path.is_file():
        return None
    try:
        with req_path.open(encoding="utf-8", newline="") as handle:
            requests = list(csv.DictReader(handle))
    except OSError:
        return None
    steady = analyze_steady_state_requests(
        requests,
        offered_qps=float(exp.qps) if exp.arrival_pattern == "poisson" else float("nan"),
        window_config=window_config,
        total_duration_ms=_to_float(row.get("total_duration_ms")),
        request_time_scale=_to_float(row.get("request_time_scale"), 1.0),
    )
    return {**row, **steady}


def run_one(
    exp: Experiment,
    timeout_s: int,
    source: dict[str, Any],
    run_fp: str,
    output_dir: Path,
    training_threads: int = DEFAULT_TRAINING_THREADS,
    cache_dir: Path | None = None,
    window_config: SteadyStateWindowConfig | None = None,
) -> tuple[str, dict[str, Any] | None, str | None, float]:
    if CANCEL_EVENT.is_set():
        return exp.name, None, "cancelled", 0.0

    def source_matches() -> bool:
        return current_source(exclude_paths=[output_dir]) == source

    if not source_matches():
        return (
            exp.name,
            None,
            "source changed before start; result rejected",
            0.0,
        )

    ATTEMPTS_ROOT.mkdir(parents=True, exist_ok=True)
    attempt_root = ATTEMPTS_ROOT / (
        f"{exp.name}_{time.time_ns()}_{os.getpid()}_{threading.get_ident()}"
    )
    attempt_root.mkdir(parents=True, exist_ok=False)
    log_path = attempt_root / "run.log"
    attempt_metrics_root = attempt_root / "qwen3_4b" / "offline_batch"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")

    cmd = build_command(exp, attempt_root, training_threads, cache_dir)
    (attempt_root / "command.txt").write_text(shlex.join(cmd) + "\n", encoding="utf-8")
    t0 = time.time()
    popen_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )

    with log_path.open("w", encoding="utf-8") as logf:
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=REPO_ROOT,
                stdout=logf,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
        except OSError as exc:
            return exp.name, None, f"spawn failed: {exc}", 0.0
        with _RUNNING_LOCK:
            _RUNNING_PROCS.add(proc)
            # Close the race with the main thread's KeyboardInterrupt handler:
            # if cancellation arrived while Popen was starting, the process is
            # now registered and must be terminated before we enter wait().
            cancelled_after_spawn = CANCEL_EVENT.is_set()
        if cancelled_after_spawn:
            _terminate_proc(proc)
            with _RUNNING_LOCK:
                _RUNNING_PROCS.discard(proc)
            return exp.name, None, "cancelled", round(time.time() - t0, 1)
        try:
            try:
                rc = proc.wait(timeout=None if timeout_s <= 0 else timeout_s)
            except subprocess.TimeoutExpired:
                _terminate_proc(proc)
                rc = -1
                logf.write(
                    f"\n[TIMEOUT] exceeded {timeout_s}s. "
                    "Cold predictor training may need a larger --timeout; "
                    "re-run the same output directory to reuse the cache.\n"
                )
        finally:
            with _RUNNING_LOCK:
                _RUNNING_PROCS.discard(proc)

    elapsed = round(time.time() - t0, 1)
    if CANCEL_EVENT.is_set():
        return exp.name, None, "cancelled", elapsed
    if not source_matches():
        return exp.name, None, "source changed during run; result rejected", elapsed
    if rc != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = " | ".join(lines[-4:])
        except OSError:
            pass
        return exp.name, None, f"exit={rc}; {tail}", elapsed
    try:
        row = extract_metrics(exp, attempt_metrics_root, window_config=window_config)
    except IncompleteRunError as exc:
        return exp.name, None, str(exc), elapsed
    except Exception as exc:  # noqa: BLE001 - keep the worker alive
        return exp.name, None, f"metrics error: {exc}", elapsed
    if row is None:
        return exp.name, None, "missing metrics files", elapsed
    attempt_result_dir = attempt_metrics_root / exp.name
    canonical_dir = METRICS_ROOT / exp.name
    row.update(source)
    row["config_fingerprint"] = config_fingerprint(exp)
    row["run_fingerprint"] = run_fp
    row["attempt_dir"] = str(attempt_root)
    row["metrics_dir"] = str(attempt_result_dir)
    row["published_dir"] = str(canonical_dir)
    row["predictor_cache_dir"] = str(cache_dir) if cache_dir else ""
    row["log_path"] = str(log_path)
    row["wall_seconds"] = elapsed
    return exp.name, row, None, elapsed


# ---------------------------------------------------------------------------
# 输出 / 汇总
# ---------------------------------------------------------------------------


def git_info(exclude_paths: Iterable[Path] = ()) -> dict[str, Any]:
    with _GIT_LOCK:
        return _git_info_locked(exclude_paths)


def _git_info_locked(exclude_paths: Iterable[Path] = ()) -> dict[str, Any]:
    excluded = tuple(p.resolve() for p in exclude_paths)

    def _is_excluded(rel: str) -> bool:
        if not excluded:
            return False
        full = (REPO_ROOT / rel).resolve()
        return any(full == root or root in full.parents for root in excluded)

    def _run(*args: str, text: bool = True, required: bool = False):
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                kwargs = {"stderr": subprocess.DEVNULL}
                if text:
                    kwargs.update(text=True, errors="replace")
                output = subprocess.check_output(
                    [
                        "git",
                        "--no-optional-locks",
                        "-C",
                        str(REPO_ROOT),
                        *args,
                    ],
                    **kwargs,
                )
                return output.strip() if text else output
            except (OSError, subprocess.CalledProcessError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
        if required:
            raise RuntimeError(f"git {' '.join(args)} failed after retries: {last_error}")
        return "" if text else b""

    pathspec: list[str] = []
    for root in excluded:
        try:
            rel = root.relative_to(REPO_ROOT)
        except ValueError:
            continue
        if rel == Path("."):
            continue
        pathspec.append(f":(exclude,top){rel.as_posix()}")
    head = _run("rev-parse", "HEAD")
    if not head:
        if (REPO_ROOT / ".git").exists():
            raise RuntimeError(
                "git rev-parse HEAD failed inside an existing repository"
            )
        return {
            "head": "",
            "short_head": "",
            "branch": "",
            "last_commit": "",
            "dirty": False,
            "status_porcelain": "",
            "diff_hash": _sha256_bytes(b"")[:16],
            "untracked_hash": _sha256_bytes(b"")[:16],
            "available": False,
        }

    source_scope = ["--", ".", *pathspec] if pathspec else []
    status = _run("status", "--porcelain", *source_scope, required=True)
    diff = _run(
        "diff", "--binary", "HEAD", *source_scope, text=False, required=True
    )
    untracked_digest = hashlib.sha256()
    for rel in sorted(
        filter(
            None,
            _run(
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
                required=True,
            ).split("\0"),
        )
    ):
        if _is_excluded(rel):
            continue
        try:
            st = (REPO_ROOT / rel).stat()
        except OSError:
            continue
        untracked_digest.update(rel.encode("utf-8"))
        untracked_digest.update(str(st.st_size).encode("ascii"))
        untracked_digest.update(str(st.st_mtime_ns).encode("ascii"))
    return {
        "head": head,
        "short_head": head[:7],
        "branch": _run("branch", "--show-current"),
        "last_commit": _run("log", "-1", "--oneline"),
        "dirty": bool(status),
        "status_porcelain": status,
        "diff_hash": _sha256_bytes(diff)[:16],
        "untracked_hash": untracked_digest.hexdigest()[:16],
        "available": True,
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _package_version(name: str) -> str:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return "missing"


def _package_location(module_name: str) -> str:
    try:
        spec = find_spec(module_name)
    except (ImportError, ValueError):
        return "missing"
    return str(Path(spec.origin).resolve()) if spec and spec.origin else "missing"


def environment_identity() -> dict[str, str]:
    dependencies = {
        "scikit-learn": _package_version("scikit-learn"),
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
        "scipy": _package_version("scipy"),
    }
    locations = {
        "scikit-learn": _package_location("sklearn"),
        "numpy": _package_location("numpy"),
        "pandas": _package_location("pandas"),
        "scipy": _package_location("scipy"),
    }
    payload = {
        "python_version": platform.python_version(),
        "python_entry": os.path.abspath(sys.executable),
        "python_prefix": os.path.abspath(sys.prefix),
        "python_realpath": os.path.realpath(sys.executable),
        "dependencies": dependencies,
        "dependency_locations": locations,
    }
    return {
        "source_python_version": payload["python_version"],
        "source_python_entry": payload["python_entry"],
        "source_python_prefix": payload["python_prefix"],
        "source_python_executable": payload["python_realpath"],
        "source_sklearn_version": dependencies["scikit-learn"],
        "source_numpy_version": dependencies["numpy"],
        "source_pandas_version": dependencies["pandas"],
        "source_scipy_version": dependencies["scipy"],
        "source_sklearn_location": locations["scikit-learn"],
        "source_environment_fingerprint": _sha256_text(
            json.dumps(payload, sort_keys=True, ensure_ascii=False)
        )[:16],
    }


def current_source(
    git: dict[str, Any] | None = None,
    exclude_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    """Identity of the working tree that produced a result row."""
    git = git or git_info(exclude_paths=exclude_paths)
    status = git.get("status_porcelain", "")
    git_available = bool(git.get("head"))
    source = {
        "source_commit": git.get("head") or f"nogit-{NO_GIT_SESSION_ID}",
        "source_short_commit": git.get("short_head") or "nogit",
        "source_git_available": git_available,
        "source_nogit_session": "" if git_available else NO_GIT_SESSION_ID,
        "source_branch": git.get("branch") or "",
        "source_dirty": bool(git.get("dirty")),
        "source_status_hash": _sha256_text(status)[:16],
        "source_diff_hash": git.get("diff_hash", ""),
        "source_untracked_hash": git.get("untracked_hash", ""),
    }
    source.update(environment_identity())
    return source


def config_fingerprint(exp: Experiment) -> str:
    payload = json.dumps(
        asdict(exp),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return _sha256_text(payload)


def run_fingerprint(exp: Experiment, source: dict[str, Any]) -> str:
    payload = json.dumps(
        {"source": source, "config": asdict(exp)},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return _sha256_text(payload)


def source_fingerprint(source: dict[str, Any]) -> str:
    payload = json.dumps(
        source,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return _sha256_text(payload)


def load_existing_rows(results_csv: Path) -> list[dict[str, Any]]:
    if not results_csv.exists():
        return []
    with results_csv.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def latest_by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row.get("name")
        if name:
            latest[name] = row
    return latest


def load_existing(results_csv: Path) -> dict[str, dict[str, Any]]:
    return latest_by_name(load_existing_rows(results_csv))


def _existing_csv_header(results_csv: Path) -> list[str]:
    if not results_csv.exists():
        return ["name"]
    try:
        with results_csv.open(encoding="utf-8", newline="") as f:
            return next(csv.reader(f))
    except (OSError, StopIteration, csv.Error):
        return ["name"]


def save_csv(rows: list[dict[str, Any]], results_csv: Path) -> None:
    """Atomically publish the checkpoint, preserving header-only output on empty."""
    atomic_save_csv(rows, results_csv, default_fieldnames=_existing_csv_header(results_csv))


def _to_int(value: Any, default: int = 1) -> int:
    parsed = _to_float(value, default=float("nan"))
    return default if math.isnan(parsed) else int(parsed)


def write_summary(
    rows: list[dict[str, Any]],
    path: Path,
    manifest: dict[str, Any],
    failures: list[tuple[str, str]],
    *,
    capacity_summary: list[dict[str, Any]] | None = None,
) -> None:
    all_rows = rows
    pending_set = set(manifest.get("pending", []))
    valid_names = set(manifest.get("valid_current_names", []))
    invalid_names = set(manifest.get("invalid_current_names", []))
    # Same-directory reuse: any published row with complete metrics is usable,
    # regardless of its historical source fingerprint.
    rows = [
        r for r in all_rows
        if r.get("name") in valid_names
        and r["name"] not in pending_set
        and r["name"] not in invalid_names
    ]
    by_name = {r["name"]: r for r in rows}
    out: list[str] = []
    out.append("# Qwen3-4B PD-AF 实验汇总")
    out.append("")
    out.append(f"- 开始时间：{manifest.get('started_at', '—')}")
    out.append(f"- 结束时间：{manifest.get('finished_at', '—')}")
    out.append(f"- Frontier：`{manifest.get('git', {}).get('short_head', '—')}` "
               f"({manifest.get('git', {}).get('branch', '—')})"
               f"{'，工作树有未提交修改' if manifest.get('git', {}).get('dirty') else ''}")
    if manifest.get("selection_mode", "profile") == "profile":
        out.append(
            f"- profile：`{manifest.get('profile_requested', manifest.get('profile', '—'))}`；"
            f"workers={manifest.get('workers', '—')}"
        )
    else:
        out.append(
            f"- selection：`{manifest.get('selection_label', '—')}`；"
            f"workers={manifest.get('workers', '—')}"
        )
    cancelled = int(manifest.get("num_cancelled", 0) or 0)
    row_names = {r.get("name") for r in all_rows}
    pending_in_table = pending_set & row_names
    historical = max(0, len(all_rows) - len(rows) - len(pending_in_table))
    out.append(
        f"- 结果 {len(all_rows)} 条（历史尝试 {manifest.get('num_attempts', '—')}；"
        f"可复用 {len(rows)}，历史/无效 {historical}，待重跑 {len(pending_set)}；"
        f"本次运行 {manifest.get('num_run', '—')}，"
        f"缓存 {manifest.get('num_cached', '—')}）；失败 {len(failures)}"
        + (f"；中断取消 {cancelled}" if cancelled else "")
    )
    out.append("")

    parallelism = [r for r in rows if r.get("stage") == "parallelism"]
    if parallelism:
        out.append("## 8 卡并行策略（Poisson QPS 250，128 请求）")
        out.append("")
        parallel_sorted = sorted(
            parallelism,
            key=lambda x: (
                _to_int(x.get("p_rep"), 0) * _to_int(x.get("p_tp"), 0),
                _to_int(x.get("d_rep"), 0) * _to_int(x.get("d_tp"), 0),
                _to_float(x.get("af_mb"), 1.0),
                x["name"],
            ),
        )
        out.append(_table(
            ["配置", "P", "D", "AF", "TTFT", "TPOT", "E2E", "输出 tok/s", "说明"],
            [
                [
                    r.get("name", "—"),
                    f"{r.get('p_rep', '—')}×TP{r.get('p_tp', '—')}",
                    f"{r.get('d_rep', '—')}×TP{r.get('d_tp', '—')}",
                    r.get("af_mb", "—"),
                    _fmt(_to_float(r.get("ttft_mean_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                    r.get("note", ""),
                ]
                for r in parallel_sorted
            ],
        ))
        out.append("")

    m2n = [r for r in rows if r.get("stage") == "comm_m2n"]
    if m2n:
        out.append("## M2N 通信敏感性（8 H200 + 8 HPP2，Poisson QPS 250）")
        out.append("")
        out.append(_table(
            ["配置", "协议", "IB Gbps", "延迟 us", "M2N IB 累计 ms", "TPOT", "E2E", "输出 tok/s"],
            [
                [
                    r.get("name", "—"),
                    r.get("comm_label", "—"),
                    _fmt(_to_float(r.get("m2n_bw_gbps")), 0),
                    _fmt(_to_float(r.get("m2n_latency_ms")) * 1000.0, 0),
                    _fmt(_to_float(r.get("m2n_total_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                ]
                for r in sorted(m2n, key=lambda x: x["name"])
            ],
        ))
        out.append("")
        out.append(
            "> HostBounce 的 PCIe 拷贝在 FFN CPU-overhead 中计费；"
            "本列只统计 M2N IB 传输事件。"
        )
        out.append("")

    allreduce = [r for r in rows if r.get("stage") == "comm_allreduce"]
    if allreduce:
        out.append("## DECODE_FFN AllReduce 通信敏感性（8 HPP2 卡，TP16 ranks）")
        out.append("")
        out.append(_table(
            ["配置", "链路 Gbps", "延迟 us", "FFN active ms", "TPOT", "E2E", "输出 tok/s"],
            [
                [
                    r.get("name", "—"),
                    _fmt(_to_float(r.get("cc_intra_node_bandwidth_gbps")), 0),
                    _fmt(_to_float(r.get("cc_latency_us")), 0),
                    _fmt(_to_float(r.get("af_ffn_active_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                ]
                for r in sorted(allreduce, key=lambda x: _to_float(x.get("cc_latency_us")))
            ],
        ))
        out.append("")
        out.append(
            "> `SuperLink` 使用 144 Gbps（18 GB/s）表；只改变固定延迟。"
        )
        out.append("")

    memory = [r for r in rows if r.get("stage") == "hpp2_memory"]
    if memory:
        out.append("## HPP2 权重流式策略（8 卡，1 个 FFN replica）")
        out.append("")
        out.append(_table(
            ["配置", "流式层数", "FFN 副本", "TTFT", "TPOT", "E2E", "输出 tok/s", "说明"],
            [
                [
                    r.get("name", "—"),
                    r.get("weight_stream_layers", "—"),
                    r.get("f_rep", "—"),
                    _fmt(_to_float(r.get("ttft_mean_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                    r.get("note", ""),
                ]
                for r in sorted(memory, key=lambda x: x["name"])
            ],
        ))
        out.append("")

    direct_m2n = [r for r in rows if r.get("stage") == "direct_m2n"]
    if direct_m2n:
        out.append("## 全 SRAM 常驻 + Direct M2N 敏感性（显式 `--stage direct_m2n`）")
        out.append("")
        out.append(_table(
            ["配置", "协议", "带宽 (Gbps)", "单跳延迟 (ms)", "TTFT", "TPOT", "E2E", "输出 tok/s", "说明"],
            [
                [
                    r.get("name", "—"),
                    r.get("m2n_protocol", "—"),
                    _fmt(_to_float(r.get("m2n_bw_gbps")), 0),
                    _fmt(_to_float(r.get("m2n_latency_ms")), 3),
                    _fmt(_to_float(r.get("ttft_mean_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                    r.get("note", ""),
                ]
                for r in sorted(direct_m2n, key=lambda x: x["name"])
            ],
        ))
        out.append("")

    online = [r for r in rows if r.get("stage") == "poisson_long"]
    if online:
        out.append("## 400 请求 × 3 种子（Poisson QPS 250）")
        out.append("")
        out.append(_table(
            ["配置", "QPS", "完成请求", "TTFT", "TPOT", "E2E", "输出 tok/s"],
            [
                [
                    r["name"],
                    _fmt(_to_float(r.get("qps")), 0),
                    r.get("completed_requests", "—"),
                    _fmt(_to_float(r.get("ttft_mean_ms"))),
                    _fmt(_to_float(r.get("tpot_mean_ms")), 3),
                    _fmt(_to_float(r.get("e2e_mean_ms"))),
                    _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
                ]
                for r in sorted(online, key=lambda x: x["name"])
            ],
        ))
        out.append("")

    out.extend(render_colocated_and_capacity_sections(rows, capacity_summary=capacity_summary))

    key_pairs = [
        ("P4D4 TP2（基准）", "p4d4_tp2"),
        ("P4D4 TP1（DP 优先）", "p4d4_tp1"),
        ("P4D4 TP4（TP 优先）", "p4d4_tp4"),
        ("P2D6 TP1", "p2d6_tp1"),
        ("P2D6 TP2", "p2d6_tp2"),
        ("P6D2 TP2", "p6d2_tp2"),
        ("P4D4 TP2 + stream3", "mem_stream3_p4d4_tp2"),
        ("P4D4 TP2 + SuperLink AR", "ar_superlink_ring_lat0us"),
    ]
    key_rows = []
    for label, name in key_pairs:
        r = by_name.get(name)
        if r is None:
            continue
        key_rows.append([
            label,
            _fmt(_to_float(r.get("ttft_mean_ms"))),
            _fmt(_to_float(r.get("tpot_mean_ms")), 3),
            _fmt(_to_float(r.get("e2e_mean_ms"))),
            _fmt(_to_float(r.get("decode_tokens_per_second")), 0),
        ])
    if key_rows:
        out.append("## 关键对照")
        out.append("")
        out.append(_table(["配置", "TTFT ms", "TPOT ms", "E2E ms", "输出 tok/s"], key_rows))
        out.append("")

    if all_rows:
        out.append("## 数据来源")
        out.append("")
        provenance_rows = []
        for r in all_rows:
            name = r.get("name", "—")
            fp = r.get("run_fingerprint")
            if name in pending_set:
                state = "待重跑"
            elif name in invalid_names:
                state = "指标缺失"
            elif not fp:
                state = "无指纹"
            elif name in valid_names:
                state = "可复用"
            else:
                state = "旧/不匹配"
            provenance_rows.append([
                name,
                r.get("source_short_commit", "—"),
                r.get("source_dirty", "—"),
                (r.get("source_environment_fingerprint") or "—")[:8],
                (fp or "—")[:12],
                state,
            ])
        out.append(_table(
            ["配置", "commit", "dirty", "env", "run_fingerprint", "当前源码"],
            provenance_rows,
        ))
        stale_count = sum(
            1 for row in provenance_rows if row[5] in ("旧/不匹配", "无指纹", "待重跑", "指标缺失")
        )
        if stale_count:
            out.append("")
            out.append(
                f"> 注意：本表包含 {stale_count} 条旧源码或无指纹结果，"
                "不要把它们当作当前模拟器产物。"
            )
        out.append("")

    pending_only = sorted(pending_set - row_names)
    if pending_only:
        out.append("## 待重跑（尚无成功结果）")
        out.append("")
        for name in pending_only:
            out.append(f"- `{name}`")
        out.append("")

    if failures:
        out.append("## 失败")
        out.append("")
        for name, err in failures:
            out.append(f"- `{name}`：{err}")
        out.append("")

    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# 预检 / 主流程
# ---------------------------------------------------------------------------


class OutputDirLock:
    """Exclusive inter-process lock for one output directory.

    The lock covers the whole read-checkpoint -> run -> publish cycle.  Without
    it, two runners on the same directory would each replace the CSV from their
    own stale snapshot and one process would silently lose the other's rows.
    """

    def __init__(self, output_dir: Path) -> None:
        self.path = output_dir / ".sweep.lock"
        self._fh = None
        self._locked = False

    def __enter__(self) -> "OutputDirLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def acquire(self) -> "OutputDirLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a+", encoding="utf-8")
        if fcntl is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"等待输出目录锁：{self.path}", flush=True)
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
            self._locked = True
        elif msvcrt is not None:  # pragma: no cover - Windows
            self._fh.seek(0)
            self._fh.write(" ")
            self._fh.flush()
            while True:
                try:
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                    self._locked = True
                    break
                except OSError:
                    time.sleep(0.2)
        return self

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if self._locked and fcntl is not None:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            elif self._locked and msvcrt is not None:  # pragma: no cover - Windows
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._fh.close()
            self._fh = None
            self._locked = False


def _create_unique_run_dir(commit: str) -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for attempt in range(1000):
        suffix = "" if attempt == 0 else f"_{attempt + 1}"
        candidate = RUNS_ROOT / f"{stamp}_{commit}{suffix}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"无法为 {stamp}_{commit} 创建唯一输出目录")


def resolve_predictor_cache(output_dir: Path, *, create: bool = True) -> Path:
    """Stable per-output-directory predictor cache.

    Reuse the existing cache regardless of source fingerprint so reruns do not
    retrain models.  Older layouts stored caches under
    ``predictor_cache/<source_fp>/``; when the parent has no model files yet,
    keep using the newest such subdirectory.
    """
    root = output_dir / "predictor_cache"
    if root.exists():
        if any(root.glob("*.pkl")):
            return root
        subdirs = [p for p in root.iterdir() if p.is_dir()]
        if subdirs:
            return max(subdirs, key=lambda p: p.stat().st_mtime_ns)
    # Fall back to the repository-level shared cache so a fresh output
    # directory does not trigger a full retrain.
    shared = REPO_ROOT / "cache"
    if shared.exists() and any(shared.glob("*.pkl")):
        return shared
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_output_dir(path: Path | None, *, create: bool) -> Path:
    """Resolve --output-dir: relative paths live under outputs/runs.

    Default runs use an exclusively-created timestamp/commit directory so two
    processes started in the same second cannot collide.  Explicit directories
    are created if needed and serialized by OutputDirLock in main().
    """
    if path is None:
        commit = git_info()["short_head"] or "nogit"
        if create:
            return _create_unique_run_dir(commit)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return RUNS_ROOT / f"{stamp}_{commit}"
    resolved = path.resolve() if path.is_absolute() else (RUNS_ROOT / path).resolve()
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def preflight(
    selection_label: str,
    stages: set[str],
    selected: list[Experiment],
) -> None:
    errors: list[str] = []
    if not (REPO_ROOT / ".git").exists():
        errors.append(f"Frontier 不是 git 仓库：{REPO_ROOT}")
    if not (REPO_ROOT / "frontier" / "main.py").exists():
        errors.append(f"找不到 frontier/main.py：{REPO_ROOT}")
    try:
        git_probe = git_info()
    except Exception as exc:  # pragma: no cover - git failure path
        errors.append(f"git 探测失败：{exc}")
    else:
        if not git_probe.get("head"):
            errors.append(
                "无法读取 git HEAD；请确认这是完整仓库且 git 可用 "
                "（无 git 环境不能安全复用实验缓存）"
            )
    for rel in REQUIRED_DATA:
        if not (REPO_ROOT / rel).exists():
            errors.append(f"缺少 profiling 文件：{rel}")

    # The streamed-weight CPU-overhead tables are scenario-specific.  Missing
    # tables must fail before any run: the predictor would otherwise price the
    # HostBounce PCIe segment as zero for that stream depth.
    missing_stream_tables: dict[str, list[str]] = {}
    for exp in selected:
        if exp.sys_arch != "pd-af-disaggregation" or exp.skip_cpu_overhead:
            continue
        if exp.weight_stream_layers == 0:
            rel = (
                "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/"
                "cpu_overheads_kernel_only.csv"
            )
        elif exp.weight_stream_layers in (1, 2, 3):
            rel = (
                "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/"
                f"cpu_overheads_kernel_only_stream{exp.weight_stream_layers}.csv"
            )
        else:
            continue
        if not (REPO_ROOT / rel).exists():
            missing_stream_tables.setdefault(rel, []).append(exp.name)
    for rel, names in sorted(missing_stream_tables.items()):
        errors.append(
            f"缺少 CPU-overhead 表：{rel}（配置：{', '.join(names[:4])}"
            f"{' 等' if len(names) > 4 else ''}）"
        )
    missing_modules: list[str] = []
    for module_name in RUNTIME_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - 环境检查
            missing_modules.append(f"{module_name} ({exc.__class__.__name__})")
    if missing_modules:
        errors.append("当前 Python 缺少运行时依赖：" + ", ".join(missing_modules))

    if errors:
        print("预检失败：", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        print(
            "\n可用以下命令创建环境：\n"
            "  cd Frontier\n"
            "  uv venv .venv\n"
            "  uv pip install --python .venv/bin/python -e .",
            file=sys.stderr,
        )
        raise SystemExit(2)

    git = git_info()
    print("预检通过")
    print(f"  Frontier : {REPO_ROOT}")
    print(f"  commit   : {git['short_head']} ({git['branch']})")
    print(f"  dirty    : {git['dirty']}")
    print(f"  selection: {selection_label}")
    print(f"  stages   : {', '.join(sorted(stages))}")
    print(f"  Python   : {sys.executable} ({platform.python_version()})")
    if git["branch"] != "qwen3-4b-pd-af-simulator":
        print(f"  WARNING  : 当前分支不是 qwen3-4b-pd-af-simulator，而是 {git['branch']}")


def select_configs(args: argparse.Namespace) -> list[Experiment]:
    raw_cap_req = getattr(args, "capacity_requests", None)
    cap_req = CAPACITY_REQUESTS if raw_cap_req is None else int(raw_cap_req)
    all_cfgs = build_all_configs(capacity_requests=cap_req)
    by_name = {c.name: c for c in all_cfgs}
    if len(by_name) != len(all_cfgs):
        raise RuntimeError("实验名重复，请检查 build_all_configs()")

    if args.suite == "calibration8":
        selected = [c for c in all_cfgs if c.name in CALIBRATION8_NAMES]
    elif args.stage:
        stage_set = set(args.stage)
        unknown = stage_set - {c.stage for c in all_cfgs}
        if unknown:
            raise SystemExit(f"未知 stage：{sorted(unknown)}；可选：{sorted({c.stage for c in all_cfgs})}")
        selected = [c for c in all_cfgs if c.stage in stage_set]
        # experimental tier 需要 --include-experimental 或 --name；long tier
        # 只会在显式 --stage poisson_long / --name 时被选中。
        if not args.name and not args.include_experimental:
            selected = [c for c in selected if c.tier != "experimental"]
    elif args.name:
        # 显式点名时忽略 profile/tier，任何 tier 的配置都能单独跑。
        selected = list(all_cfgs)
    else:
        selected = [c for c in all_cfgs if c.stage in PROFILE_STAGES[args.profile]]
        if args.profile == "smoke":
            selected = [c for c in selected if c.name in SMOKE_NAMES]
        elif args.profile == "core":
            allowed_tiers = {"core"}
            if args.include_experimental:
                allowed_tiers.add("experimental")
            selected = [c for c in selected if c.tier in allowed_tiers]
        elif args.profile == "full":
            allowed_tiers = {"core", "full"}
            if args.include_experimental:
                allowed_tiers.add("experimental")
            selected = [c for c in selected if c.tier in allowed_tiers]

    if args.name:
        name_set = set(args.name)
        unknown = name_set - {c.name for c in all_cfgs}
        if unknown:
            raise SystemExit(f"未知实验名：{sorted(unknown)}")
        selected = [c for c in selected if c.name in name_set]

    return selected


def main() -> int:
    global OUT_ROOT, METRICS_ROOT, ATTEMPTS_ROOT, RESULTS_CSV
    parser = argparse.ArgumentParser(
        description="Qwen3-4B PD-AF 一键实验脚本（Frontier 工作树，支持断点续跑）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--profile", choices=sorted(PROFILE_STAGES), default="core",
                        help="实验集：smoke=5 个冒烟点；core=配比+在线+关键敏感性；full=再加 AF2/AF4 全对照（默认 core）")
    parser.add_argument("--stage", action="append", default=[],
                        help="只跑指定 stage，可重复；指定后忽略 profile 的 stage 过滤，但仍受 --name 过滤")
    parser.add_argument("--name", action="append", default=[],
                        help="只跑指定实验名，可重复")
    parser.add_argument("--suite", choices=["calibration8"], default=None,
                        help="跑 8 卡回归校准集；结果可与同一 suite 的 before/after 对比")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="输出目录；默认 outputs/runs/<时间戳>_<commit>，相对路径按 outputs/runs 解析")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"并行 worker 数（默认 {DEFAULT_WORKERS}；内存 <8GB 建议不超过 3）")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S,
                        help=f"单次仿真超时秒数（默认 {DEFAULT_TIMEOUT_S}；0 表示不限制）")
    parser.add_argument("--training-threads", type=int, default=DEFAULT_TRAINING_THREADS,
                        help=f"每个仿真 sklearn GridSearchCV 的 n_jobs（默认 {DEFAULT_TRAINING_THREADS}）")
    parser.add_argument("--include-experimental", action="store_true",
                        help="包含 tier=experimental 的配置（例如 DECODE_ATTN PP>1，需要模拟器先支持）")
    parser.add_argument("--force", action="store_true",
                        help="强制重跑选中配置；保留同一目录内其他 stage 的已有结果")
    parser.add_argument("--capacity-requests", type=int, default=None,
                        help=f"online_capacity 每种子请求数（默认 {CAPACITY_REQUESTS}）")
    parser.add_argument("--steady-window-warmup", type=float, default=0.15)
    parser.add_argument("--steady-window-drain", type=float, default=0.15)
    parser.add_argument("--steady-window-start-ms", type=float, default=None)
    parser.add_argument("--steady-window-end-ms", type=float, default=None)
    parser.add_argument("--list", action="store_true",
                        help="只列出配置数量和名称，不运行")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的命令，不创建输出目录、不跑仿真")
    args = parser.parse_args()
    capacity_requests_explicit = args.capacity_requests is not None
    if args.capacity_requests is None:
        args.capacity_requests = CAPACITY_REQUESTS

    if args.workers < 1 or args.training_threads < 1 or args.capacity_requests < 1:
        parser.error("--workers / --training-threads / --capacity-requests 必须 >= 1")
    try:
        window_config = SteadyStateWindowConfig(
            warmup_fraction=args.steady_window_warmup,
            drain_fraction=args.steady_window_drain,
            window_start_ms=args.steady_window_start_ms,
            window_end_ms=args.steady_window_end_ms,
        )
    except ValueError as exc:
        parser.error(str(exc))

    selected = select_configs(args)
    if not selected:
        print("没有匹配的实验。用 --list 查看配置。")
        return 0

    if args.suite:
        selection_mode = "suite"
        selection_label = f"suite={args.suite}"
    elif args.stage:
        selection_mode = "stage"
        selection_label = "stages=" + ",".join(args.stage)
    elif args.name:
        selection_mode = "name"
        selection_label = f"names={len(args.name)}"
    else:
        selection_mode = "profile"
        selection_label = f"profile={args.profile}"
    if args.name and selection_mode != "name":
        selection_label += f"; names={len(args.name)}"

    experimental = [c for c in selected if c.tier == "experimental" or c.attn_pp > 1]
    if experimental:
        print(
            f"WARNING: 选中 {len(experimental)} 个实验性配置（DECODE_ATTN PP>1）。"
            "当前 PD-AF 校验可能仍要求 num_pipeline_stages=1；"
            "模拟器未放开时会直接失败。"
        )

    if args.list:
        counts: dict[str, int] = {}
        for c in selected:
            counts[c.stage] = counts.get(c.stage, 0) + 1
        print(f"selection={selection_label}  selected={len(selected)}")
        for stage, count in sorted(counts.items()):
            print(f"  {stage:22s}: {count}")
        for c in selected:
            print(f"  {c.name:48s} stage={c.stage:20s} tier={c.tier:12s} "
                  f"H200={c.h200_total_cards:2d} AF={c.af_mb} PP={c.attn_pp} ws={c.weight_stream_layers}")
        return 0

    stages = {c.stage for c in selected}
    preflight(selection_label, stages, selected)

    if args.dry_run:
        preview_dir = resolve_output_dir(args.output_dir, create=False)
        OUT_ROOT = preview_dir / "outputs"
        METRICS_ROOT = OUT_ROOT / "qwen3_4b" / "offline_batch"
        RESULTS_CSV = preview_dir / "sweep_results.csv"
        preview_cache = resolve_predictor_cache(preview_dir, create=False)
        print(f"\n将执行 {len(selected)} 个配置（dry-run，不创建目录）：")
        for c in selected:
            print(f"  {c.name}")
        print("\n第一条命令：")
        print(
            shlex.join(
                build_command(
                    selected[0],
                    training_threads=args.training_threads,
                    cache_dir=preview_cache,
                )
            )
        )
        return 0

    output_dir = resolve_output_dir(args.output_dir, create=True)

    OUT_ROOT = output_dir / "outputs"
    METRICS_ROOT = OUT_ROOT / "qwen3_4b" / "offline_batch"
    ATTEMPTS_ROOT = output_dir / "attempts"
    RESULTS_CSV = output_dir / "sweep_results.csv"
    current_csv = output_dir / "current_results.csv"
    cap_csv = output_dir / "online_capacity_summary.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    old_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum, frame) -> None:
        raise KeyboardInterrupt

    # SIGTERM must use the same cancellation path as Ctrl-C; children run in
    # separate sessions, so default termination would leave them alive.
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        lock = OutputDirLock(output_dir).acquire()
    except KeyboardInterrupt:
        signal.signal(signal.SIGTERM, old_sigterm)
        print("\n等待目录锁时收到终止信号，退出。", file=sys.stderr)
        return 130
    except BaseException:
        signal.signal(signal.SIGTERM, old_sigterm)
        raise
    try:
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        run_manifest_path = output_dir / "manifests" / f"{run_id}.json"
        run_summary_path = output_dir / "summaries" / f"{run_id}.md"
        run_commands_path = output_dir / "commands" / f"{run_id}.txt"
        pending_dir = output_dir / "pending"
        for parent in (
            run_manifest_path.parent,
            run_summary_path.parent,
            run_commands_path.parent,
            pending_dir,
        ):
            parent.mkdir(parents=True, exist_ok=True)

        def pending_path(exp: Experiment) -> Path:
            return pending_dir / f"{exp.name}.json"

        # Results are reusable only when both the experiment config and the
        # working-tree identity match.  A new commit or an uncommitted simulator
        # edit must not silently inherit an older row.
        CANCEL_EVENT.clear()
        git = git_info(exclude_paths=[output_dir])
        source = current_source(git, exclude_paths=[output_dir])
        source_fp = source_fingerprint(source)
        predictor_cache_dir = resolve_predictor_cache(output_dir)
        all_cfgs = build_all_configs(capacity_requests=args.capacity_requests)
        history_rows = load_existing_rows(RESULTS_CSV)
        rows_by_name: dict[str, dict[str, Any]] = latest_by_name(history_rows)
        cfg_by_name = resolve_validation_configs(
            all_cfgs,
            selected,
            rows_by_name,
            capacity_requests_explicit=capacity_requests_explicit,
        )
        all_run_fps = {name: run_fingerprint(exp, source) for name, exp in cfg_by_name.items()}
        config_fps = {c.name: config_fingerprint(c) for c in selected}
        run_fps = {c.name: all_run_fps[c.name] for c in selected}

        # Reuse a completed row only when its workload/config parameters match
        # the requested Experiment and its published metrics validate. If only
        # --steady-window-* changed, recompute window stats from published CSV.
        current_by_name: dict[str, dict[str, Any]] = {}
        invalid_current: set[str] = set()
        for name, existing_row in rows_by_name.items():
            exp = cfg_by_name.get(name)
            if (
                exp is not None
                and row_matches_experiment(existing_row, exp, expected_config_fp=config_fingerprint(exp))
                and ensure_published(existing_row, output_dir, exp)
            ):
                refreshed = refresh_row_steady_window(existing_row, exp, window_config, METRICS_ROOT)
                if refreshed is not None:
                    current_by_name[name] = refreshed
                    rows_by_name[name] = refreshed
                    pending_path(exp).unlink(missing_ok=True)
                    continue
            invalid_current.add(name)

        # Pending entries without a reusable completed row must not expose a
        # fixed published directory.
        for marker in pending_dir.glob("*.json"):
            name = marker.stem
            if name not in current_by_name:
                exp = cfg_by_name.get(name)
                if exp is not None:
                    withdraw_published(exp, output_dir)

        for name in invalid_current:
            exp = cfg_by_name.get(name)
            if exp is not None:
                withdraw_published(exp, output_dir)

        def cache_state(exp: Experiment) -> str:
            if exp.name in current_by_name:
                return "current"
            if pending_path(exp).exists():
                return "pending"
            return "stale" if exp.name in rows_by_name else "missing"

        stale = [c for c in selected if cache_state(c) == "stale"]
        to_run = [c for c in selected if args.force or cache_state(c) != "current"]

        manifest: dict[str, Any] = {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
            "run_id": run_id,
            "run_manifest": str(run_manifest_path),
            "run_summary": str(run_summary_path),
            "run_commands": str(run_commands_path),
            "profile": None if selection_mode != "profile" else args.profile,
            "profile_requested": args.profile,
            "selection_mode": selection_mode,
            "selection_label": selection_label,
            "suite": args.suite,
            "stage_filters": list(args.stage),
            "name_filters": list(args.name),
            "include_experimental": bool(args.include_experimental),
            "force": bool(args.force),
            "stages": sorted(stages),
            "allreduce_local_copy_scale": None,
            "allreduce_local_copy_source": None,
            "workers": args.workers,
            "training_threads": args.training_threads,
            "timeout_s": args.timeout,
            "python": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "repo_root": str(REPO_ROOT),
            "output_dir": str(output_dir),
            "git": git,
            "source": source,
            "source_fingerprint": source_fp,
            "predictor_cache_dir": str(predictor_cache_dir),
            "current_fingerprints": all_run_fps,
            "valid_current_names": sorted(current_by_name),
            "invalid_current_names": sorted(invalid_current),
            "num_selected": len(selected),
            "num_run": len(to_run),
            "num_cached": len(selected) - len(to_run),
            "num_stale": 0 if args.force else len(stale),
            "pending": [],
            "num_pending": 0,
            "num_ok": 0,
            "num_failed": 0,
            "num_cancelled": 0,
            "interrupted": False,
            "failures": [],
            "experiments": [
                {
                    **asdict(c),
                    "config_fingerprint": config_fps[c.name],
                    "run_fingerprint": run_fps[c.name],
                }
                for c in selected
            ],
        }
        manifest_path = output_dir / "manifest.json"
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
        manifest_path.write_text(manifest_text, encoding="utf-8")
        run_manifest_path.write_text(manifest_text, encoding="utf-8")
        commands_text = "\n\n".join(
            shlex.join(
                build_command(
                    c,
                    training_threads=args.training_threads,
                    cache_dir=predictor_cache_dir,
                )
            )
            for c in selected
        )
        (output_dir / "commands.txt").write_text(commands_text, encoding="utf-8")
        run_commands_path.write_text(commands_text, encoding="utf-8")

        def preferred_row(name: str) -> dict[str, Any] | None:
            return current_by_name.get(name) or rows_by_name.get(name)

        def ordered_rows() -> list[dict[str, Any]]:
            ordered = [
                preferred_row(c.name)
                for c in selected
                if preferred_row(c.name) is not None
            ]
            seen = {row["name"] for row in ordered}
            for name in rows_by_name:
                if name not in seen:
                    row = preferred_row(name)
                    if row is not None:
                        ordered.append(row)
            return ordered

        def current_rows_now(
            exclude_names: set[str] | None = None,
        ) -> list[dict[str, Any]]:
            pending = {p.stem for p in pending_dir.glob("*.json")}
            excluded = pending | (exclude_names or set())
            return [
                r for r in current_by_name.values()
                if r["name"] not in excluded
            ]

        print()
        print(f"输出目录 : {output_dir}")
        print(f"配置数   : {len(selected)}（缓存 {len(selected) - len(to_run)}，待跑 {len(to_run)}）")
        if stale and not args.force:
            print(f"不可复用 : {len(stale)} 个已有记录缺少可恢复指标，将重跑")
        pending_before = [
            c for c in selected if pending_path(c).exists()
        ]
        if pending_before:
            print(f"待重跑   : {len(pending_before)} 个上次中断/失败未完成")
        print(f"workers  : {args.workers}")
        print()

        failures: list[tuple[str, str]] = []
        ok_names: set[str] = set()
        done = 0
        interrupted = False
        # Mark every selected attempt before launching it.  If this process is
        # interrupted or dies, the old row is not treated as current on the next
        # resume; the run is retried instead.
        # Publish the reduced current view BEFORE creating pending markers or
        # withdrawing fixed directories.  If the process is interrupted during
        # preparation, compare.py must not see the old full ten-case CSV.
        to_run_names = {c.name for c in to_run}
        try:
            prep_rows = current_rows_now(to_run_names)
            save_csv(prep_rows, current_csv)
            publish_capacity_summary(prep_rows, cap_csv)
            for exp in to_run:
                pending_path(exp).write_text(
                    json.dumps(
                        {"run_fingerprint": run_fps[exp.name], "run_id": run_id},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            for exp in to_run:
                withdraw_published(exp, output_dir)
        except KeyboardInterrupt:
            print(
                "\n准备阶段收到 Ctrl-C / SIGTERM：收敛 pending 与发布目录后退出。",
                file=sys.stderr,
            )
            CANCEL_EVENT.set()
            try:
                prep_rows = current_rows_now(to_run_names)
                save_csv(prep_rows, current_csv)
                publish_capacity_summary(prep_rows, cap_csv)
            except OSError:
                pass
            for exp in to_run:
                try:
                    pending_path(exp).write_text(
                        json.dumps(
                            {"run_fingerprint": run_fps[exp.name], "run_id": run_id},
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    withdraw_published(exp, output_dir)
                except OSError:
                    pass
            return 130

        t_start = time.time()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
        futures: dict[concurrent.futures.Future, Experiment] = {}
        try:
            # Keep submission inside the interrupt handler and register every
            # future incrementally.  Ctrl-C during submission must still cancel
            # queued work and terminate already-started children.
            for c in to_run:
                future = pool.submit(
                    run_one,
                    c,
                    args.timeout,
                    source,
                    run_fps[c.name],
                    output_dir,
                    args.training_threads,
                    predictor_cache_dir,
                    window_config,
                )
                futures[future] = c
            for future in concurrent.futures.as_completed(futures):
                done += 1
                exp = futures[future]
                try:
                    name, row, err, elapsed = future.result()
                except Exception as exc:  # noqa: BLE001 - report worker crash
                    name, row, err, elapsed = exp.name, None, f"worker crashed: {exc}", 0.0
                if not err:
                    # Publishing on the main thread closes the Ctrl-C window where
                    # a worker had already written the fixed metrics path but the
                    # pending marker and CSV were never updated.
                    if current_source(exclude_paths=[output_dir]) != source:
                        err = "source changed before publish; result rejected"
                    else:
                        paths = safe_row_paths(row, output_dir, exp)
                        if paths is None:
                            err = "attempt metrics missing or unsafe for publish"
                        else:
                            try:
                                publish_metrics(*paths)
                                write_publish_marker(row)
                            except Exception as exc:  # noqa: BLE001 - report as failure
                                err = f"publish failed: {exc}"
                    if not err and current_source(exclude_paths=[output_dir]) != source:
                        withdraw_published(exp, output_dir)
                        err = "source changed during publish; result rejected"
                if err:
                    failures.append((name, err))
                    withdraw_published(exp, output_dir)
                    print(f"[{done}/{len(to_run)}] FAIL {name}: {err} ({elapsed}s)", flush=True)
                else:
                    rows_by_name[name] = row
                    current_by_name[name] = row
                    invalid_current.discard(name)
                    history_rows.append(row)
                    ok_names.add(name)
                    save_csv(history_rows, RESULTS_CSV)
                    pending_path(exp).unlink(missing_ok=True)
                    print(
                        f"[{done}/{len(to_run)}] OK   {name:46s} ({elapsed:6.1f}s) | "
                        f"TTFT={row['ttft_mean_ms']:7.2f}ms TPOT={row['tpot_mean_ms']:6.3f}ms "
                        f"E2E={row['e2e_mean_ms']:7.1f}ms out_tps={row['decode_tokens_per_second']:8.0f}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            interrupted = True
            print(
                "\n收到 Ctrl-C / SIGTERM：取消排队任务、终止在跑仿真，并保存已完成结果。",
                file=sys.stderr,
            )
            CANCEL_EVENT.set()
            for future in futures:
                future.cancel()
            _terminate_all()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        # A pending case must never leave a published fixed path behind, including
        # results that finished in a worker while the main loop was interrupted.
        for exp in selected:
            if pending_path(exp).exists():
                withdraw_published(exp, output_dir)

        ordered = ordered_rows()
        save_csv(history_rows, RESULTS_CSV)
        pending_names = sorted(p.stem for p in pending_dir.glob("*.json"))
        pending_set = set(pending_names)
        current_rows = current_rows_now()
        save_csv(current_rows, current_csv)
        cap_summary = publish_capacity_summary(current_rows, cap_csv)

        num_cancelled = max(0, len(to_run) - len(ok_names) - len(failures))
        manifest["valid_current_names"] = sorted(current_by_name)
        manifest["invalid_current_names"] = sorted(
            invalid_current - set(current_by_name)
        )
        manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
        manifest["num_ok"] = len(ok_names)
        manifest["num_failed"] = len(failures)
        manifest["num_cancelled"] = num_cancelled if interrupted else 0
        manifest["interrupted"] = interrupted
        manifest["num_results"] = len(ordered)
        manifest["num_attempts"] = len(history_rows)
        manifest["num_current_results"] = len(current_rows)
        manifest["pending"] = pending_names
        manifest["num_pending"] = len(pending_names)
        manifest["current_results_csv"] = str(current_csv)
        manifest["online_capacity_summary_csv"] = str(cap_csv) if cap_summary else None
        manifest["steady_state_window"] = asdict(window_config)
        manifest["failures"] = [{"name": n, "error": e} for n, e in failures]
        manifest["elapsed_s"] = round(time.time() - t_start, 1)
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
        manifest_path.write_text(manifest_text, encoding="utf-8")
        run_manifest_path.write_text(manifest_text, encoding="utf-8")

        summary_path = output_dir / "summary.md"
        write_summary(ordered, summary_path, manifest, failures, capacity_summary=cap_summary)
        write_summary(ordered, run_summary_path, manifest, failures, capacity_summary=cap_summary)

        print()
        print(
            f"完成：本次运行 {len(ok_names)} 成功，{len(failures)} 失败，"
            f"{manifest['num_cancelled']} 取消；"
            f"目录共 {len(ordered)} 条结果（缓存 {len(selected) - len(to_run)}）"
        )
        print(f"全部结果 : {RESULTS_CSV}")
        print(f"当前源码 : {current_csv}")
        print(f"汇总报告 : {summary_path}")
        print(f"运行清单 : {manifest_path}")
        if interrupted:
            return 130
        if failures:
            print("\n失败列表：")
            for name, err in failures:
                print(f"  - {name}: {err}")
            return 1
        return 0


    finally:
        lock.release()
        signal.signal(signal.SIGTERM, old_sigterm)

if __name__ == "__main__":
    raise SystemExit(main())
