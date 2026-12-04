# Qwen3-4B PD-AF eight-case calibration

These are **simulator** measurements, not a hardware or a steady-state benchmark.
Every case uses exactly **8 H200 cards** (prefill + decode-attention combined)
and **8 HPP2 cards** (one DECODE_FFN replica with TP16 ranks). The
communication profile is the segmented HostBounce recipe: IB 144 Gbit/s, zero
startup latency, HPP2 PCIe at 18 GB/s in the CPU-overhead model, and HPP2
all-reduce at 2128 Gbit/s die2die. Requests are always Poisson, offered QPS
250, 128 requests, seed 42, 512 input tokens and 64 output tokens. `AF` denotes
the configured number of microbatches, not a measured speedup.

## Publishing a comparison

From the repository root, with Python 3.10+:

```sh
python -m tests.performance.qwen3_4b_pdaf.compare before.csv candidate.csv results/
```

Both inputs need `name`, `ttft_mean_ms`, `tpot_mean_ms`, `decode_tokens_per_second`.
Supply `total_requests` and `completed_requests` from each run’s
`system_metrics.json` on both sides, not the configured count.
For case identity, include the parameter columns (P/D replicas, P/D TP, AF
depth, stream count, arrival pattern, QPS, seed and lengths).
`parameters_from_config` reads them from the resolved run config; they are
checked against the fixed eight-case matrix.

The candidate also needs `prefill_e2e_mean_ms` and `prefill_util` (fraction in
[0,1], or literal `NA` if absent). Both inputs must carry `m2n_bw_gbps`,
`cc_intra_node_bandwidth_gbps` and `cc_network_bandwidth_gbps` for all eight
cases, and both sides must describe the same profile. Mixing a 366 Gbps
baseline with a 144 Gbps candidate, or a 2984 Gbps ring with 2128 Gbps, fails.

Generate a baseline and candidate from two code revisions with:

```sh
./run_experiments.sh --suite calibration8 --output-dir calib_before
./run_experiments.sh --suite calibration8 --output-dir calib_after
```

All eight named cases must exist exactly once on each side. Missing, duplicate
and invalid pairs fail before either published CSV is replaced. Use a **new
output directory** for each publication; previous batches are immutable. The
two CSVs become visible together in a single same-filesystem directory rename.

Output throughput is total generated decode tokens divided by total simulated
wall time (including drain); TTFT and TPOT are means over completed requests.
Do not combine results from the old 16-card burst sweeps with this matrix.

## Historical sample

The previous 16-card, ten-case sample is kept only for provenance at
[`historical_16card_calibrated_cases.csv`](historical_16card_calibrated_cases.csv).
It uses the pre-migration 366/2984/292.8 profile and is **not** accepted by the
current eight-case comparison.
