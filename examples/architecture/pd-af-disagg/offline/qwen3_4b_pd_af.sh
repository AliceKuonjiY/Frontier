#!/bin/bash
# Qwen3-4B PD-AF simulation with the filled profiling package.
#
# Data layout expected under data/profiling:
#   compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv
#   compute/h200/Qwen3-4B/{linear_op.csv,linear_op_kernel_only.csv,
#                          attention.csv,attention_kernel_only.csv}
#   cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv
#   network/a2f_h200_to_hpp2/m2n_transfer_lut.csv
#   network/hpp2_16rank/{all_reduce.csv,weight_stream_lut.csv}
#   network/h200_prefill_to_decode_attn/kv_cache_transfer_lut.csv
#
# The analytical M2N/CC settings and KV LUT contract below match those tables:
#   M2N HostBounce (segmented): IB 144 Gbps + per-layer HPP2 PCIe 18 GB/s
#     - the IB segment is priced by the analytical M2N bandwidth
#     - the PCIe segment is priced by the per-layer HPP2 CPU-overhead table
#     - the two segments are serial; do not also use the 72 Gbps
#       HostBounce single-segment effective bandwidth
#   KV Cache Transfer (LUT-driven by PD node placement):
#     - <=8 H200 total (same_node):  NVLink_IntraNode (measured LUT, ~3172.5 Gbps / 0.0208 ms)
#     - >8 H200 total (cross_node):  RDMA_IB_400G_Direct (400 Gbps SOL, ~1.51 ms @ 512 tok)
#   HPP2 ring:  die2die 266 GB/s (2128 Gbps) default; SuperLink 18 GB/s
#                (144 Gbps) via HPP2_ALLREDUCE_LINK=superlink
#
# Topology & scheduler overrides:
#   PREFILL_REPLICAS / PREFILL_TP         default 1 / 8
#   DECODE_ATTN_REPLICAS / DECODE_ATTN_TP default 1 / 8
#   MAX_TOKENS_IN_BATCH                   default 8192 (PREFILL & DECODE_ATTN)
#   PREFILL_MAX_TOKENS_IN_BATCH / DECODE_ATTN_MAX_TOKENS_IN_BATCH
#   PREFILL_ENABLE_CHUNKED_PREFILL        default true
#   PREFILL_LONG_PREFILL_TOKEN_THRESHOLD  default 0 (disabled)
#   NUM_BLOCKS                            default 4096 (0 = MemoryPlanner auto)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_ID="${RUN_ID:-qwen3_4b_pd_af_baseline}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/qwen3-4b-pd-af}"
NUM_REQUESTS="${NUM_REQUESTS:-8}"
PREFILL_TOKENS="${PREFILL_TOKENS:-512}"
DECODE_TOKENS="${DECODE_TOKENS:-64}"
ARRIVAL_PATTERN="${ARRIVAL_PATTERN:-burst}"
PREFILL_REPLICAS="${PREFILL_REPLICAS:-1}"
PREFILL_TP="${PREFILL_TP:-8}"
DECODE_ATTN_REPLICAS="${DECODE_ATTN_REPLICAS:-1}"
DECODE_ATTN_TP="${DECODE_ATTN_TP:-8}"
DECODE_FFN_REPLICAS="${DECODE_FFN_REPLICAS:-1}"
WEIGHT_STREAM_LAYERS="${WEIGHT_STREAM_LAYERS:-2}"
WEIGHT_STREAM_BANDWIDTH_MODE="${WEIGHT_STREAM_BANDWIDTH_MODE:-per_rank}"
WEIGHT_STREAM_OVERLAP_MODE="${WEIGHT_STREAM_OVERLAP_MODE:-none}"
WEIGHT_STREAM_AGGREGATE_BW_GBPS="${WEIGHT_STREAM_AGGREGATE_BW_GBPS:-}"
WEIGHT_STREAM_PER_CARD_BW_GBPS="${WEIGHT_STREAM_PER_CARD_BW_GBPS:-}"
FFN_ACTIVATION_BYTES_PER_TOKEN="${FFN_ACTIVATION_BYTES_PER_TOKEN:-}"
FFN_WORKSPACE_BYTES="${FFN_WORKSPACE_BYTES:-}"
HPP2_USABLE_MEMORY_MB="${HPP2_USABLE_MEMORY_MB:-170}"
HPP2_PLANNING_OVERHEAD_MB="${HPP2_PLANNING_OVERHEAD_MB:-10}"
HPP2_M2N_BANDWIDTH_GBPS="${HPP2_M2N_BANDWIDTH_GBPS:-144.0}"
HPP2_M2N_PROTOCOL="${HPP2_M2N_PROTOCOL:-host_bounce}"
HPP2_M2N_LATENCY_MS="${HPP2_M2N_LATENCY_MS:-0.0}"
HPP2_SKIP_ENDPOINT_OVERHEAD="${HPP2_SKIP_ENDPOINT_OVERHEAD:-0}"
HPP2_ALLREDUCE_LINK="${HPP2_ALLREDUCE_LINK:-die2die}"
HPP2_SOL_TIMING_BOUND="${HPP2_SOL_TIMING_BOUND:-default}"
HPP2_KERNEL_GAP_US="${HPP2_KERNEL_GAP_US:-}"
AF_MICRO_BATCH="${AF_MICRO_BATCH:-1}"
DECODE_ATTN_MICRO_BATCH_SIZE="${DECODE_ATTN_MICRO_BATCH_SIZE:-8}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-8192}"
PREFILL_MAX_TOKENS_IN_BATCH="${PREFILL_MAX_TOKENS_IN_BATCH:-$MAX_TOKENS_IN_BATCH}"
DECODE_ATTN_MAX_TOKENS_IN_BATCH="${DECODE_ATTN_MAX_TOKENS_IN_BATCH:-$MAX_TOKENS_IN_BATCH}"
# Keep threshold=0 so 512-tok prompts are not split into 64-tok chunks (< min profiled 128).
PREFILL_ENABLE_CHUNKED_PREFILL="${PREFILL_ENABLE_CHUNKED_PREFILL:-true}"
PREFILL_LONG_PREFILL_TOKEN_THRESHOLD="${PREFILL_LONG_PREFILL_TOKEN_THRESHOLD:-0}"
NUM_BLOCKS="${NUM_BLOCKS:-4096}"
KV_LUT_PATH="${KV_LUT_PATH-data/profiling/network/h200_prefill_to_decode_attn/kv_cache_transfer_lut.csv}"
KV_PD_PLACEMENT="${KV_PD_PLACEMENT:-auto}"
KV_LINK_TYPE="${KV_LINK_TYPE:-}"
KV_LUT_PRICING_MODE="${KV_LUT_PRICING_MODE:-piecewise_linear}"
KV_EXTRA_LATENCY_MS="${KV_EXTRA_LATENCY_MS:-0.0}"
KV_ALLOW_INFEASIBLE_PLACEMENT="${KV_ALLOW_INFEASIBLE_PLACEMENT:-0}"

# Validate and normalize integer overrides before CLI/arithmetic (leading zeros -> base 10).
for int_var in \
  PREFILL_REPLICAS PREFILL_TP DECODE_ATTN_REPLICAS DECODE_ATTN_TP DECODE_FFN_REPLICAS \
  PREFILL_MAX_TOKENS_IN_BATCH DECODE_ATTN_MAX_TOKENS_IN_BATCH \
  PREFILL_LONG_PREFILL_TOKEN_THRESHOLD NUM_BLOCKS; do
  int_value="${!int_var}"
  kind="positive"
  if [[ "$int_var" == "PREFILL_LONG_PREFILL_TOKEN_THRESHOLD" || "$int_var" == "NUM_BLOCKS" ]]; then
    kind="non-negative"
  fi
  if [[ ! "$int_value" =~ ^[0-9]+$ ]] || { [ "$kind" = "positive" ] && (( 10#$int_value <= 0 )); }; then
    echo "ERROR: $int_var must be a $kind decimal integer, got '$int_value'" >&2
    exit 2
  fi
  printf -v "$int_var" '%d' "$((10#$int_value))"
done

if [ "$PREFILL_ENABLE_CHUNKED_PREFILL" != "true" ] && [ "$PREFILL_ENABLE_CHUNKED_PREFILL" != "false" ]; then
  echo "ERROR: PREFILL_ENABLE_CHUNKED_PREFILL must be true or false, got '$PREFILL_ENABLE_CHUNKED_PREFILL'" >&2
  exit 2
fi
if (( PREFILL_LONG_PREFILL_TOKEN_THRESHOLD > 0 )) && [ "$PREFILL_ENABLE_CHUNKED_PREFILL" != "true" ]; then
  echo "ERROR: PREFILL_LONG_PREFILL_TOKEN_THRESHOLD ($PREFILL_LONG_PREFILL_TOKEN_THRESHOLD) > 0 requires PREFILL_ENABLE_CHUNKED_PREFILL=true" >&2
  exit 2
fi

H200_PREFILL_CARDS=$(( PREFILL_REPLICAS * PREFILL_TP ))
H200_DECODE_CARDS=$(( DECODE_ATTN_REPLICAS * DECODE_ATTN_TP ))
H200_TOTAL_CARDS=$(( H200_PREFILL_CARDS + H200_DECODE_CARDS ))

if [[ ! "$HPP2_M2N_BANDWIDTH_GBPS" =~ ^[0-9]+([.][0-9]+)?$ ]] || \
  ! awk -v v="$HPP2_M2N_BANDWIDTH_GBPS" 'BEGIN { exit !(v > 0) }'; then
  echo "ERROR: HPP2_M2N_BANDWIDTH_GBPS must be a positive number, got '$HPP2_M2N_BANDWIDTH_GBPS'" >&2
  exit 2
fi

case "$HPP2_M2N_PROTOCOL" in
  host_bounce|rdma) ;;
  *)
    echo "ERROR: HPP2_M2N_PROTOCOL must be host_bounce or rdma, got '$HPP2_M2N_PROTOCOL'" >&2
    exit 2
    ;;
esac

if [[ ! "$HPP2_M2N_LATENCY_MS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "ERROR: HPP2_M2N_LATENCY_MS must be a non-negative number in milliseconds, got '$HPP2_M2N_LATENCY_MS'" >&2
  exit 2
fi

if [ "$HPP2_SKIP_ENDPOINT_OVERHEAD" != "0" ] && [ "$HPP2_SKIP_ENDPOINT_OVERHEAD" != "1" ]; then
  echo "ERROR: HPP2_SKIP_ENDPOINT_OVERHEAD must be 0 or 1, got '$HPP2_SKIP_ENDPOINT_OVERHEAD'" >&2
  exit 2
fi

if [ "$HPP2_SKIP_ENDPOINT_OVERHEAD" = "1" ]; then
  if [ "$WEIGHT_STREAM_LAYERS" != "0" ] || [ "$HPP2_M2N_PROTOCOL" != "rdma" ]; then
    echo "ERROR: HPP2_SKIP_ENDPOINT_OVERHEAD=1 (zero PCIe/weight-stream endpoint model) requires WEIGHT_STREAM_LAYERS=0 and HPP2_M2N_PROTOCOL=rdma (got WEIGHT_STREAM_LAYERS=$WEIGHT_STREAM_LAYERS, HPP2_M2N_PROTOCOL=$HPP2_M2N_PROTOCOL)." >&2
    exit 2
  fi
elif [ "$HPP2_M2N_PROTOCOL" = "rdma" ]; then
  echo "ERROR: HPP2_M2N_PROTOCOL=rdma requires HPP2_SKIP_ENDPOINT_OVERHEAD=1 and WEIGHT_STREAM_LAYERS=0 (otherwise the HPP2 HostBounce PCIe CPU-overhead table is still billed under an rdma label)." >&2
  exit 2
fi

case "$HPP2_ALLREDUCE_LINK" in
  die2die)
    HPP2_INTRA_NODE_BW_GBPS="2128.0"   # 266 GB/s die2die per rank
    HPP2_NETWORK_BW_GBPS="144.0"       # 18 GB/s cross-node IB
    HPP2_ALLREDUCE_TABLE="data/profiling/network/hpp2_16rank/all_reduce.csv"
    ;;
  superlink)
    HPP2_INTRA_NODE_BW_GBPS="144.0"    # 18 GB/s SuperLink per rank
    HPP2_NETWORK_BW_GBPS="144.0"       # 18 GB/s cross-node IB
    HPP2_ALLREDUCE_TABLE="data/profiling/network/hpp2_16rank/all_reduce_superlink.csv"
    ;;
  *)
    echo "ERROR: HPP2_ALLREDUCE_LINK must be die2die or superlink, got '$HPP2_ALLREDUCE_LINK'" >&2
    exit 2
    ;;
esac

case "$HPP2_SOL_TIMING_BOUND" in
  default|roofline|serial) ;;
  *)
    echo "ERROR: HPP2_SOL_TIMING_BOUND must be default, roofline, or serial; got '$HPP2_SOL_TIMING_BOUND'" >&2
    exit 2
    ;;
esac

if [ -n "$HPP2_KERNEL_GAP_US" ] && [[ ! "$HPP2_KERNEL_GAP_US" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "ERROR: HPP2_KERNEL_GAP_US must be a non-negative number in microseconds, got '$HPP2_KERNEL_GAP_US'" >&2
  exit 2
fi

if [ "$KV_PD_PLACEMENT" = "same_node" ] && [ "$H200_TOTAL_CARDS" -gt 8 ] && [ "$#" -eq 0 ]; then
  if [ "$KV_ALLOW_INFEASIBLE_PLACEMENT" != "1" ]; then
    echo "ERROR: KV_PD_PLACEMENT=same_node is infeasible for ${H200_PREFILL_CARDS}P + ${H200_DECODE_CARDS}D = ${H200_TOTAL_CARDS} H200 GPUs (> 8/node)." >&2
    echo "       Use KV_PD_PLACEMENT=auto/cross_node for RDMA_IB_400G_Direct, or set KV_ALLOW_INFEASIBLE_PLACEMENT=1 for sensitivity." >&2
    exit 2
  fi
  echo "WARNING: Running infeasible KV_PD_PLACEMENT=same_node on ${H200_TOTAL_CARDS} H200 GPUs with KV_ALLOW_INFEASIBLE_PLACEMENT=1." >&2
fi

cd "$REPO_ROOT"

MODEL_JSON="data/config/models/Qwen3-4B.json"
REQUIRED=(
  "$MODEL_JSON"
  "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv"
  "data/profiling/compute/h200/Qwen3-4B/linear_op.csv"
  "data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv"
  "data/profiling/compute/h200/Qwen3-4B/attention.csv"
  "data/profiling/compute/h200/Qwen3-4B/attention_kernel_only.csv"
  "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv"
  "data/profiling/network/a2f_h200_to_hpp2/m2n_transfer_lut.csv"
  "$HPP2_ALLREDUCE_TABLE"
  "data/profiling/network/hpp2_16rank/weight_stream_lut.csv"
)
for path in "${REQUIRED[@]}"; do
  if [ ! -f "$path" ]; then
    echo "ERROR: missing required profiling file: $path" >&2
    exit 2
  fi
done

# The per-layer HPP2 CPU overhead is the HostBounce PCIe segment.
# Warn if a replacement table no longer declares that source.
HPP2_CPU_OVERHEAD_TABLE="data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv"
if ! grep -qi "hostbounce" "$HPP2_CPU_OVERHEAD_TABLE"; then
  echo "WARNING: $HPP2_CPU_OVERHEAD_TABLE does not declare a hostbounce source;" >&2
  echo "         per-layer prepare/process may no longer be the HostBounce PCIe segment." >&2
fi

case "$WEIGHT_STREAM_BANDWIDTH_MODE" in
  per_rank|aggregate_limited) ;;
  *)
    echo "ERROR: WEIGHT_STREAM_BANDWIDTH_MODE must be per_rank or aggregate_limited, got '$WEIGHT_STREAM_BANDWIDTH_MODE'" >&2
    exit 2
    ;;
esac

case "$WEIGHT_STREAM_OVERLAP_MODE" in
  none|prefetch|double_buffer) ;;
  *)
    echo "ERROR: WEIGHT_STREAM_OVERLAP_MODE must be none, prefetch, or double_buffer, got '$WEIGHT_STREAM_OVERLAP_MODE'" >&2
    exit 2
    ;;
esac

case "$WEIGHT_STREAM_LAYERS" in
  0)
    if [ "$HPP2_SKIP_ENDPOINT_OVERHEAD" = "1" ]; then
      # Direct-M2N / full-SRAM architectural ceiling mode: omit the HostBounce
      # PCIe endpoint table completely (weight streaming + PCIe activation = 0).
      CPU_OVERHEAD_TEMPLATE=""
      echo "WARNING: [DIRECT_M2N_ARCHITECTURAL_CEILING] HPP2_SKIP_ENDPOINT_OVERHEAD=1 disables HPP2 HostBounce PCIe endpoint modeling (WEIGHT_STREAM_LAYERS=0, HPP2_M2N_PROTOCOL=$HPP2_M2N_PROTOCOL, HPP2_M2N_LATENCY_MS=$HPP2_M2N_LATENCY_MS)." >&2
    else
      # Pass the HPP2 base table explicitly.  Omitting the flag would let the
      # predictor auto-discover the new H200 canonical table, which would add
      # Decode-Attention host time only in the non-streaming arm.  H200 has TP8
      # while this table has TP16 rows, so H200 host terms stay zero.
      CPU_OVERHEAD_TEMPLATE="$HPP2_CPU_OVERHEAD_TABLE"
    fi
    ;;
  1|2|3)
    STREAM_CPU_OVERHEAD_FILE="data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only_stream${WEIGHT_STREAM_LAYERS}.csv"
    if [ ! -f "$STREAM_CPU_OVERHEAD_FILE" ]; then
      echo "ERROR: missing stream CPU-overhead table: $STREAM_CPU_OVERHEAD_FILE" >&2
      exit 2
    fi
    # Keep {NETWORK_DEVICE}/{MODEL} placeholders so only hpp2_16rank resolves
    # the HPP2 streaming table while h200_dgx stays unpopulated (host term = 0).
    CPU_OVERHEAD_TEMPLATE="./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads_kernel_only_stream${WEIGHT_STREAM_LAYERS}.csv"
    ;;
  *)
    echo "ERROR: WEIGHT_STREAM_LAYERS must be 0, 1, 2, or 3; got $WEIGHT_STREAM_LAYERS" >&2
    exit 2
    ;;
esac

CLI_OVERRIDES_FFN_BUDGET=0
for arg in "$@"; do
  case "$arg" in
    --cluster_config_decode_ffn_replica_config_streamed_ffn_layers|--cluster_config_decode_ffn_replica_config_streamed_ffn_layers=*)
      echo "ERROR: Do not pass $arg via trailing script arguments; set WEIGHT_STREAM_LAYERS=<0|1|2|3> so the matching stream CPU-overhead table and SRAM guard stay in sync." >&2
      exit 2
      ;;
    --cluster_config_decode_ffn_replica_config_usable_memory_mb|--cluster_config_decode_ffn_replica_config_usable_memory_mb=*|\
    --cluster_config_decode_ffn_replica_config_planning_overhead_mb|--cluster_config_decode_ffn_replica_config_planning_overhead_mb=*|\
    --cluster_config_decode_ffn_replica_config_weight_stream_overlap_mode|--cluster_config_decode_ffn_replica_config_weight_stream_overlap_mode=*|\
    --cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size|--cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size=*)
      CLI_OVERRIDES_FFN_BUDGET=1
      ;;
  esac
done

# Validate HPP2 SRAM budget env inputs before applying the TP16 guard.
if ! awk -v u="$HPP2_USABLE_MEMORY_MB" -v o="$HPP2_PLANNING_OVERHEAD_MB" \
  'BEGIN { num = "^[0-9]+(\\.[0-9]+)?$"; exit !(u ~ num && o ~ num && u > 0 && u <= 192 && o >= 0 && o < u) }'; then
  echo "ERROR: Invalid HPP2 SRAM budget (HPP2_USABLE_MEMORY_MB=${HPP2_USABLE_MEMORY_MB}, HPP2_PLANNING_OVERHEAD_MB=${HPP2_PLANNING_OVERHEAD_MB}); require numeric 0 < usable <= 192 MiB and 0 <= overhead < usable MiB." >&2
  exit 2
fi

# Strict binary MiB HPP2 SRAM guard: 170 MiB usable - 10 MiB overhead = 160 MiB.
# At TP16, one layer is 4,669,440 B = 4.453125 MiB. Single-buffer modes (none/prefetch)
# reserve 1 staging buffer (stream 0/1 -> 36 layers = 160.3125 MiB -> infeasible);
# double_buffer reserves 2 staging buffers (stream 0/1/2 -> >=36 layers -> infeasible,
# requiring WEIGHT_STREAM_LAYERS=3 -> 35 layers = 155.859375 MiB).
if [ "$WEIGHT_STREAM_LAYERS" = "0" ]; then
  STAGING_BUFFERS=0
elif [ "$WEIGHT_STREAM_OVERLAP_MODE" = "double_buffer" ]; then
  STAGING_BUFFERS=2
else
  STAGING_BUFFERS=1
fi
ON_CHIP_LAYERS=$(( 36 - WEIGHT_STREAM_LAYERS + STAGING_BUFFERS ))
if (( ON_CHIP_LAYERS >= 36 )); then
  REQUIRED_ON_CHIP_MIB="$(awk -v n="$ON_CHIP_LAYERS" 'BEGIN { printf "%.6f", n * 4669440 / 1048576 }')"
  REQUIRED_ON_CHIP_MIB_FMT="$(awk -v n="$ON_CHIP_LAYERS" 'BEGIN { printf "%.2f", n * 4669440 / 1048576 }')"
  if [ "$CLI_OVERRIDES_FFN_BUDGET" = "1" ]; then
    echo "WARNING: Deferring WEIGHT_STREAM_LAYERS=$WEIGHT_STREAM_LAYERS (overlap=$WEIGHT_STREAM_OVERLAP_MODE) HPP2 SRAM check to MemoryPlanner due to trailing CLI decode-FFN budget/TP override." >&2
  elif awk -v u="$HPP2_USABLE_MEMORY_MB" -v o="$HPP2_PLANNING_OVERHEAD_MB" -v req="$REQUIRED_ON_CHIP_MIB" \
    'BEGIN { exit !((u - o) > req) }'; then
    echo "WARNING: Running WEIGHT_STREAM_LAYERS=$WEIGHT_STREAM_LAYERS (overlap=$WEIGHT_STREAM_OVERLAP_MODE, ${ON_CHIP_LAYERS} on-chip layers = ${REQUIRED_ON_CHIP_MIB_FMT} MiB) with relaxed HPP2 SRAM budget (usable=${HPP2_USABLE_MEMORY_MB} MiB, overhead=${HPP2_PLANNING_OVERHEAD_MB} MiB; default 170/10 MiB is infeasible)." >&2
  else
    echo "ERROR: WEIGHT_STREAM_LAYERS=$WEIGHT_STREAM_LAYERS with WEIGHT_STREAM_OVERLAP_MODE=$WEIGHT_STREAM_OVERLAP_MODE (${STAGING_BUFFERS} staging buffer(s)) requires ${REQUIRED_ON_CHIP_MIB_FMT} MiB + ${HPP2_PLANNING_OVERHEAD_MB} MiB > ${HPP2_USABLE_MEMORY_MB} MiB usable SRAM (default 170.00 MiB usable / 10.00 MiB overhead, nominal 192 MiB)." >&2
    if [ "$WEIGHT_STREAM_OVERLAP_MODE" = "double_buffer" ]; then
      echo "       Use WEIGHT_STREAM_LAYERS=3 with double_buffer (33 resident + 2 staging = 155.86 + 10.00 = 165.86 MiB), or switch WEIGHT_STREAM_OVERLAP_MODE=none/prefetch with WEIGHT_STREAM_LAYERS=2." >&2
    else
      echo "       Use WEIGHT_STREAM_LAYERS=2 (155.86 + 10.00 = 165.86 MiB) or 3 (151.41 + 10.00 = 161.41 MiB), or override HPP2_USABLE_MEMORY_MB / HPP2_PLANNING_OVERHEAD_MB for diagnostics." >&2
    fi
    exit 2
  fi
fi

case "$ARRIVAL_PATTERN" in
  burst)
    ARRIVAL_ARGS=(--interval_generator_config_type static)
    ARRIVAL_DESCRIPTION="all requests arrive at time 0"
    if [ -n "${QPS:-}" ]; then
      echo "Note: QPS is ignored for a burst; set ARRIVAL_PATTERN=poisson to use QPS." >&2
    fi
    ;;
  poisson)
    QPS="${QPS:-1.0}"
    ARRIVAL_ARGS=(--interval_generator_config_type poisson
                  --poisson_request_interval_generator_config_qps "$QPS"
                  --offline_use_generated_request_arrivals)
    ARRIVAL_DESCRIPTION="Poisson arrivals, offered QPS=$QPS"
    ;;
  *)
    echo "ERROR: ARRIVAL_PATTERN must be burst or poisson; got $ARRIVAL_PATTERN" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT_DIR"

CMD=(
  "$PYTHON_BIN" -m frontier.main
  --simulation_mode offline
  --sys_arch pd-af-disaggregation
  --no-enable_parallel_clusters

  --cluster_config_prefill_cluster_num_replicas "$PREFILL_REPLICAS"
  --cluster_config_decode_attn_cluster_num_replicas "$DECODE_ATTN_REPLICAS"
  --cluster_config_decode_ffn_cluster_num_replicas "$DECODE_FFN_REPLICAS"

  --cluster_config_decode_attn_af_pipeline_num_micro_batch "$AF_MICRO_BATCH"
  --cluster_config_decode_ffn_af_pipeline_num_micro_batch "$AF_MICRO_BATCH"
  --cluster_config_decode_attn_micro_batch_size "$DECODE_ATTN_MICRO_BATCH_SIZE"

  # PREFILL: H200, dense attention TP=PREFILL_TP.  The dense FFN follows attn TP;
  # moe_tp only satisfies the shared role contract and is unused by a dense FFN.
  --cluster_config_prefill_replica_config_num_pipeline_stages 1
  --cluster_config_prefill_replica_config_attn_tensor_parallel_size "$PREFILL_TP"
  --cluster_config_prefill_replica_config_moe_tensor_parallel_size "$PREFILL_TP"
  --cluster_config_prefill_replica_config_moe_expert_parallel_size 1
  --cluster_config_prefill_replica_config_total_expert_num 1
  --cluster_config_prefill_replica_config_router_topk 1
  --cluster_config_prefill_replica_config_device h200
  --cluster_config_prefill_replica_config_network_device h200_dgx
  --cluster_config_prefill_replica_config_memory_margin_fraction 0.2

  # DECODE_ATTN: H200, dense attention TP=DECODE_ATTN_TP.
  --cluster_config_decode_attn_replica_config_num_pipeline_stages 1
  --cluster_config_decode_attn_replica_config_attn_tensor_parallel_size "$DECODE_ATTN_TP"
  --cluster_config_decode_attn_replica_config_device h200
  --cluster_config_decode_attn_replica_config_network_device h200_dgx
  --cluster_config_decode_attn_replica_config_memory_margin_fraction 0.2

  # DECODE_FFN: 8x HPP2 = 16 dies/ranks, dense FFN TP16.
  # The CPU-overhead loader selects moe_tensor_parallel_size for DECODE_FFN,
  # so attn_tensor_parallel_size stays at its default.
  --cluster_config_decode_ffn_replica_config_num_pipeline_stages 1
  --cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size 16
  --cluster_config_decode_ffn_replica_config_moe_expert_parallel_size 1
  --cluster_config_decode_ffn_replica_config_total_expert_num 1
  --cluster_config_decode_ffn_replica_config_router_topk 1
  --cluster_config_decode_ffn_replica_config_device hpp2
  --cluster_config_decode_ffn_replica_config_streamed_ffn_layers "$WEIGHT_STREAM_LAYERS"
  --cluster_config_decode_ffn_replica_config_weight_stream_bandwidth_mode "$WEIGHT_STREAM_BANDWIDTH_MODE"
  --cluster_config_decode_ffn_replica_config_weight_stream_overlap_mode "$WEIGHT_STREAM_OVERLAP_MODE"
  --cluster_config_decode_ffn_replica_config_usable_memory_mb "$HPP2_USABLE_MEMORY_MB"
  --cluster_config_decode_ffn_replica_config_planning_overhead_mb "$HPP2_PLANNING_OVERHEAD_MB"
  --cluster_config_decode_ffn_replica_config_network_device hpp2_16rank
  --cluster_config_decode_ffn_replica_config_memory_margin_fraction 0.0

  # Role-scoped replica schedulers (base replica_scheduler_config_type defaults to sarathi;
  # block_size stays fixed at 16 to match attention.csv and the shared predictor loader).
  --cluster_config_prefill_replica_scheduler_config_type vllm_v1
  --cluster_config_prefill_replica_scheduler_config_max_tokens_in_batch "$PREFILL_MAX_TOKENS_IN_BATCH"
  --cluster_config_prefill_replica_scheduler_config_long_prefill_token_threshold "$PREFILL_LONG_PREFILL_TOKEN_THRESHOLD"
  --cluster_config_prefill_replica_scheduler_config_block_size 16
  --cluster_config_prefill_replica_scheduler_config_num_blocks "$NUM_BLOCKS"
  --cluster_config_decode_attn_replica_scheduler_config_type vllm_v1
  --cluster_config_decode_attn_replica_scheduler_config_max_tokens_in_batch "$DECODE_ATTN_MAX_TOKENS_IN_BATCH"
  --cluster_config_decode_attn_replica_scheduler_config_block_size 16
  --cluster_config_decode_attn_replica_scheduler_config_num_blocks "$NUM_BLOCKS"
  --cluster_config_decode_ffn_replica_scheduler_config_type orca

  --cc_backend_config_type analytical
  --m2n_transfer_config_type analytical
  --kv_cache_transfer_config_type analytical

  # Fitted from the filled M2N / all-reduce LUTs; KV transfer is priced directly
  # from kv_cache_transfer_lut.csv according to PD node placement (auto: <=8 H200
  # -> NVLink_IntraNode, >8 H200 -> RDMA_IB_400G_Direct).
  # M2N HostBounce is segmented: 144 Gbps is the IB segment; the per-layer
  # PCIe segment is carried by the HPP2 CPU-overhead table (18 GB/s).
  --analytical_m2_n_transfer_config_p2p_protocol "$HPP2_M2N_PROTOCOL"
  --analytical_m2_n_transfer_config_memory_bandwidth_gbps "$HPP2_M2N_BANDWIDTH_GBPS"
  --analytical_m2_n_transfer_config_network_latency_ms "$HPP2_M2N_LATENCY_MS"
  --no-analytical_m2_n_transfer_config_enable_p2p_optimization
  --analytical_kv_cache_transfer_config_pd_placement "$KV_PD_PLACEMENT"
  --analytical_kv_cache_transfer_config_lut_pricing_mode "$KV_LUT_PRICING_MODE"
  --analytical_kv_cache_transfer_config_extra_latency_ms "$KV_EXTRA_LATENCY_MS"
  # H200 clusters keep the existing NVLink/RDMA analytical CC settings.
  --analytical_cc_backend_config_intra_node_bandwidth_gbps 2984.0
  --analytical_cc_backend_config_network_bandwidth_gbps 292.8
  --analytical_cc_backend_config_network_latency_us 0.0
  # HPP2 DECODE_FFN uses the 18 GB/s project profile: die2die 266 GB/s
  # (2128 Gbps) by default, or SuperLink 18 GB/s (144 Gbps) with
  # HPP2_ALLREDUCE_LINK=superlink.
  --cluster_config_decode_ffn_cc_backend_config_intra_node_bandwidth_gbps "$HPP2_INTRA_NODE_BW_GBPS"
  --cluster_config_decode_ffn_cc_backend_config_network_bandwidth_gbps "$HPP2_NETWORK_BW_GBPS"

  --replica_config_model_name Qwen3-4B
  --replica_config_moe_routing_distribution_type balanced
  --replica_config_moe_routing_seed 42

  --request_generator_config_type synthetic
  --synthetic_request_generator_config_num_requests "$NUM_REQUESTS"
  --length_generator_config_type fixed
  --fixed_request_length_generator_config_prefill_tokens "$PREFILL_TOKENS"
  --fixed_request_length_generator_config_decode_tokens "$DECODE_TOKENS"
  "${ARRIVAL_ARGS[@]}"

  # Use the filled HPP2 CPU-overhead table unless HPP2_SKIP_ENDPOINT_OVERHEAD=1
  # explicitly selects the Direct-M2N architectural ceiling mode.
  --random_forrest_execution_time_predictor_config_k_fold_cv_splits 3
  # The canonical Qwen3-4B H200 kernel_gap.csv is for CO/PD. PD-AF rejects
  # any existing gap table, so point the predictor at an empty path.
  --random_forrest_execution_time_predictor_config_kernel_gap_input_file ""
  # The canonical CUDA_EVENT CPU table carries forward_launch, which PD-AF
  # rejects for two-stream eager pricing. PD-AF keeps the kernel-only HPP2
  # table below; disable the CUDA_EVENT table.
  --random_forrest_execution_time_predictor_config_cpu_overhead_input_file ""

  --metrics_config_output_dir "$OUT_DIR"
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --metrics_config_store_request_metrics
  --metrics_config_store_batch_metrics
  --metrics_config_store_token_completion_metrics
  --metrics_config_store_utilization_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
)

if [ "$PREFILL_ENABLE_CHUNKED_PREFILL" = "true" ]; then
  CMD+=(--cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill)
else
  CMD+=(--no-cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill)
fi

if [ -n "$KV_LUT_PATH" ]; then
  if [ ! -f "$KV_LUT_PATH" ]; then
    echo "ERROR: missing KV cache transfer LUT file: $KV_LUT_PATH" >&2
    exit 2
  fi
  CMD+=(
    --analytical_kv_cache_transfer_config_lut_path "$KV_LUT_PATH"
  )
fi

if [ -n "$KV_LINK_TYPE" ]; then
  CMD+=(
    --analytical_kv_cache_transfer_config_link_type "$KV_LINK_TYPE"
  )
fi

if [ "$KV_ALLOW_INFEASIBLE_PLACEMENT" = "1" ]; then
  CMD+=(
    --analytical_kv_cache_transfer_config_allow_infeasible_placement_override
  )
fi

for pair in \
  "WEIGHT_STREAM_AGGREGATE_BW_GBPS:--cluster_config_decode_ffn_replica_config_weight_stream_aggregate_bandwidth_gbps" \
  "WEIGHT_STREAM_PER_CARD_BW_GBPS:--cluster_config_decode_ffn_replica_config_weight_stream_per_card_bandwidth_gbps" \
  "FFN_ACTIVATION_BYTES_PER_TOKEN:--cluster_config_decode_ffn_replica_config_ffn_activation_bytes_per_token" \
  "FFN_WORKSPACE_BYTES:--cluster_config_decode_ffn_replica_config_ffn_workspace_bytes"; do
  env_name="${pair%%:*}"
  cli_flag="${pair#*:}"
  if [ -n "${!env_name}" ]; then
    CMD+=("$cli_flag" "${!env_name}")
  fi
done

if [ "$HPP2_SKIP_ENDPOINT_OVERHEAD" = "1" ]; then
  CMD+=(--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling)
else
  CMD+=(--no-random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling)
fi

if [ -n "$CPU_OVERHEAD_TEMPLATE" ]; then
  CMD+=(
    --random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file
    "$CPU_OVERHEAD_TEMPLATE"
  )
fi

if [ "$HPP2_SOL_TIMING_BOUND" != "default" ]; then
  CMD+=(
    --cluster_config_decode_ffn_execution_time_predictor_config_sol_timing_bound
    "$HPP2_SOL_TIMING_BOUND"
  )
fi

if [ -n "$HPP2_KERNEL_GAP_US" ]; then
  CMD+=(
    --cluster_config_decode_ffn_execution_time_predictor_config_kernel_gap_us
    "$HPP2_KERNEL_GAP_US"
  )
fi

if [ "$#" -gt 0 ]; then
  CMD+=("$@")
fi

echo "========================================================="
echo " Qwen3-4B PD-AF"
echo " model: Qwen3-4B"
echo " PREFILL:    ${PREFILL_REPLICAS}x h200 TP${PREFILL_TP} (${H200_PREFILL_CARDS} GPU)"
echo " DECODE_ATTN:${DECODE_ATTN_REPLICAS}x h200 TP${DECODE_ATTN_TP} (${H200_DECODE_CARDS} GPU)"
echo " DECODE_FFN: ${DECODE_FFN_REPLICAS}x hpp2 TP16 (${HPP2_USABLE_MEMORY_MB} MiB usable, ${HPP2_PLANNING_OVERHEAD_MB} MiB overhead, 192 MiB nominal)"
echo " schedulers: PREFILL=vllm_v1 (max_tokens=${PREFILL_MAX_TOKENS_IN_BATCH}, chunked_prefill=${PREFILL_ENABLE_CHUNKED_PREFILL}, long_prefill_threshold=${PREFILL_LONG_PREFILL_TOKEN_THRESHOLD}, num_blocks=${NUM_BLOCKS}); DECODE_ATTN=vllm_v1 (max_tokens=${DECODE_ATTN_MAX_TOKENS_IN_BATCH}, micro_batch=${DECODE_ATTN_MICRO_BATCH_SIZE}, num_blocks=${NUM_BLOCKS}); DECODE_FFN=orca"
echo " HPP2 link:  M2N ${HPP2_M2N_PROTOCOL} ${HPP2_M2N_BANDWIDTH_GBPS} Gbps (lat=${HPP2_M2N_LATENCY_MS} ms, skip_endpoint=${HPP2_SKIP_ENDPOINT_OVERHEAD}); allreduce=${HPP2_ALLREDUCE_LINK} (${HPP2_INTRA_NODE_BW_GBPS} Gbps intra, ${HPP2_NETWORK_BW_GBPS} Gbps network)"
echo " HPP2 FFN:   sol_bound=${HPP2_SOL_TIMING_BOUND}, kernel_gap_us=${HPP2_KERNEL_GAP_US:-disabled}"
echo " KV link:    placement=${KV_PD_PLACEMENT} (${H200_TOTAL_CARDS} H200), lut=${KV_LUT_PATH:-none}, mode=${KV_LUT_PRICING_MODE}, extra_lat=${KV_EXTRA_LATENCY_MS} ms"
echo " requests:   $NUM_REQUESTS, prefill=$PREFILL_TOKENS, decode=$DECODE_TOKENS; $ARRIVAL_DESCRIPTION"
echo " weight stream: $WEIGHT_STREAM_LAYERS layer(s) (bw_mode=$WEIGHT_STREAM_BANDWIDTH_MODE, overlap=$WEIGHT_STREAM_OVERLAP_MODE, staging_buffers=$STAGING_BUFFERS)"
echo " metrics:    $OUT_DIR/$RUN_ID"
echo "========================================================="
exec "${CMD[@]}"
