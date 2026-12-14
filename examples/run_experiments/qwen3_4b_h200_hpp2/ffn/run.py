"""Compare measured eight-H200 FFN throughput to the HPP2 TP16 profile model."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


LOADS = (8, 16, 32, 64, 128, 256)
LAYOUTS = ("H8x1", "H4x2", "H2x4", "H1x8")
OPS = ("mlp_up_proj", "mlp_act", "mlp_down_proj")
HIDDEN, INTERMEDIATE, TP, LAYERS = 2560, 9728, 16, 36


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def measured_winners(path):
    groups = defaultdict(list)
    for row in read_csv(path):
        key = int(row["global_tokens"]), row["layout"]
        groups[key].append(row)
    if set(groups) != {(load, layout) for load in LOADS for layout in LAYOUTS}:
        raise ValueError(f"Expected six loads and four layouts in {path}")

    winners = {}
    for (load, layout), rows in groups.items():
        repeats = sorted(int(row["confirmed_repeat"]) for row in rows)
        settings = {row["frozen_setting"] for row in rows}
        if repeats != [1, 2, 3, 4, 5] or len(settings) != 1:
            raise ValueError(f"T{load} {layout}: need five confirmations of a single setting")
        rates = [float(row["token_layers_per_s"]) for row in rows]
        if not all(math.isfinite(rate) and rate > 0 for rate in rates):
            raise ValueError(f"T{load} {layout}: invalid measured token-layer/s")
        rate = median(rates)
        if load not in winners or rate > winners[load][0]:
            winners[load] = rate, layout, rows[0]["frozen_setting"]
    return winners


def profile_rows(path, key, **filters):
    matched = {}
    for row in read_csv(path):
        if all(row[field] == value for field, value in filters.items()):
            index = int(row[key])
            if index in matched:
                raise ValueError(f"Duplicate {key}={index} for {filters} in {path}")
            matched[index] = row
    return matched


def streamed_layers(load):
    """160 MiB/die, one staging buffer, at least two layers streamed per cycle."""
    shard = INTERMEDIATE // TP
    in_bytes = load * HIDDEN * 2
    packed_gate_up = load * 2 * shard * 2
    activated = load * shard * 2
    out_bytes = in_bytes
    live_bytes = max(in_bytes + 3 * packed_gate_up, in_bytes + packed_gate_up + activated,
                     in_bytes + activated + 3 * out_bytes, in_bytes + 3 * out_bytes)
    fp8_weight_bytes = 3 * HIDDEN * shard
    available_layers = (160 * 1024**2 - live_bytes) // fp8_weight_bytes
    stream = max(2, LAYERS + 1 - available_layers)
    if stream > LAYERS:
        raise ValueError(f"T{load}: layer staging exceeds SRAM capacity")
    return stream


def run(repo, data, output):
    profiles = repo / "data" / "profiling"
    network = profiles / "network" / "hpp2_16rank"
    compute = profile_rows(profiles / "compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv",
                           "num_tokens", num_tensor_parallel_workers=str(TP))
    reduction = profile_rows(network / "all_reduce.csv", "size", num_workers=str(TP),
                             rank="0", **{"roofline.ring.link": "die2die"})
    stream = profile_rows(network / "weight_stream_lut.csv", "num_layers", num_workers=str(TP),
                          micro_batch_tokens="1", pipeline_overlap="none")
    winners = measured_winners(data / "ffn_confirm.csv")
    results = []
    for load in LOADS:
        h200, layout, setting = winners[load]
        count = streamed_layers(load)
        message_bytes = load * HIDDEN * 2
        mlp_ms = sum(float(compute[load][f"time_stats.{op}.median"]) for op in OPS)
        reduce_ms = float(reduction[message_bytes]["time_stats.all_reduce.median"])
        transfer_ms = float(stream[count]["time_stats.weight_stream.median"])
        cycle_ms = LAYERS * (mlp_ms + reduce_ms) + transfer_ms
        hpp2 = load * LAYERS * 1000 / cycle_ms
        # Match the six-decimal AI Lab baseline used in the published comparison.
        baseline = round(h200, 6)
        results.append({
            "global_tokens": load, "num_model_layers": LAYERS, "weight_cycles": 20,
            "h200_physical_cards": 8, "h200_best_layout": layout, "h200_frozen_setting": setting,
            "h200_measured_rounds": 5, "h200_measured_median_token_layer_s": baseline,
            "hpp2_physical_cards": 8, "hpp2_layout": "1xTP16 (16 ranks)",
            "hpp2_streamed_layers": count, "hpp2_ring_gb_s": 266,
            "hpp2_predicted_token_layer_s": hpp2, "hpp2_vs_h200_pct": 100 * (hpp2 / baseline - 1),
        })
    output.mkdir(parents=True, exist_ok=True)
    path = output / "h200_measured_vs_hpp2_predicted.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--data", type=Path, required=True, help="Directory containing ffn_confirm.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.data, args.output)
