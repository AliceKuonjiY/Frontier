"""只读核算 AF16 换模后的 FFN 驻留、P–A KV 与 A–F 激活体积。"""
import argparse
import json

from frontier.engine.deployment import MAX_ACTIVE, SPLITS, TP_OPTIONS
from frontier.engine.engine import PROMPT
from frontier.performance import residency
from frontier.performance.residency import MIB, TP

BASELINE = "Qwen3-4B"
CANDIDATE = "Qwen2.5-3B"
TP_PA = 2
DIES_PER_CHIP = 2
BF16_BYTES = 2
SHAPE_KEYS = ("hidden_size", "intermediate_size", "num_attention_heads",
              "num_key_value_heads", "head_dim", "num_hidden_layers")


def _geometry(shape):
    h, i, q, kv, head_dim, layers = (shape[key] for key in SHAPE_KEYS)
    if q % TP_PA or kv % TP_PA or i % TP:
        raise ValueError("Q、KV 头数或 FFN 中间维度不支持当前 TP 切分")
    # All FFN layers stay resident. The five BF16 buffers are reused across layers.
    weights = 3 * layers * h * i  # gate, up and down, one byte per FP8 weight
    live = BF16_BYTES * (3 * h + 3 * (i // TP))
    kv_bytes = PROMPT * layers * 2 * kv * head_dim * BF16_BYTES
    return dict(
        shape={key: shape[key] for key in SHAPE_KEYS},
        kv_mib_per_request=kv_bytes / MIB,
        kv_mib_per_tp_rank=kv_bytes / TP_PA / MIB,
        af_bytes_per_hop_per_token=h * BF16_BYTES,
        af_roundtrip_bytes_per_decode_token=2 * layers * h * BF16_BYTES,
        fp8_ffn_total_mib=weights / MIB,
        tp16_weight_mib_per_die=weights // TP / MIB,
        tp16_activation_bytes_per_token_per_die=live,
    )


def _placement(split, models, usable):
    p, a, f = split
    dies = DIES_PER_CHIP * f
    # An ideal mean is only a lower bound on the busiest die for unsupported TP.
    lower = {name: m["fp8_ffn_total_mib"] / dies for name, m in models.items()}
    reasons = []
    if p % TP_PA or a % TP_PA:
        reasons.append("P 和 A 各按 TP2 分组，卡数均须为偶数。")
    if dies != TP:
        reasons.append(f"全驻留实验要求 F8 组成一个 TP{TP} 组，当前只有 {dies} 个 die。"
                       if dies < TP else f"全驻留实验固定 F8，当前为 F{f}。")
    if not any(dies % t == 0 for t in TP_OPTIONS):
        reasons.append(f"{dies} 个 die 无法按支持的 TP4、TP8 或 TP16 整组划分。")
    if any(size > usable for size in lower.values()):
        reasons.append("即使理想均分，单 die 仅 FFN 权重就超过可用 SRAM。")
    info = dict(split=split, feasible=False, reasons=reasons, weight_lower_bound_mib_per_die=lower)
    if reasons:
        return info

    slots = min(128, a // TP_PA * MAX_ACTIVE)
    info.update(activation_slots=slots, sram={})
    for name, model in models.items():
        buffers = slots * model["tp16_activation_bytes_per_token_per_die"] / MIB
        used = model["tp16_weight_mib_per_die"] + buffers
        info["sram"][name] = dict(buffers_mib_per_die=buffers, used_mib_per_die=used,
                                 free_mib_per_die=usable - used)
        if used > usable:
            reasons.append(f"{name} 的权重和激活超出单 die SRAM。")
    info["feasible"] = not reasons
    return info


def report(split):
    if len(split) != 3 or any(type(n) is not int or n <= 0 for n in split) or sum(split) != 16:
        raise ValueError("P、A、F 必须是正整数，合计 16 张卡")
    memory, act = residency.admission()
    usable = (memory.usable_memory_bytes - memory.planning_overhead_bytes) / MIB
    models = {
        BASELINE: _geometry(json.loads(residency.MODEL.read_bytes())),
        CANDIDATE: _geometry(dict(hidden_size=2048, intermediate_size=11008, num_attention_heads=16,
                                  num_key_value_heads=2, head_dim=128, num_hidden_layers=36)),
    }
    baseline = models[BASELINE]
    if (baseline["tp16_weight_mib_per_die"] != memory.resident_weight_bytes / MIB
            or baseline["tp16_activation_bytes_per_token_per_die"] != act.activation_bytes_per_token):
        raise ValueError("Qwen3-4B 基准与现有 SRAM 准入计算不一致")
    feasible = [s for s in SPLITS if s[2] * DIES_PER_CHIP == TP
                and _placement(s, models, usable)["feasible"]]
    result = dict(
        scope="仅核算容量和通信数据量。Qwen2.5-3B 尚未校准，不能据此推算吞吐或时延。",
        assumptions=dict(prompt_tokens=PROMPT, pa_tp=TP_PA, kv_and_activation_dtype="BF16",
                         ffn_weight_dtype="FP8", dies_per_chip=DIES_PER_CHIP,
                         usable_mib_per_die=usable, planning_mib_per_die=memory.planning_overhead_bytes / MIB,
                         max_active_per_a_replica=MAX_ACTIVE, requests=128),
        models=models, feasible_splits=feasible, selected=_placement(tuple(split), models, usable),
    )
    if tuple(split) != (7, 4, 5):
        result["example_p7_a4_f5"] = _placement((7, 4, 5), models, usable)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py model-check", description=__doc__)
    parser.add_argument("--split", type=int, nargs=3, default=(4, 4, 8), metavar=("P", "A", "F"),
                        help="16 张卡的分配，默认 4 4 8")
    args = parser.parse_args(argv)
    try:
        result = report(args.split)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
