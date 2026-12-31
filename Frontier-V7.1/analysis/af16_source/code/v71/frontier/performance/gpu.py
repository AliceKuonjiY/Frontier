"""Device time for one 36-layer Qwen3-4B H200 forward, including TP collectives.

This model is specialized to 512-token prompts, 64 generated tokens, FP8
linear and BF16 KV. The host launch floor, scheduling and external KV movement
belong to the event simulator. The default Frontier predictor is untouched.
"""
from bisect import bisect_left
from math import isfinite


def interpolate(axis, values, x):
    """Piecewise linear interpolation, constant below the first sample."""
    pos = bisect_left(axis, x)
    if not pos:
        return values[0]
    if pos >= len(axis):
        raise ValueError(f"{x} exceeds the sampled token limit {axis[-1]}")
    a, b = axis[pos - 1], axis[pos]
    return values[pos - 1] + (x - a) / (b - a) * (values[pos] - values[pos - 1])


def gpu_ms(profile: dict, tp: int, prefill_tokens: int, decode_tokens: int) -> float:
    """Estimate milliseconds per forward, given counts of scheduled tokens.

    Charge the PD decode-side last prompt recomputation as one decode token.
    A mixed prefill step runs eager kernels over all rows plus the paged
    attention work on the active decode sequences. Pure decode rounds up to
    the next captured graph shape.
    """
    if any(type(n) is not int or n < 0 for n in (prefill_tokens, decode_tokens)):
        raise ValueError("Expected nonnegative integer token counts")
    if type(tp) is not int or str(tp) not in profile["by_tp"]:
        raise ValueError(f"Unsupported tensor parallel size {tp}")
    if not (prefill_tokens or decode_tokens):
        return 0.0
    curve = profile["by_tp"][str(tp)]
    graphs = profile["graph_sizes"]
    idx = bisect_left(graphs, decode_tokens)
    if idx >= len(graphs):
        raise ValueError("Decode exceeds the largest profiled graph")
    if prefill_tokens:
        ms = interpolate(profile["eager_sizes"], curve["eager_ms"], prefill_tokens + decode_tokens)
        if decode_tokens:
            ms += interpolate(graphs, curve["decode_attention_ms"], decode_tokens)
    else:
        ms = curve["graph_ms"][idx]
    if not isfinite(ms) or ms <= 0:
        raise ValueError("Expected finite positive GPU time")
    return float(ms)
