"""Analytical KV link used by the V7.1 calibrated service model."""
from dataclasses import dataclass

GBPS_TO_BYTES_PER_MS = 1e9 / (8.0 * 1000.0)


@dataclass(frozen=True)
class ResolvedKVCacheTransferProfile:
    pricing_source: str
    link_type: str
    transfer_protocol: str
    effective_bandwidth_gbps: float
    base_latency_ms: float
    extra_latency_ms: float = 0.0

    def predict_time_ms(self, effective_bytes: float) -> float:
        bw_bytes_per_ms = self.effective_bandwidth_gbps * GBPS_TO_BYTES_PER_MS
        return self.base_latency_ms + self.extra_latency_ms + (effective_bytes / bw_bytes_per_ms)
