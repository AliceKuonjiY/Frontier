"""Calibrated tables for unsplit, two-stage service. All durations are in ms."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PDSteps:
    device: str
    cap: int
    prefill: tuple[float, ...]
    decode: tuple[float, ...]
    history_increment: float
    wire: float
    service: float
    source: str

    def validate(self, layout):
        if self.device not in ("GPU", "DDR", "HBM") or not self.source:
            raise ValueError("Invalid PD timing source")
        ranks_per_card = 1 if self.device == "GPU" else 2
        if (layout.pool or not layout.p or not layout.d or layout.ptp != 2 or
                layout.dtp % ranks_per_card or
                layout.p * layout.ptp + layout.d * layout.dtp // ranks_per_card != layout.cards):
            raise ValueError("PD table ranks must match the physical budget")
        if (type(self.cap) is not int or not 1 <= self.cap <= 128 or len(self.prefill) != 9
                or len(self.decode) <= self.cap or self.prefill[0] != 0 or self.decode[0] != 0):
            raise ValueError("Invalid PD table support")
        if (not 0 < self.wire <= self.service or not math.isfinite(self.service)
                or not math.isfinite(self.history_increment) or self.history_increment < 0
                or any(not math.isfinite(v) or v <= 0 for v in (*self.prefill[1:], *self.decode[1:]))):
            raise ValueError("Invalid PD timing values")

    def step(self, role, prompts, active):
        if role == "p" and not active and 1 <= prompts <= 8:
            return self.prefill[prompts]
        if role == "d" and not prompts and 1 <= len(active) <= self.cap:
            return self.decode[len(active)] + self.history_increment * sum(len(q.tokens) for q in active)
        raise ValueError("Mixed forward in a PD-only deployment")
