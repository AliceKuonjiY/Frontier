"""Hardware placement and admission settings for the shared Trace scheduler."""
import re
from dataclasses import dataclass

from . import arrivals
from frontier.performance.direct_m2n import WIDTHS

GROUPS = ("h200", "hpp2")
SPLITS = tuple((p, a, 16 - p - a) for p in range(2, 14, 2) for a in range(2, 16 - p, 2))
TP_OPTIONS = (16, 8, 4)
MAX_ACTIVE = max(WIDTHS)


@dataclass(frozen=True)
class FFNPool:
    """Parallelism uses physical H200 cards or two HPP2 dies per card."""
    group: str
    cards: int
    tp: int | None = None
    max_active: int = MAX_ACTIVE

    def __post_init__(self):
        if self.group not in GROUPS or type(self.cards) is not int or self.cards not in range(2, 13, 2):
            raise ValueError("Unsupported F group or card count")
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_ACTIVE:
            raise ValueError("Expected a per-A admission limit in 1..32")
        choices = (2,) if self.group == "h200" else TP_OPTIONS
        if self.tp is None:
            object.__setattr__(self, "tp", next(t for t in choices if self.ranks % t == 0))
        if type(self.tp) is not int or self.tp not in choices or self.ranks % self.tp:
            raise ValueError("FFN TP must be supported and divide the available ranks")

    @property
    def ranks(self):
        return self.cards * (2 if self.group == "hpp2" else 1)

    @property
    def replicas(self):
        return self.ranks // self.tp


def f_pool(group, f):
    pool = FFNPool(group, f)
    return pool.tp, pool.replicas


@dataclass(frozen=True)
class Layout:
    name: str
    cards: int
    p: int
    d: int
    ptp: int
    dtp: int
    pool: FFNPool | None = None
    placement: str | None = None
    diagnostic: bool = False

    @property
    def kv_link(self):
        return self.placement or ("local" if self.cards == 8 else "cross")

    @property
    def h200_count(self):
        return self.cards - (self.pool.cards if self.pool and self.pool.group == "hpp2" else 0)

    def __post_init__(self):
        if self.placement not in (None, "cross", "local"):
            raise ValueError("Unknown KV link")
        if type(self.diagnostic) is not bool or (self.diagnostic and self.pool is None):
            raise ValueError("Diagnostic layouts require an explicit FFN pool")
        if self.pool is not None:
            if (not self.diagnostic and self.pool.group == "hpp2"
                    and (self.pool.cards != 8 or self.pool.tp != 16)):
                raise ValueError("Resident study requires 8 HPP2 chips, one TP16 FFN")
            if (self.cards != 16 or self.ptp != 2 or self.dtp != 2 or
                    type(self.p) is not int or type(self.d) is not int or
                    (self.p * 2, self.d * 2, self.pool.cards) not in SPLITS):
                raise ValueError("Expected a 16-card TP2 Prefill and Attention layout")

    @classmethod
    def af16(cls, group, p, a, f, *, replay_local=False, max_active=MAX_ACTIVE, f_tp=None,
             diagnostic=False):
        """Physical cards specify a topology. Every P and A replica uses TP2."""
        if any(type(x) is not int for x in (p, a, f)) or (p, a, f) not in SPLITS:
            raise ValueError("Use a positive even 16-card split")
        pool = FFNPool(group, f, f_tp, max_active)
        if replay_local and ((group, p, a, f) != ("hpp2", 4, 4, 8) or pool.tp != 16):
            raise ValueError("Local replay requires the P4/A4/F8 HPP2 TP16 reference")
        return cls(f"AF16-{group}-P{p}-A{a}-F{f}", 16, p // 2, a // 2, 2, 2,
                   pool, "local" if replay_local else "cross", diagnostic)

    @classmethod
    def parse(cls, name, placement="local"):
        if placement not in ("local", "cross"):
            raise ValueError("placement must be local (8 cards) or cross (16 cards)")
        cards = 8 if placement == "local" else 16
        co = re.fullmatch(r"CO-TP([1248])", name)
        if co:
            tp = int(co[1])
            return cls(name, cards, cards // tp, 0, tp, 0)
        pd = re.fullmatch(r"PD-P([1-8])TP([1248])-D([1-8])TP([1248])", name)
        if not pd:
            raise ValueError("Expected CO-TP2 or PD-P4TP2-D4TP2 style deployment")
        p, a, d, b = map(int, pd.groups())
        if p + d != cards or p % a or d % b:
            raise ValueError("Placement, card counts and TP do not agree")
        return cls(name, cards, p // a, d // b, a, b)

    def burst(self, batch):
        return arrivals.burst(batch, self.p, self.d)

    def poisson(self, qps, seed, count=128):
        return arrivals.arrivals(arrivals.unit_arrivals(seed, count), qps, self.p, self.d)
