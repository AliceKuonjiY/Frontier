"""16-card experiment settings, Engine compatibility factory and tabular exports."""
from pathlib import Path

from experiments.concurrency.sweep import CONCURRENCY
from frontier.engine.deployment import GROUPS, SPLITS, TP_OPTIONS, f_pool
from frontier.performance.direct_m2n import LAYERS, VECTOR_BYTES, WIDTHS
from frontier.engine.engine import Engine, OUTPUT
from frontier.performance.hpp2_sol import DEFAULT_SOL
from frontier.performance.residency import SOL, sram_mib

ROOT = Path(__file__).resolve().parents[2]
BANDWIDTH = 18.0
HOP_US = 0.0


# Historical imports can still call AF16(...). It creates the same Engine as CO and PD.
def AF16(group, p, a, f, *, replay_local=False, sol=DEFAULT_SOL):
    """Preserve the exploratory TP4/8 sweeps of the former AF16 constructor."""
    return Engine.for_af16(group, p, a, f, replay_local=replay_local, sol=sol,
                           diagnostic=group == "hpp2" and f != 8)


def timed_point(group, p, a, f, c, *, sol=DEFAULT_SOL, diagnostic=True):
    engine = Engine.for_af16(group, p, a, f, bandwidth=BANDWIDTH, hop_us=HOP_US,
                             diagnostic=diagnostic, sol=sol if group == "hpp2" else DEFAULT_SOL)
    result = engine.run(engine.layout.burst(c))
    m, t = result["metrics"], result["totals"]
    row = dict(group=group, p=p, a=a, f=f, d=a+f, c=c, tps=m["tps"], tps_user=m["tps_per_user"],
                ttft_ms=m["ttft"], tpot_ms=m["tpot"], e2e_ms=m["e2e"], duration_ms=m["duration_ms"],
                f_tp=engine.f_tp, f_replicas=len(engine.slots), kv_profile=engine.link,
                bandwidth_GBps=BANDWIDTH, hop_us=HOP_US, **t)
    if engine.residency is not None:
        row.update(engine.residency)
    return row


def point(group, p, a, f, c, *, sol=DEFAULT_SOL):
    row = timed_point(group, p, a, f, c, sol=sol, diagnostic=True)
    size = sram_mib(row["f_tp"], int(row["max_width"])) if group == "hpp2" else 0.0
    # Preserve the original AF16 CSV column order for archived workflows.
    head = {}
    for k, v in row.items():
        if k == "kv_profile":
            head.update(hpp2_sram_mib_per_die=size, fits_192=(size <= 192))
        head[k] = v
    return head
