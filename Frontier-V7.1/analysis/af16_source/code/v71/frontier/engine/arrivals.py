"""Request inputs for the Trace engine, in (arrival_ms, P replica, D replica) order.

Replica counts refer to workers, not physical cards or tensor-parallel ranks.
When prefill and decode are colocated, D is always the placeholder ID zero.
"""
import math
import random


MAX_REQUESTS = 128


def _replicas(p, d):
    if type(p) is not int or p < 1 or type(d) is not int or d < 0:
        raise ValueError("Expected positive P and nonnegative D replica counts")
    return p, d or 1


def _round_robin(times_ms, p, d):
    p, d = _replicas(p, d)
    return [(t, i % p, i % d) for i, t in enumerate(times_ms)]


def burst(batch, p, d):
    """Submit all requests at time zero, routing P and D independently."""
    if type(batch) is not int or not 1 <= batch <= MAX_REQUESTS:
        raise ValueError("Single burst requires 1..128 requests")
    return _round_robin([0.0] * batch, p, d)


def unit_arrivals(seed, count):
    """One unit-rate Poisson sample per seed, starting at the first arrival."""
    if type(seed) is not int or seed < 0 or type(count) is not int or not 2 <= count <= MAX_REQUESTS:
        raise ValueError("Use a nonnegative integer seed and 2..128 requests")
    rng = random.Random(seed)
    times = [0.0]
    for _ in range(count - 1):
        times.append(times[-1] + rng.expovariate(1.0))
    return times


def arrivals(times, qps, p=2, d=2):
    """Rescale a shared unit-rate sample to the offered QPS and route it."""
    if type(qps) is not int or qps <= 0:
        raise ValueError("Use a positive integer QPS")
    return _round_robin((t * 1000 / qps for t in times), p, d)


def replay(inputs, p, d, *, bounded=True):
    """Validate a trace without sorting, rerouting or rescaling recorded requests.

    Sequence IDs follow input order. Arrival times can be out of order because
    the engine's event queue handles chronological dispatch. Only AF16 online
    replay opts out of the finite burst size limit.
    """
    p, d = _replicas(p, d)
    rows = list(inputs)
    if bounded and not 1 <= len(rows) <= MAX_REQUESTS:
        raise ValueError("Use a fresh engine per burst with 1..128 requests")
    if not rows:
        raise ValueError("Expected at least one arrival")
    for row in rows:
        try:
            arrival, src, dst = row
            valid = (math.isfinite(arrival) and arrival >= 0
                     and type(src) is int and 0 <= src < p
                     and type(dst) is int and 0 <= dst < d)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid routing or arrival time") from exc
        if not valid:
            raise ValueError("Invalid routing or arrival time")
    return rows
