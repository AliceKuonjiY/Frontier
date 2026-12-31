"""Common two-objective maximization for observed throughputs."""
import math


def nondominated(coordinates):
    """Both objectives are maximized. A tie at identical (x,y) retains all labels."""
    coords = set()
    best = -math.inf
    for x, y in sorted(set(coordinates), reverse=True):
        if not all(math.isfinite(v) and v > 0 for v in (x, y)):
            raise ValueError("Expected positive finite throughput")
        if y > best:
            coords.add((x, y))
            best = y
    return coords
