"""Fixed-card simultaneous arrival sweep and best points at each concurrency."""
import json

CONCURRENCY = (1, 2, 4, *range(8, 129, 8))


def grid(h200_splits, hpp2_splits):
    for group, splits in (("h200", h200_splits), ("hpp2", hpp2_splits)):
        for p, a, f in splits:
            for c in CONCURRENCY:
                yield group, p, a, f, c


def simulate(keys, point, sol):
    rows = []
    for key in keys:
        rows.append(point(*key, sol=sol))
        if key[-1] == CONCURRENCY[-1]:
            print(*key[:-1], len(rows), "points", flush=True)
    return rows


def comparisons(rows, folder, counts=CONCURRENCY):
    from experiments.heterogeneous import study
    from frontier.engine.deployment import GROUPS

    out = []
    for c in counts:
        choices = [r for r in rows if r["c"] == c]
        gpu, mixed = (study.optimum(r for r in choices if r["group"] == g) for g in GROUPS)
        row = dict(c=c)
        for r in (gpu, mixed):
            for k in ("p", "a", "f", "tps", "tps_user", "ttft_ms", "tpot_ms", "e2e_ms"):
                row[r["group"]+"_"+k] = r[k]
        for k in ("tps", "tps_user"):
            row[k+"_gain_pct"] = 100*(mixed[k]/gpu[k] - 1)
        row["hpp2_free_mib_per_die"] = mixed["hpp2_free_mib_per_die"]
        out.append(row)
    study.write_csv(folder / "by_concurrency.csv", out)


def paired(folder, split, counts, sol):
    """Compare two devices on the identical P/A/F split and burst trace."""
    from experiments.heterogeneous import ideal, study
    counts = CONCURRENCY if counts is None else counts
    if not counts or len(set(counts)) != len(counts) or any(not 1 <= c <= 128 for c in counts):
        raise ValueError("Provide distinct concurrency values from 1 to 128")
    if tuple(split) not in ideal.HPP2_SPLITS:
        raise ValueError("Matched resident comparison needs P2/A6/F8, P4/A4/F8 or P6/A2/F8")
    rows = [ideal.point(g, *split, c, sol=sol) for g in ("h200", "hpp2") for c in counts]
    study.tabulate(study.mark(rows), folder, fit_key="fits_170")
    comparisons(rows, folder, counts)
    (folder / "scenario.json").write_text(
        json.dumps(dict(ideal.specification(sol), selected_split=split, concurrency=list(counts),
                        splits={g: [split] for g in ("h200", "hpp2")}),
                   indent=2) + "\n", encoding="utf8")
