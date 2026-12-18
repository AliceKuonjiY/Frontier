"""Regenerate figures and CSV frontiers without mutating a simulation archive."""
import json

from experiments.heterogeneous import ideal, study
from frontier.performance.hpp2_sol import SOLConfig


def render(source, dest):
    config = json.loads((source / "scenario.json").read_bytes())
    sol = SOLConfig(**config["sol"])
    if config != json.loads(json.dumps(ideal.specification(sol))):
        raise ValueError("Expected a V7.1 full-residency 16-card scan")
    rows = study.read_points(source / "points.csv")
    ideal.validate(rows)
    (dest / "scenario.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    for name in ideal.SUBSETS:
        study.tabulate(ideal.subset(rows, name), dest / name, fit_key="fits_170")
    ideal.render(dest, sol=sol)
