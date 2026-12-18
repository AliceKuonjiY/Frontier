"""One engine and one performance model for replay, AF sweeps and diagnostics."""
import ast
import json
from pathlib import Path

import pytest

from experiments.heterogeneous import ideal
from experiments.qps import sweep as qps
from experiments.heterogeneous.model import AF16
from frontier.engine.cli import main
from frontier.engine.engine import Engine, Layout, LAYERS, OUTPUT
from frontier.performance.performance import PerformanceModel
from frontier.performance.residency import admission


@pytest.mark.parametrize("group", ["h200", "hpp2"])
def test_experiment_entry_points_only_configure_engine(group):
    split = (group, 4, 4, 8)
    engines = [Engine(Layout.parse("CO-TP2")), Engine(Layout.parse("PD-P4TP2-D4TP2")),
               Engine.for_af16(*split), Engine(Layout.af16(*split)), AF16(*split)]
    assert all(type(e) is Engine and type(e.performance) is PerformanceModel for e in engines)
    assert all(e.schedule.__func__ is Engine.schedule and e.ffn.__func__ is Engine.ffn for e in engines)
    jobs = engines[-1].layout.burst(9)
    reference = engines[-1].run(jobs)
    for e in engines[2:-1]:
        assert e.run(jobs) == reference
    assert ideal.point(*split, 9)["tps"] == reference["metrics"]["tps"]
    assert qps.arrivals(qps.unit_arrivals(42, 64), 200) == engines[-1].layout.poisson(200, 42, 64)


@pytest.mark.parametrize("package", ["experiments", "visualization"])
def test_experiments_do_not_reimplement_or_patch_scheduling(package):
    root = Path(__file__).resolve().parents[1] / package
    modules = list(root.rglob("*.py"))
    assert modules, f"Expected Python sources under {root}"
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert all(ast.unparse(base).split(".")[-1] != "Engine" for base in node.bases), path
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                assert node.attr not in ("schedule", "ffn", "finish", "event", "submit"), path


@pytest.mark.parametrize("group", ["h200", "hpp2"])
@pytest.mark.parametrize("arrival", ["burst", "poisson"])
def test_observing_events_preserves_clock_and_records_each_layer(group, arrival):
    plain = Engine.for_af16(group, 4, 4, 8, keep_steps=True)
    observed = Engine.for_af16(group, 4, 4, 8, keep_steps=True, keep_details=True)
    inputs = plain.layout.burst(80) if arrival == "burst" else plain.layout.poisson(260, 44, 80)
    before = plain.run(inputs)
    after = observed.run(inputs)
    details = after.pop("details")
    assert before == after
    assert len(details["commits"]) == before["totals"]["da_batch_steps"]
    assert len(details["ffn_layers"]) == LAYERS * len(details["commits"])
    assert sum(len(x["requests"]) for x in details["commits"]) == OUTPUT * len(inputs)
    assert sum(x["start_ms"] - x["arrival_ms"] for x in details["ffn_layers"]) == pytest.approx(
        before["totals"]["df_queue_ms"])
    assert sum(x["end_ms"] - x["start_ms"] for x in details["ffn_layers"]) == pytest.approx(
        before["totals"]["ffn_device_ms"])
    end = [0.0] * observed.pool.replicas
    for row in details["ffn_layers"]:
        slot = row["slot"]
        assert slot == min(range(len(end)), key=end.__getitem__)
        assert row["start_ms"] == max(row["arrival_ms"], end[slot])
        end[slot] = row["end_ms"]
    for r in before["requests"]:
        tokens = details["tokens"][r["seq"]]
        assert len(tokens) == OUTPUT
        assert (tokens[0], tokens[-1]) == (r["first_ms"], r["last_ms"])


@pytest.mark.parametrize("limit", [1, 7, 17, 25, 32])
def test_limit_controls_both_admission_and_resident_slots(limit):
    engine = Engine.for_af16("hpp2", 6, 2, 8, max_active=limit, bandwidth=19, hop_us=2)
    result = engine.run(engine.layout.burst(40))
    assert result["totals"]["max_width"] == limit
    assert result["totals"]["max_waiting"] > 0
    assert engine.residency["hpp2_activation_slots"] == limit
    assert result["totals"]["startup_ms"] == pytest.approx(result["totals"]["hops"]*.002)
    assert sum(k*v for k,v in result["width_counts"].items()) == OUTPUT * 40
    assert result["totals"]["weight_stream_ms"] == result["totals"]["pcie_activation_ms"] == 0


@pytest.mark.parametrize("kw", [dict(max_active=0), dict(max_active=33), dict(max_active=True),
                                dict(f_tp=8), dict(f_tp=12), dict(f_tp=3)])
def test_invalid_resident_or_admission_rejected(kw):
    with pytest.raises(ValueError):
        Engine.for_af16("hpp2", 4, 4, 8, **kw)


def test_diagnostic_explicit_and_legacy_import_still_callable():
    with pytest.raises(ValueError):
        Engine.for_af16("hpp2", 4, 8, 4)
    e = AF16("hpp2", 4, 8, 4)
    assert e.run(e.layout.burst(8))["diagnostic_only"]
    assert e.residency is None
    with pytest.raises(ValueError):
        Engine(Layout.af16("h200", 4, 4, 8), version=6)


def test_reference_and_sweep_have_same_hpp2_guard_from_other_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    admission.cache_clear()
    baseline = Engine(Layout.parse("PD-P4TP2-D4TP2"), direct_m2n=True)
    split = Engine.for_af16("hpp2", 4, 4, 8, replay_local=True)
    jobs = baseline.layout.burst(64)
    assert baseline.run(jobs)["requests"] == split.run(jobs)["requests"]
    assert baseline.residency == split.residency
    assert baseline.residency["hpp2_free_mib_per_die"] == pytest.approx(8.52734375)
    assert Path.cwd() == tmp_path


def test_cli_finite_trace_and_json_details(capsys, tmp_path):
    admission.cache_clear()
    out = tmp_path / "trace.json"
    main(["--af16", "4", "4", "8", "--ffn-device", "hpp2", "--qps", "260", "--seed", "44",
          "--requests", "9", "--max-active", "7", "--output", str(out), "--details"])
    summary = json.loads(capsys.readouterr().out)
    full = json.loads(out.read_bytes())
    assert summary["metrics"] == full["metrics"]
    assert "details" not in summary
    assert summary["max_active"] == 7
    assert len(full["details"]["tokens"]) == 9
    e = Engine.for_af16("hpp2", 4, 4, 8, max_active=7)
    assert summary["metrics"] == e.run(e.layout.poisson(260,44,9))["metrics"]


@pytest.mark.parametrize("options", [
    ["--af16","4","4","8","--batch","8"],
    ["--af16","4","4","8","--ffn-device","hpp2","--batch","8","--direct-m2n"],
    ["--deployment","CO-TP2","--batch","8","--seed","5"],
    ["--deployment","CO-TP2","--batch","8","--max-active","2"],
    ["--deployment","CO-TP2","--qps","0"],
    ["--deployment","CO-TP2","--qps","200","--details"],
])
def test_cli_rejects_conflicting_options(options):
    with pytest.raises(SystemExit):
        main(options)
