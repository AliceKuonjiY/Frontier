"""Behavioral checks. All numbers in the temporary CSVs are synthetic fixtures."""
import json
import pytest

from experiments.qps import online
from frontier.engine.cli import main
from frontier.engine.engine import Engine, Layout
from frontier.performance.kv_policy import DEFAULT_KV, KVPolicy, read_services
from frontier.performance.performance import PerformanceModel


RUN_COLS = "run_id,split,trace_level,env_id,link,p_tp,d_tp,prompt_tokens,status,batch,success,failed,d_replicas,output_tokens,case_id,input_set_id,p_replicas"
REP_COLS = "run_id,split,trace_level,env_id,link,p_tp,d_tp,prompt_tokens,status,model,kv_dtype,replica_id,requests,kv_union_ms,service_ms"


def make_profile(tmp_path, edit=None):
    rows = ["r1,calibration,light,L,local,2,2,512,ok,16,16,0,2,64,K03,CAL-B16,2",
            "r2,calibration,light,L,local,2,2,512,ok,1,1,0,2,64,K01,CAL-B1,2",
            "v,validation,light,L,local,2,2,512,ok,32,32,0,2,64,K06,holdout,2",
            "d,calibration,deep,L,local,2,2,512,ok,1,1,0,2,64,K01,CAL-B1,2",
            "u,calibration,light,X,cross,2,2,512,,1,,,2,64,K02,CAL-B1,2"]
    replicas = ["r1,calibration,light,L,local,2,2,512,ok,Qwen3-4B,BF16,D0,8,48,6",
                "r1,calibration,light,L,local,2,2,512,ok,Qwen3-4B,BF16,D1,8,80,10",
                "r2,calibration,light,L,local,2,2,512,ok,Qwen3-4B,BF16,D0,1,8,",
                "v,validation,light,L,local,2,2,512,ok,Qwen3-4B,BF16,D0,1,120,120",
                "d,calibration,deep,L,local,2,2,512,ok,Qwen3-4B,BF16,D0,1,200,200",
                "u,calibration,light,X,cross,2,2,512,,Qwen3-4B,BF16,D0,,,"]
    if edit:
        edit(rows, replicas)
    profile = tmp_path / "04_replica_service.csv"
    for name, header, data in [(profile, REP_COLS, replicas),
                               (tmp_path / "02_service_runs.csv", RUN_COLS, rows)]:
        name.write_text("\n".join([header] + data) + "\n", encoding="utf-8-sig")
    return profile


def test_light_median_joined_by_run_and_replica(tmp_path, capsys):
    path = make_profile(tmp_path)
    services, fingerprint = read_services(path)
    s, = services
    assert (s.env_id, s.runs, s.replicas_observed, s.service_ms) == ("L", 2, 3, 8)
    policy = KVPolicy("profile", "local", 0.25, "wire", services, fingerprint)
    model = Engine.for_af16("h200", 4, 4, 8, kv=policy).performance
    assert model.kv_sender_cost(3) == 3*model.wire < model.kv_cost(3) == 24
    assert model.kv_report()["exclusion_ms"] == 2
    assert model.kv_report()["ready_ms"] == model.m["local_ready_to_worker"]
    with pytest.raises(ValueError, match="No matched"):
        Engine(Layout.parse("PD-P4TP4-D4TP1"), kv=policy)
    args = ["--af16", "4", "4", "8", "--ffn-device", "hpp2", "--batch", "4",
            "--kv-mode", "profile", "--kv-profile", str(path), "--kv-link", "local"]
    with pytest.raises(SystemExit):
        main(args)
    main(args + ["--kv-sender", "wire"])
    result = json.loads(capsys.readouterr().out)
    assert result["kv_timing"]["source"] == "measured_replica_median"
    assert result["totals"]["kv_busy_replica_ms"] == 32
    assert result["kv_timing"]["policy"]["fingerprint"] == fingerprint


@pytest.mark.parametrize("edit", [
    lambda a, b: b.append(b[0]),
    lambda a, b: a.append(a[0]),
    lambda a, b: b.pop(1),
    lambda a, b: b.__setitem__(0, b[0].replace(",48,6", ",48,7")),
    lambda a, b: b.__setitem__(0, b[0].replace(",48,6", ",NaN,")),
    lambda a, b: b.__setitem__(0, b[0].replace(",48,6", ",-48,")),
    lambda a, b: b.__setitem__(slice(0, 2), [b[0].replace(",8,48,6", ",1,6,6"),
                                             b[1].replace(",8,80,10", ",15,150,10")]),
    lambda a, b: a.__setitem__(0, a[0].replace("K03", "V06")),
    lambda a, b: a.__setitem__(0, a[0].replace("K03", "K08")),
    lambda a, b: a.__setitem__(0, a[0].replace("CAL-B16,2", "CAL-B16,1")),
    lambda a, b: a.__setitem__(0, a[0].replace("CAL-B16", "holdout")),
    lambda a, b: b.__setitem__(0, b[0].replace("Qwen3-4B", "Qwen2.5-3B")),
    lambda a, b: b.__setitem__(0, b[0].replace("BF16", "FP8")),
    lambda a, b: b.__setitem__(0, b[0].replace("local", "cross")),
    lambda a, b: b.__setitem__(3, b[3].replace("validation", "calibration")),
    lambda a, b: a.__setitem__(0, a[0].replace(",16,16,0,", ",16,15,1,")),
    lambda a, b: (a.__setitem__(1, a[1].replace(",L,", ",L2,")),
                  b.__setitem__(2, b[2].replace(",L,", ",L2,"))),
])
def test_reject_malformed_or_incomplete_rounds(tmp_path, edit):
    with pytest.raises(ValueError):
        read_services(make_profile(tmp_path, edit))


@pytest.mark.parametrize("kv", [dict(blocking=-.1), dict(blocking=1.1), dict(blocking=float("nan")),
                                dict(mode="profile"), dict(sender="other"), dict(link="remote")])
def test_invalid_parameters(kv):
    with pytest.raises(ValueError):
        KVPolicy(**kv)


def test_link_and_legacy_scope():
    wire = KVPolicy(mode="wire", link="cross")
    layout = Layout.parse("PD-P4TP2-D4TP2")
    mod = PerformanceModel(layout, 7, kv=wire)
    assert mod.kv_cost(4) == 4*mod.wire
    assert mod.kv_ready_ms == mod.m["cross_ready_to_worker"]
    assert mod.layout.cards == 8 and layout.kv_link == "local"
    assert mod.kv_report()["source"] == "wire_only"
    assert PerformanceModel(Layout.parse("PD-P4TP4-D4TP1"), 7).kv_report()["source"].endswith("extrapolated")
    for invalid in (lambda: Engine.for_af16("hpp2", 4, 4, 8, kv=wire, replay_local=True),
                    lambda: Engine(layout, 6, kv=wire),
                    lambda: Engine(Layout.parse("CO-TP2"), kv=wire)):
        with pytest.raises(ValueError):
            invalid()


def test_sender_occupancy_and_d_exclusion_do_not_release_kv_early():
    layout = Layout.parse("PD-P4TP4-D4TP1")
    serial = Engine(layout).run(layout.burst(4))["requests"]
    # Job 0 was prefilled alone. Jobs 1 and 2 share the second prefill step.
    assert serial[2]["kv_start_ms"] >= serial[1]["kv_end_ms"]
    engine = Engine(layout, kv=KVPolicy(sender="wire", blocking=0))
    parallel = engine.run(layout.burst(4))["requests"]
    assert parallel[2]["kv_start_ms"] < parallel[1]["kv_end_ms"]
    for r in parallel:
        assert r["first_ms"] >= r["kv_end_ms"] + engine.performance.kv_ready_ms
        assert r["kv_end_ms"] - r["kv_start_ms"] == pytest.approx(engine.performance.kv_cost(1))
    durations = []
    for fraction in (0, .5, 1):
        e = Engine(Layout.parse("PD-P4TP2-D4TP2"), kv=KVPolicy(blocking=fraction))
        result = e.run([(0, 0, 0), (50, 1, 0), (50, 1, 0)])
        durations.append(result["totals"].get("d_blocked_ms", 0.))
        assert result["totals"]["kv_busy_replica_ms"] == pytest.approx(3 * e.performance.kv_cost(1))
        assert all(r["first_ms"] > r["kv_end_ms"] for r in result["requests"])
    assert durations[0] == 0 < durations[1] < durations[2]


def test_poisson_identity_and_cache_separation(tmp_path):
    baseline = online.parameters([2], [42])
    assert baseline == online.parameters([2], [42], DEFAULT_KV) and "kv_policy" not in baseline
    scenario = KVPolicy("wire", "local", 0.5)
    custom = online.parameters([2], [42], scenario)
    assert custom["kv_timing"]["source"] == "wire_only" and custom == json.loads(json.dumps(custom))
    (tmp_path / "parameters.json").write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="same settings"):
        online.run_trials(tmp_path, [2], [42], 1, True, kv=scenario)
    key = ("hpp2", 4, 4, 8, 2, 42)
    a, b = online.simulate(key), online.simulate(key, scenario)
    assert a["trace_sha256"] == b["trace_sha256"]
    assert a["ttft_ms"] != b["ttft_ms"]
