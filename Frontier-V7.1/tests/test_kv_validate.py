"""Synthetic single-wave measurements only, written to pytest's temporary directory."""
import json

import pytest

import run
from experiments.accuracy.kv_validate import report
from frontier.engine.engine import Engine, Layout
from frontier.performance.kv_policy import KVPolicy, read_services


RUN = ("run_id,split,trace_level,case_id,input_set_id,env_id,link,p_tp,d_tp,p_replicas,d_replicas,"
       "batch,prompt_tokens,output_tokens,success,failed,status,ttft_ms,tpot_ms,tps")
REPLICA = ("run_id,split,trace_level,env_id,link,p_tp,d_tp,prompt_tokens,status,model,kv_dtype,"
           "replica_id,requests,kv_union_ms,service_ms")
BASE = "v1,validation,baseline,K06,VAL1,L22,local,2,2,2,2,32,512,64,32,0,ok,100,3,5500"


def fixture(tmp_path, *extra, env="L22"):
    path = tmp_path / "04_replica_service.csv"
    runs = [RUN,
            f"c,calibration,light,K01,CAL,{env},local,2,2,2,2,1,512,64,1,0,ok,1,1,1",
            "cb,calibration,baseline,K01,CAL,L22,local,2,2,2,2,1,512,64,1,0,ok,1,1,1",
            "x,calibration,light,K02,CAL,X22,cross,2,2,2,2,1,512,64,1,0,ok,,,",
            "h,calibration,light,K05,CAL32,L41,local,4,1,1,4,32,512,64,32,0,ok,,,",
            *extra]
    replicas = [REPLICA,
                f"c,calibration,light,{env},local,2,2,512,ok,Qwen3-4B,BF16,D0,1,4,",
                "x,calibration,light,X22,cross,2,2,512,ok,Qwen3-4B,BF16,D0,1,2,"]
    replicas.extend(f"h,calibration,light,L41,local,4,1,512,ok,Qwen3-4B,BF16,D{i},8,24," for i in range(4))
    path.with_name("02_service_runs.csv").write_text("\n".join(runs), encoding="utf-8-sig")
    path.write_text("\n".join(replicas), encoding="utf-8-sig")
    return path


def test_holdout_medians_and_eight_card_replays(tmp_path, capsys):
    path = fixture(tmp_path, BASE,
                   "v2,validation,baseline,K06,VAL2,L22,local,2,2,2,2,32,512,64,32,0,ok,104,5,4500",
                   "v3,validation,light,K06,VAL1,L22,local,2,2,2,2,32,512,64,32,0,ok,1,1,1",
                   "v4,validation,baseline,K06,VAL3,L22,local,2,2,2,2,32,512,64,31,1,partial,1,1,1",
                   "v5,validation,baseline,K07,VAL1,X22,cross,2,2,2,2,32,512,64,32,0,ok,100,4,4500",
                   "v6,validation,baseline,K08,VAL4,L41,local,4,1,1,4,64,512,64,64,0,ok,200,5,6500")
    run.main(["kv-validate", "--kv-profile", str(path), "--kv-sender", "wire", "--kv-blocking", "0.5"])
    result = json.loads(capsys.readouterr().out)
    cases = result["cases"]
    assert not result["skipped"]
    assert cases["K06"]["samples"] == 2 and cases["K06"]["run_ids"] == ["v1", "v2"]
    assert {k: v["measured"] for k, v in cases["K06"]["metrics"].items()} == {
        "ttft_ms": 102, "tpot_ms": 4, "tps": 5000}
    assert cases["K08"]["batch"] == 64 and cases["K08"]["layout"] == "PD-P4TP4-D4TP1"
    layout = Layout.parse("PD-P4TP2-D4TP2", "local")
    policies = {"trace": KVPolicy(link="cross"),
                "profile": KVPolicy("profile", "cross", .5, "wire", *read_services(path))}
    for mode, policy in policies.items():
        prediction = Engine(layout, kv=policy).run(layout.burst(32))["metrics"]
        for key, name in (("ttft_ms", "ttft"), ("tpot_ms", "tpot"), ("tps", "tps")):
            metric = cases["K07"]["metrics"][key]
            assert metric[mode] == prediction[name]
            assert metric[mode + "_error_pct"] == pytest.approx(100 * (metric[mode] / metric["measured"] - 1))


def test_no_baselines_or_no_matching_calibration(tmp_path):
    path = fixture(tmp_path)
    result = report(path, "serial")
    assert not result["cases"] and set(result["skipped"]) == {"K06", "K07", "K08"}
    with pytest.raises(SystemExit):
        run.main(["kv-validate", "--kv-profile", str(path)])
    result = report(fixture(tmp_path, BASE, env="other"), "serial")
    assert not result["cases"] and "L22" in result["skipped"]["K06"]
    result = report(fixture(tmp_path, BASE.replace("L22", "lab2"), env="lab2"), "serial")
    assert result["cases"]["K06"]["env_id"] == "lab2"


@pytest.mark.parametrize("bad", [
    BASE.replace("v1,", "c,"), BASE.replace("v1,", ","), BASE.replace("VAL1", "CAL"), BASE.replace("K06", "K01"),
    BASE.replace("L22", "X22"), BASE.replace("local", "cross"), BASE.replace(",32,512", ",16,512"),
    BASE.replace(",32,0,ok", ",31,1,ok"), BASE.replace(",100,", ",NaN,"), BASE.replace("5500", "0"),
    BASE.replace(",100,", ",,"),
])
def test_invalid_validation_round(tmp_path, bad):
    with pytest.raises(ValueError):
        report(fixture(tmp_path, bad), "wire")
