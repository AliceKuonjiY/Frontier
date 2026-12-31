"""仅用 K06–K08 的独立 baseline 轮次比较原始 trace 和指定的 KV 校准方案。"""
import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import median

from frontier.engine.engine import Engine, Layout
from frontier.performance.kv_policy import KVPolicy, PLANNED_ENV, read_csv_rows, read_services


# Eight H200s even for X22, where the two groups of four are on different hosts.
CASES = {
    "K06": ("local", 2, 2, 32),
    "K07": ("cross", 2, 2, 32),
    "K08": ("local", 4, 1, 64),
}
METRICS = {"ttft_ms": "ttft", "tpot_ms": "tpot", "tps": "tps"}


def _holdout(path):
    # read_services already checks run_id uniqueness and the 02/04 join.
    fields = {"case_id", "input_set_id", "p_replicas", *METRICS}
    rows = list(read_csv_rows(path.read_bytes(), fields, path.name))
    samples = {case: [] for case in CASES}
    for r in rows:
        if (r["split"], r["trace_level"], r["status"]) != ("validation", "baseline", "ok"):
            continue
        case, run = r["case_id"], r["run_id"]
        if case not in CASES or not r["input_set_id"]:
            raise ValueError(f"{run} 不属于独立的 K06–K08 验证集，请核对 case_id 和 input_set_id")
        link, p, d, batch = CASES[case]
        env = r["env_id"]
        if (not env or PLANNED_ENV.get(env, (link, p, d)) != (link, p, d)
                or samples[case] and samples[case][0]["env_id"] != env):
            raise ValueError(f"{run} 的环境与工况不一致")
        expected = dict(link=link, p_tp=p, d_tp=d, p_replicas=4 // p, d_replicas=4 // d,
                        prompt_tokens=512, output_tokens=64, batch=batch, success=batch, failed=0)
        for key, value in expected.items():
            if r[key] != str(value):
                raise ValueError(f"{run} 的 {key} 应为 {value}")
        for key in METRICS:
            try:
                r[key] = float(r[key])
            except ValueError as exc:
                raise ValueError(f"{run} 的 {key} 缺失或不是数值") from exc
            if not math.isfinite(r[key]) or r[key] <= 0:
                raise ValueError(f"{run} 的 {key} 必须为有限正数")
        samples[case].append(r)
    return samples


def report(path, sender, blocking=1., dispatch="reserve"):
    path = Path(path)
    services, fingerprint = read_services(path)
    policy = KVPolicy("profile", sender=sender, blocking=blocking, services=services,
                      fingerprint=fingerprint, dispatch=dispatch)
    samples = _holdout(path.with_name("02_service_runs.csv"))
    cases, skipped = {}, {}
    for case, (link, p, d, batch) in CASES.items():
        rows = samples[case]
        if not rows:
            skipped[case] = "暂无 status=ok 的独立 validation/baseline 实测轮次"
            continue
        env = rows[0]["env_id"]
        if not any((s.env_id, s.link, s.p_tp, s.d_tp) == (env, link, p, d) for s in services):
            skipped[case] = f"缺少与 {env} 环境及拓扑匹配的 calibration/light 校准数据"
            continue
        layout = Layout.parse(f"PD-P4TP{p}-D4TP{d}", "local")
        trace = Engine(layout, kv=KVPolicy(link=link)).run(layout.burst(batch))["metrics"]
        profile = Engine(layout, kv=replace(policy, link=link)).run(layout.burst(batch))["metrics"]
        metrics = {}
        for key, name in METRICS.items():
            actual = median(r[key] for r in rows)
            metrics[key] = dict(measured=actual, trace=trace[name], profile=profile[name],
                                trace_error_pct=100 * (trace[name] - actual) / actual,
                                profile_error_pct=100 * (profile[name] - actual) / actual)
        cases[case] = dict(env_id=env, link=link, layout=layout.name, batch=batch, samples=len(rows),
                           run_ids=[r["run_id"] for r in rows], metrics=metrics)
    return dict(note="实测取独立 baseline 各轮中位数。相对误差为（预测值－实测值）÷ 实测值 × 100%。"
                     "trace 保留原始参数，profile 使用指定的发送端和阻塞假设，不按验证结果择优。",
                policy=policy.metadata(), cases=cases, skipped=skipped)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py kv-validate", description=__doc__)
    parser.add_argument("--kv-profile", type=Path, required=True,
                        help="与 02_service_runs.csv 同目录的 04_replica_service.csv")
    parser.add_argument("--kv-sender", required=True, choices=("serial", "wire"), help="指定 P 端占用假设")
    parser.add_argument("--kv-dispatch", choices=("ready", "reserve"), default="reserve",
                        help="ready 按两端就绪逐请求调度。留出验证默认保留历史 reserve 口径")
    parser.add_argument("--kv-blocking", type=float, default=1., help="指定 D 端阻塞比例，范围 [0,1]，默认 1")
    args = parser.parse_args(argv)
    try:
        result = report(args.kv_profile, args.kv_sender, args.kv_blocking, args.kv_dispatch)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
