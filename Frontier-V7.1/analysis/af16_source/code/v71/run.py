"""统一运行 Frontier V7.1 的 Qwen3-4B 仿真、实验、绘图和结果核对。"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from frontier.performance.hpp2_sol import DEFAULT_SOL, device_cost
from frontier.performance.sol_options import add_sol_options, parse_sol, sol_metadata

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_summary(dest, sol):
    """Check cross-entry parameters and record the complete paired study."""
    replay, af, qps = (dest / name for name in ("replay", "af16", "qps"))
    meta = sol_metadata(sol)
    for path in (replay / "sol_assumptions.json", af / "scenario.json"):
        record = json.loads(path.read_bytes())
        if any(record.get(key) != value for key, value in meta.items()):
            raise ValueError(f"Inconsistent SOL model at {path}")
    study = json.loads((qps / "manifest.json").read_bytes())
    chosen = "hpp2_ideal" if sol == DEFAULT_SOL else "hpp2_custom"
    if (study["scenarios"][chosen] != meta["sol"] or study["sensitivity_qps"] != study["qps"]
            or study["runs"] != len(study["qps"]) * len(study["seeds"]) * len(study["scenarios"])):
        raise ValueError("Incomplete or inconsistent QPS scenarios")
    anchor = read(af / "v7_replay.csv")
    if len(anchor) != 15 or any(r["archived_reference"] != "True" or
                                float(r["max_abs_difference"]) > 1e-9 for r in anchor):
        raise ValueError("AF16 did not agree with the matched local KV replays")
    summary = read(qps / "summary.csv")
    keys = ("scenario", "qps", "tps", "tps_card", "tps_user", "mean_width", "fraction_steps_17_24")
    result = dict(**meta, reference_audit=study["reference_audit"], matched_local_replays=len(anchor),
                  af16_points=len(read(af / "points.csv")), qps_runs=study["runs"],
                  qps_200_250=[{k: r[k] for k in keys} for r in summary if r["qps"] in ("200", "250")],
                  af16_peaks=[{k: r[k] for k in ("group", "p", "a", "f", "c", "tps", "tps_user")}
                              for r in read(af / "peaks.csv")])
    # 33..64 are operator-only checks; AF16 still admits at most 32 active requests per A.
    rows = [dict(batch=n, tp=16, **device_cost(n, 16, sol)) for n in range(1, 65)]
    with (dest / "tp16_widths.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if any(b["ffn_device_ms"] <= a["ffn_device_ms"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Invalid TP16 analytical device cost")
    result["entrypoint_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (dest / "overview.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def accuracy(dest, sol, plots):
    from experiments.accuracy import accuracy39, evaluate
    replay = dest / "replay"
    evaluate.main(replay, sol)
    folder = dest / "accuracy"
    folder.mkdir()
    rows, sums = accuracy39.verify(replay, ROOT)
    accuracy39.write(folder / "accuracy39.csv", rows)
    accuracy39.write(folder / "accuracy39_summary.csv", sums)
    if plots:
        from experiments.accuracy import plots as figures
        figures.sensitivity(replay)
        figures.matrix(replay)
        figures.draw(replay)
        accuracy39.draw(rows, sums[0], folder, None)
    print("39 组 H200 对齐完成，195 轮实测回放。", flush=True)


def heterogeneous(dest, sol, plots, reference=None, diagnostic=False):
    from experiments.heterogeneous import ideal, study
    folder = dest / "af16"
    folder.mkdir()
    study.verify_reference(folder, reference, sol=sol)
    experiment = study if diagnostic else ideal
    experiment.sweep(folder, sol=sol)
    (folder / "sol_assumptions.json").write_text(
        json.dumps(sol_metadata(sol), indent=2) + "\n", encoding="utf-8")
    if plots:
        experiment.render(folder, sol=sol)
    experiment.manifest(folder, reference, sol=sol)


def poisson(dest, sol, plots, args):
    from experiments.qps import sweep
    rates = getattr(args, "qps", None) or sweep.RATES
    seeds = getattr(args, "seeds", None) or sweep.SEEDS
    count = getattr(args, "requests", 128)
    sensitivity = getattr(args, "sensitivity_qps", None)
    sweep.sweep(dest / "qps", rates=rates, seeds=seeds, count=count, sol=sol,
                sensitivity_rates=rates if sensitivity is None else sensitivity)
    if plots:
        from experiments.pareto.plot_qps import draw_qps
        draw_qps(dest / "qps")


def timeline(dest, plots):
    from visualization import timeline as collect
    collect.main(["--out", str(dest / "timeline")])
    if plots:
        from visualization import build
        build.main(["--data", str(dest / "timeline"), "--output", str(dest / "Timeline.html")])


def ffn(dest, af16):
    from experiments.heterogeneous.ffn_breakdown import main as breakdown
    breakdown(["--af16", str(af16), "--output", str(dest / "ffn")])


def verify(folder):
    """Compare every original V7.1 numerical table, including column and row order."""
    baseline = json.loads((ROOT / "tests/reference.json").read_bytes())
    different = []
    for name, digest in baseline.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            different.append(name)
    if different:
        raise ValueError("与默认参数基准不一致或缺少文件 " + ", ".join(different))
    print(f"{len(baseline)} 份 CSV 与重构前的 V7.1 计算结果逐字节一致。")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="Frontier V7.1")
    sub = parser.add_subparsers(dest="task", title="实验与工具", required=True)
    names = {
        "all": "运行全部标准实验、FFN 统计和 Timeline",
        "accuracy": "回放 H200 实测输入，比较吞吐、TTFT、TPOT",
        "heterogeneous": "扫描全 H200 与 H200 + HPP2 的 16 卡配比和并发",
        "qps": "固定 P4/A4/F8，对相同的泊松轨迹做配对比较",
        "poisson": "持续泊松到达，按时间窗口统计并绘制三种配比的 QPS / C 前沿",
        "concurrency": "固定配比，单独扫描同时到达的请求数",
        "pareto": "根据已有的 AF16 结果重新生成帕累托前沿图",
        "ffn": "重放峰值配置并分解 FFN 耗时",
        "timeline": "采集配对时间线，生成离线页面",
        "case": "运行单个场景，参数见 python run.py case --help",
        "hpp2-plan": "复核 TP16 分块周期、跨层 APC 权重分配和通信开销",
        "model-check": "比较 Qwen3-4B 和 Qwen2.5-3B 的全驻留容量与通信数据量",
        "kv-validate": "用独立留出轮次核对新旧 KV 服务参数的预测误差",
        "verify": "验证默认实验的 71 份 CSV",
    }
    for key, label in names.items():
        p = sub.add_parser(key, help=label, description=label)
        if key == "verify":
            p.add_argument("--results", type=Path, default=RESULTS)
            continue
        if key in ("case", "poisson", "model-check", "kv-validate", "hpp2-plan"):
            continue
        p.add_argument("--output", type=Path, help="新输出目录，默认自动生成")
        if key not in ("ffn", "pareto", "concurrency"):
            p.add_argument("--no-plots", action="store_true", help="只计算数值，不出图或 HTML")
        if key in ("all", "accuracy", "heterogeneous", "concurrency", "qps"):
            add_sol_options(p)
        if key == "all":
            p.add_argument("--skip-diagnostics", action="store_true", help="不执行默认 SOL 的 FFN 及时间线对照")
        if key == "qps":
            p.add_argument("--qps", type=int, nargs="+")
            p.add_argument("--seeds", type=int, nargs="+")
            p.add_argument("--requests", type=int, default=128)
            p.add_argument("--sensitivity-qps", type=int, nargs="*", help="附加敏感性对照的 QPS，默认全部")
        if key == "heterogeneous":
            p.add_argument("--reference", type=Path, help="匹配的 replay/projection_rounds.csv")
            p.add_argument("--diagnostic-192", action="store_true", help="仅用于早期的 192 MiB 容量诊断")
        if key in ("ffn", "pareto"):
            p.add_argument("--af16", type=Path, default=RESULTS / "af16", help="已有的全驻留 AF16 实验目录")
        if key == "concurrency":
            p.add_argument("--split", type=int, nargs=3, default=[4,4,8], metavar=("P","A","F"))
            p.add_argument("--counts", type=int, nargs="+", help="1 到 128 之间的并发数")
    return parser, parser.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "hpp2-plan":
        from experiments.heterogeneous.hpp2_plan import main as plan
        return plan(argv[1:])
    if argv and argv[0] == "model-check":
        from experiments.heterogeneous.model_check import main as check
        return check(argv[1:])
    if argv and argv[0] == "kv-validate":
        from experiments.accuracy.kv_validate import main as validate
        return validate(argv[1:])
    if argv and argv[0] == "case":
        from frontier.engine.cli import main as single
        return single(argv[1:])
    if argv and argv[0] == "poisson":
        from experiments.qps.online import main as online
        return online(argv[1:])
    parser, args = parse(argv or ["--help"])
    task = args.task
    try:
        if task == "verify":
            return verify(args.results.resolve())
        sol = parse_sol(parser, args) if hasattr(args, "overlap") else DEFAULT_SOL
        plots = not getattr(args, "no_plots", False)
        if task == "all" and sol != DEFAULT_SOL and not args.skip_diagnostics:
            parser.error("自定义 SOL 请同时使用 --skip-diagnostics，避免和固定参数的诊断数据混用。")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = (args.output or RESULTS / "runs" / f"{task}_{stamp}").resolve()
        if dest.exists():
            parser.error(f"为保留已有结果，请指定一个新目录 {dest}")
        dest.mkdir(parents=True)
        print("本次输出", dest, flush=True)
        if task in ("all", "accuracy"):
            accuracy(dest, sol, plots)
        if task in ("all", "heterogeneous"):
            reference = dest / "replay/projection_rounds.csv" if task == "all" else args.reference
            heterogeneous(dest, sol, plots, reference, getattr(args, "diagnostic_192", False))
        if task in ("all", "qps"):
            poisson(dest, sol, plots, args)
        if task == "concurrency":
            from experiments.concurrency.sweep import paired
            paired(dest, args.split, args.counts, sol)
        if task == "pareto":
            from experiments.pareto.redraw import render
            render(args.af16.resolve(), dest)
        diagnostics = task == "all" and not args.skip_diagnostics
        if task == "ffn" or diagnostics:
            ffn(dest, dest / "af16" if diagnostics else args.af16.resolve())
        if task == "timeline" or diagnostics:
            timeline(dest, plots)
        if task == "all":
            write_summary(dest, sol)
        print("完成", dest)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
