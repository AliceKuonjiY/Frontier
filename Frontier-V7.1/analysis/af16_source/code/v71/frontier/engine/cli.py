import argparse
import csv
import json
from pathlib import Path

from .deployment import MAX_ACTIVE
from .engine import Engine, Layout, read_af
from frontier.performance.sol_options import add_sol_options, parse_sol
from frontier.performance.hpp2_tile import add_tile_options, parse_tile
from frontier.performance.kv_policy import add_kv_options, parse_kv


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python run.py case",
        description="Frontier V7.1 / Qwen3-4B FP8, BF16 KV, 512 in and 64 out, one finite request trace"
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--deployment", help="CO or PD deployment name")
    modes.add_argument("--af16", type=int, nargs=3, metavar=("P", "A", "F"),
                       help="Physical cards for the 16-card Direct M2N study")
    parser.add_argument("--ffn-device", choices=["h200", "hpp2"], help="Required with --af16")
    parser.add_argument("--max-active", type=int, help="Per-A FIFO admission limit for --af16 (1..32)")
    parser.add_argument("--placement", choices=["local", "cross"])
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument("--batch", type=int, help="Single simultaneous round-robin burst")
    inp.add_argument(
        "--arrivals", type=Path, help="CSV with arrival_ms,p,d. Replica numbers start at 0."
    )
    inp.add_argument("--qps", type=int, help="Poisson arrival rate (requests/s)")
    parser.add_argument("--requests", type=int, help="Poisson request count (default 128)")
    parser.add_argument("--seed", type=int, help="Poisson seed (default 42)")
    parser.add_argument("--details", action="store_true", help="Record FFN layers, commits and token timestamps in --output")
    parser.add_argument("--version", type=int, choices=range(2, 8),
                        help="Historical replay mode. Frontier V7.1 uses mode 7 by default, legacy AF uses 6.")
    af = parser.add_mutually_exclusive_group()
    af.add_argument("--af-table", type=Path, help="Historical V6 AF table including PCIe endpoints")
    af.add_argument("--direct-m2n", action="store_true",
                    help="V7.1 projection with 8 HPP2, weights resident, zero endpoint costs")
    parser.add_argument("--hop-us", type=float, help="Fixed latency per one-way hop, default 0 us")
    parser.add_argument(
        "--bandwidth", type=float, default=None, help="DA-DF GB/s per direction, default 18"
    )
    parser.add_argument("--output", type=Path, help="Write metrics, requests and steps to a new JSON file")
    add_sol_options(parser)
    add_tile_options(parser)
    add_kv_options(parser)
    args = parser.parse_args(argv)
    kv = parse_kv(parser, args)
    sol = parse_sol(parser, args)
    tile = parse_tile(parser, args)
    if args.details and not args.output:
        parser.error("--details requires --output")
    if args.output and args.output.exists():
        parser.error(f"Choose a new --output path, already exists: {args.output}")
    if args.qps is None and (args.requests is not None or args.seed is not None):
        parser.error("--requests and --seed require --qps")
    if args.af16:
        if not args.ffn_device or args.placement or args.af_table or args.direct_m2n:
            parser.error("--af16 requires --ffn-device and uses Direct M2N. Set the P/A link with --kv-link")
    elif args.ffn_device or args.max_active is not None:
        parser.error("--ffn-device and --max-active require --af16")
    if args.bandwidth is not None and not (args.af_table or args.direct_m2n or args.af16):
        parser.error("--bandwidth requires --direct-m2n or a legacy --af-table")
    if args.hop_us is not None and not (args.direct_m2n or args.af16):
        parser.error("--hop-us requires --direct-m2n")
    try:
        if args.af16:
            layout = Layout.af16(args.ffn_device, *args.af16, max_active=(
                MAX_ACTIVE if args.max_active is None else args.max_active))
        else:
            layout = Layout.parse(args.deployment, args.placement or "local")
        if args.arrivals:
            with args.arrivals.open(encoding="utf-8-sig", newline="") as f:
                inputs = [
                    (float(row["arrival_ms"]), int(row["p"]), int(row["d"]))
                    for row in csv.DictReader(f)
                ]
        elif args.qps is not None:
            inputs = layout.poisson(args.qps, 42 if args.seed is None else args.seed,
                                    128 if args.requests is None else args.requests)
        else:
            inputs = layout.burst(args.batch)
        table = read_af(args.af_table) if args.af_table else None
        rate = args.bandwidth if args.bandwidth is not None else 18.0
        engine = Engine(layout, args.version, table, rate, bool(args.output), keep_details=args.details,
                        direct_m2n=args.direct_m2n, hop_us=args.hop_us or 0.0, sol=sol, kv=kv, tile=tile)
        result = engine.run(inputs)
        if tile is not None and args.details:
            from experiments.heterogeneous.ffn_breakdown import attribute_case
            result["details"]["tpot_breakdown"] = attribute_case(engine, result)
        result["kv_timing"] = engine.performance.kv_report()
        if args.af16:
            result.update(residency=engine.residency, max_active=layout.pool.max_active)
        elif tile is not None:
            result["residency"] = engine.residency
        if table:
            result.update(hpp2_count=8, bandwidth_GBps=rate)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
            with args.output.open("x", encoding="utf8") as stream:
                stream.write(payload)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("steps", "requests", "details")}, allow_nan=False
            )
        )
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
