"""Optional KV timing scenarios. Only calibration splits can supply service values."""
import csv
import hashlib
import io
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Service:
    link: str
    p_tp: int
    d_tp: int
    env_id: str
    service_ms: float
    runs: int
    replicas_observed: int


@dataclass(frozen=True)
class KVPolicy:
    mode: str = "trace"
    link: str | None = None
    blocking: float = 1.0
    sender: str = "serial"
    services: tuple[Service, ...] = ()
    fingerprint: str = ""
    dispatch: str = "reserve"

    def __post_init__(self):
        if self.dispatch not in ("ready", "reserve"):
            raise ValueError("Expected KV dispatch ready or reserve")
        if self.mode not in ("trace", "wire", "profile") or self.link not in (None, "local", "cross"):
            raise ValueError("Unknown KV timing mode or link")
        if self.sender not in ("serial", "wire") or not 0 <= self.blocking <= 1:
            raise ValueError("Expected --kv-blocking in [0,1] and --kv-sender serial or wire")
        if (self.mode == "profile") != bool(self.services) or bool(self.services) != bool(self.fingerprint):
            raise ValueError("Use --kv-mode profile together with --kv-profile 04_replica_service.csv")
        keys = set()
        for s in self.services:
            key = s.link, s.p_tp, s.d_tp
            if (key in keys or s.link not in ("local", "cross") or not s.env_id or
                    min(s.p_tp, s.d_tp, s.runs, s.replicas_observed) < 1 or
                    not math.isfinite(s.service_ms) or s.service_ms <= 0):
                raise ValueError("Duplicate or invalid KV service")
            keys.add(key)

    def apply(self, layout, version):
        if self != DEFAULT_KV and (version != 7 or not layout.d):
            raise ValueError("KV overrides require a V7.1 PD or AF16 layout")
        return replace(layout, placement=self.link) if self.link else layout

    def select(self, layout):
        for service in self.services:
            if (service.link, service.p_tp, service.d_tp) == (layout.kv_link, layout.ptp, layout.dtp):
                return service
        if self.mode == "profile":
            raise ValueError(f"No matched calibration for {layout.kv_link} TP{layout.ptp} -> TP{layout.dtp}")

    def metadata(self):
        result = {**asdict(self), "services": [asdict(s) for s in self.services]}
        if self.dispatch == "reserve":
            result.pop("dispatch")  # Preserve checksums of historical experiment manifests.
        return result


DEFAULT_KV = KVPolicy()

# The protocol is deliberately narrow. Other runs (in particular the old V06
# holdout) cannot become training cases just by relabelling the split column.
CALIBRATION = {
    "K01": ("local", 2, 2, 1),
    "K02": ("cross", 2, 2, 1),
    "K03": ("local", 2, 2, 16),
    "K04": ("cross", 2, 2, 16),
    "K05": ("local", 4, 1, 32),
}
PLANNED_ENV = {"L22": ("local", 2, 2), "X22": ("cross", 2, 2), "L41": ("local", 4, 1)}


def read_csv_rows(raw, fields, name):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = reader.fieldnames or []
    if len(header) != len(set(header)) or not fields.issubset(header):
        raise ValueError(f"Unexpected columns in {name}, required {sorted(fields)}")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Malformed CSV in {name} at line {reader.line_num}")
        yield {k: v.strip() for k, v in row.items()}


def read_services(path):
    """Join AI Lab 04 with 02. Never infer occupancy or blocking from D service."""
    path = Path(path)
    runs = path.with_name("02_service_runs.csv")
    raw02, raw04 = runs.read_bytes(), path.read_bytes()
    common = {"run_id", "split", "trace_level", "env_id", "link", "p_tp", "d_tp", "prompt_tokens", "status"}
    plan = {}
    run_fields = common | {"case_id", "input_set_id", "batch", "success", "failed",
                           "p_replicas", "d_replicas", "output_tokens"}
    for r in read_csv_rows(raw02, run_fields, runs.name):
        run = r["run_id"]
        if not run or run in plan:
            raise ValueError(f"Empty or duplicate run_id in 02: {run}")
        plan[run] = r
    reserved = {r["input_set_id"] for r in plan.values()
                if r["split"] == "validation" or r["case_id"] in ("K06", "K07", "K08")}
    observations = defaultdict(dict)
    required = common | {"model", "kv_dtype", "replica_id", "requests", "kv_union_ms", "service_ms"}
    for r in read_csv_rows(raw04, required, path.name):
        run = r["run_id"]
        if run not in plan or any(plan[run][k] != r[k] for k in common - {"status"}):
            raise ValueError(f"02/04 run metadata mismatch for {run}")
        if (r["split"], r["trace_level"]) != ("calibration", "light"):
            continue
        if plan[run]["status"] in ("failed", "unsupported", "partial"):
            continue
        if not r["status"] and not any(r[k] for k in ("requests", "kv_union_ms", "service_ms")):
            continue
        rid = r["replica_id"]
        if (r["status"] != "ok" or plan[run]["status"] != "ok" or not rid or rid in observations[run]
                or (r["model"], r["kv_dtype"], r["prompt_tokens"], plan[run]["output_tokens"])
                != ("Qwen3-4B", "BF16", "512", "64")):
            raise ValueError(f"Invalid calibration row or duplicate replica for {run}/{rid}")
        n, union = int(r["requests"]), float(r["kv_union_ms"])
        if n <= 0 or not math.isfinite(union) or union <= 0:
            raise ValueError(f"Invalid requests or kv_union_ms for {run}/{rid}")
        value = union / n
        if r["service_ms"] and not math.isclose(float(r["service_ms"]), value, abs_tol=0.00051):
            raise ValueError(f"service_ms differs from kv_union_ms / requests for {run}/{rid}")
        observations[run][rid] = (n, value)
    groups, env, ids = defaultdict(list), {}, defaultdict(set)
    topology_by_env = dict(PLANNED_ENV)
    for run, r in plan.items():
        if (r["split"], r["trace_level"], r["status"]) != ("calibration", "light", "ok"):
            continue
        key = r["link"], int(r["p_tp"]), int(r["d_tp"])
        batch, replicas = int(r["batch"]), observations[run]
        if (CALIBRATION.get(r["case_id"]) != (*key, batch)
                or int(r["p_replicas"]) * key[1] != 4 or int(r["d_replicas"]) * key[2] != 4
                or not r["input_set_id"] or r["input_set_id"] in reserved
                or r["input_set_id"].upper().startswith("VAL-")):
            raise ValueError(f"Expected independent K01-K05 calibration topology and inputs for {run}")
        per_d, extra = divmod(batch, int(r["d_replicas"]))
        expected = [per_d + (i < extra) for i in range(min(batch, int(r["d_replicas"])))]
        if (int(r["success"]) != batch or int(r["failed"]) != 0
                or sorted(n for n, v in replicas.values()) != sorted(expected)):
            raise ValueError(f"Incomplete or non-round-robin calibration run {run}")
        if (not r["env_id"] or env.setdefault(key, r["env_id"]) != r["env_id"]
                or topology_by_env.setdefault(r["env_id"], key) != key):
            raise ValueError(f"Ambiguous environment for KV topology {key}")
        groups[key].extend(v for n, v in replicas.values())
        ids[key].add(run)
    if not groups:
        raise ValueError("No complete ok calibration/light rows in 02 and 04")
    entries = tuple(Service(*key, env[key], median(values), len(ids[key]), len(values))
                    for key, values in sorted(groups.items()))
    signature = hashlib.sha256(raw02 + b"\0" + raw04).hexdigest()
    return entries, signature


def add_kv_options(parser):
    parser.add_argument("--kv-dispatch", choices=("ready", "reserve"),
                        help="Issue only when both endpoints are free (profile default); reserve replays legacy FCFS")
    parser.add_argument("--kv-mode", choices=("trace", "wire", "profile"), default="trace",
                        help="Historical service, wire-only sensitivity or measured 02+04 calibration")
    parser.add_argument("--kv-profile", type=Path, help="04_replica_service.csv beside 02_service_runs.csv")
    parser.add_argument("--kv-link", choices=("local", "cross"), help="Logical P to D/A link, independent of card count")
    parser.add_argument("--kv-blocking", type=float, default=1., help="Worker exclusion prefix fraction [0,1]")
    parser.add_argument("--kv-sender", choices=("serial", "wire"),
                        help="P reservation: entire service or only wire time (sensitivity)")


def parse_kv(parser, args):
    try:
        if bool(args.kv_profile) != (args.kv_mode == "profile"):
            raise ValueError("--kv-profile and --kv-mode profile must be specified together")
        if args.kv_mode == "profile" and not args.kv_sender:
            raise ValueError("D measurements do not determine P occupancy. Specify --kv-sender serial or wire")
        entries, signature = read_services(args.kv_profile) if args.kv_profile else ((), "")
        dispatch = getattr(args, "kv_dispatch", None) or ("ready" if args.kv_mode == "profile" else "reserve")
        return KVPolicy(args.kv_mode, args.kv_link, args.kv_blocking, args.kv_sender or "serial",
                        entries, signature, dispatch)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


def scenario_label(meta):
    kv = meta.get("kv_policy")
    if not kv:
        return ""
    suffix = " · ready" if kv.get("dispatch") == "ready" else ""
    return f"KV {kv['link'] or 'cross'}/{kv['mode']} · P={kv['sender']} · D={kv['blocking']*100:.8g}%" + suffix
