"""One causal event loop for calibrated CO, PD and split A/F deployments.

Inputs are (arrival_ms, prefill_replica, decode_replica). Times are in ms.
Scheduling never sees benchmark outcomes. Detailed observation is opt-in.
"""
import heapq
import math
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from itertools import chain
from statistics import mean, median

from .events import EventType as Kind, ServiceEvent

from . import arrivals
from .deployment import FFNPool, Layout, MAX_ACTIVE
from frontier.performance.direct_m2n import DEVICE_TERMS, LAYERS, VECTOR_BYTES, WIDTHS
from frontier.performance.hpp2_sol import DEFAULT_SOL
from .legacy import read_af, table_layer
from frontier.performance.performance import PerformanceModel
from frontier.performance.kv_policy import DEFAULT_KV
from frontier.performance.residency import capacity
from frontier.performance.sol_options import sol_metadata

__all__ = ["Engine", "Layout", "read_af", "PROMPT", "OUTPUT", "BUDGET"]

PROMPT = 512
OUTPUT = 64
BUDGET = 4096


@dataclass
class Job:
    seq: int
    arrival: float
    p: int
    d: int
    remaining: int = PROMPT
    prefill_end: float = 0.0
    pull_start: float = 0.0
    kv_end: float = 0.0
    tokens: list = field(default_factory=list)


@dataclass
class Worker:
    role: str
    index: int
    tp: int
    waiting: deque = field(default_factory=deque)
    active: list = field(default_factory=list)
    busy: bool = False
    steps: int = 0
    blocked_until: float = 0.0


class Engine:
    """The layout determines resource ownership, independently of the arrival model."""

    @classmethod
    def for_af16(cls, group, p, a, f, *, replay_local=False, max_active=MAX_ACTIVE,
                 f_tp=None, bandwidth=18.0, hop_us=0.0, sol=DEFAULT_SOL, diagnostic=False,
                 keep_steps=False, keep_details=False, kv=DEFAULT_KV):
        if replay_local and kv.link == "cross":
            raise ValueError("A local replay cannot override KV to cross")
        layout = Layout.af16(group, p, a, f, replay_local=replay_local,
                             max_active=max_active, f_tp=f_tp, diagnostic=diagnostic)
        return cls(layout, bandwidth=bandwidth, hop_us=hop_us, sol=sol,
                   keep_steps=keep_steps, keep_details=keep_details, kv=kv)

    def __init__(self, layout, version=None, af=None, bandwidth=18.0, keep_steps=False,
                 *, direct_m2n=False, hop_us=0.0, sol=DEFAULT_SOL, keep_details=False, kv=DEFAULT_KV,
                 pd_steps=None):
        if version is None:
            if af is not None:
                warnings.warn("Legacy AF table selects V6. Use direct_m2n=True for V7.",
                              UserWarning, stacklevel=2)
            version = 6 if af is not None else 7
        if version not in range(2, 8):
            raise ValueError("Use 2..7. V0/V1 require a native Frontier run.")
        if af is not None and (version != 6 or layout.name != "PD-P4TP2-D4TP2"):
            raise ValueError("Legacy --af-table requires V6 and PD-P4TP2-D4TP2")
        if direct_m2n and (version != 7 or layout.name != "PD-P4TP2-D4TP2" or af is not None):
            raise ValueError("Direct M2N requires V7 and PD-P4TP2-D4TP2 without a legacy AF table")
        if layout.pool is not None and (version != 7 or af is not None or direct_m2n):
            raise ValueError("A fixed-card FFN pool already selects V7 Direct M2N")
        # Historical direct replay adds a TP16 pool to the eight H200 cards.
        # The 16-card experiment instead describes all devices in its layout.
        self.pool = FFNPool("hpp2", 8) if direct_m2n else layout.pool
        if self.pool is None and hop_us != 0:
            raise ValueError("hop_us requires Direct M2N")
        if sol != DEFAULT_SOL and (self.pool is None or self.pool.group != "hpp2"):
            raise ValueError("HPP2 SOL parameters require an HPP2 FFN pool")
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("Expected positive one-way GB/s")
        if pd_steps is not None and (self.pool or direct_m2n or af is not None):
            raise ValueError("Whole PD steps cannot use an FFN pool")
        self.pd_steps = pd_steps
        self.performance = PerformanceModel(layout, version, kv=kv, pd_steps=pd_steps)
        self.layout, self.version, self.af = self.performance.layout, version, af
        self.rate, self.hop_us, self.sol = bandwidth, hop_us, sol
        self.gpu, self.profile = self.performance.gpu, self.performance.profile
        self.m, self.link, self.wire = self.performance.m, self.performance.link, self.performance.wire
        self.width_counts = Counter()
        self.group = self.pool.group if self.pool else ("hpp2" if af is not None else "h200")
        self.heterogeneous = self.group == "hpp2"
        self.f_tp = self.pool.tp if self.pool else None
        self.slots = [0.0] * (self.pool.replicas if self.pool else int(af is not None))
        self.costs = {}
        if self.pool:
            self.costs = {
                n: self.performance.budget(n, bandwidth, hop_us,
                                           hpp2_tp=self.f_tp if self.heterogeneous else None, sol=sol)
                for n in WIDTHS
            }
        self.trace, self.keep_steps, self.keep_details = [], keep_steps, keep_details
        self.details = None
        self.residency = None
        self.queue, self.now = [], 0.0
        self._event_id = 0
        self._arrival_trace = False
        self.p = [Worker("p" if layout.d else "co", i, layout.ptp) for i in range(layout.p)]
        self.d = [Worker("d", i, layout.dtp) for i in range(layout.d)]
        self.sender = [0.0] * layout.p
        self.receiver = [0.0] * layout.d
        self._kv_waiting = []
        self.totals = defaultdict(float)
        if self.pool:
            self.cards_af = (layout.p * layout.ptp, layout.d * layout.dtp, self.pool.cards)
        if layout.pool:
            self.totals["d_blocked_ms"] = 0.0  # stable CSV columns, including no-stall runs

    @property
    def direct(self):
        """Compatibility view of the live cost table used by direct replay."""
        return self.costs if self.pool else None

    def event(self, at, kind, callback, *args):
        if at < self.now or not math.isfinite(at):
            raise ValueError("Invalid or noncausal event")
        self._event_id += 1
        # Resolve admissions and blocked resources before scheduling at equal time.
        after = int(kind == Kind.REPLICA_SCHEDULE)
        if self._arrival_trace:
            heapq.heappush(self.queue, (at, after, self._event_id, callback, args))
        else:
            event = ServiceEvent(at, kind, callback, args, self._event_id)
            heapq.heappush(self.queue, (at, after, event.id, event))

    def record(self, worker, stage, end, jobs):
        if self.keep_steps:
            self.trace.append(
                dict(
                    worker=f"{worker.role}{worker.index}",
                    stage=stage,
                    start_ms=self.now,
                    end_ms=end,
                    requests=[q.seq for q in jobs],
                )
            )

    def submit(self, worker, jobs):
        if worker.role == "d" and not self.layout.pool and self.pd_steps is None:
            worker.active.extend(jobs)
        else:
            worker.waiting.extend(jobs)
        if not worker.busy:
            worker.busy = True
            self.event(self.now, Kind.REPLICA_SCHEDULE, self.schedule, worker)

    def _direct_layer(self, item):
        """Charge a batch once, then schedule 36 layers at the same actual width."""
        self.width_counts[item["batch_tokens"]] += 1
        for key in ("gpu_full_ms", "gpu_ffn_ms", "attention_ms", "ffn_device_ms",
                    "wire_ms", "startup_ms", "weight_stream_ms", "pcie_activation_ms",
                    "endpoint_ms", "hops", *DEVICE_TERMS):
            self.totals[key] += item[key]
        self.totals["m2n_bytes"] += item["bytes_per_hop"] * item["hops"]
        self.totals["da_batch_steps"] += 1
        return (item["attention_ms"] / LAYERS, item["ffn_device_ms"] / LAYERS,
                (item["wire_ms"] + item["startup_ms"]) / (2 * LAYERS))

    def schedule(self, w):
        if not w.waiting and not w.active:
            w.busy = False
            return
        if self.now < w.blocked_until:
            if self.details is not None and w.role == "d":
                self.details["launch_blocks"].append(dict(
                    replica=w.index, start_ms=self.now, end_ms=w.blocked_until,
                    requests=[j.seq for j in chain(w.active, w.waiting)]))
            self.totals["d_blocked_ms"] += w.blocked_until - self.now
            self.event(w.blocked_until, Kind.REPLICA_SCHEDULE, self.schedule, w)
            return
        if w.role == "d" and self.slots:
            self._schedule_attention(w)
        else:
            self._schedule_gpu(w)

    def _schedule_attention(self, w):
        """Admit in FIFO order and start the first Attention → FFN transfer."""
        limit = self.pool.max_active if self.pool else MAX_ACTIVE
        # AF16 overflow stays in FIFO order outside the active set. Each step
        # scans at most one active batch, even under sustained overload.
        while w.waiting and len(w.active) < limit:
            w.active.append(w.waiting.popleft())
        dec = w.active[:limit]
        w.steps += 1
        n = len(dec)
        layer = (self._direct_layer(self.costs[n]) if self.pool
                 else table_layer(self.af, n, self.rate))
        if self.layout.pool:
            self.totals["decode_tokens"] += n
            self.totals["max_width"] = max(self.totals["max_width"], n)
            self.totals["max_waiting"] = max(self.totals["max_waiting"], len(w.waiting))
        self.event(self.now + layer[0] + layer[2], Kind.M2N_TRANSFER_END,
                   self.ffn, (w, dec, []), layer, LAYERS, self.now)

    def _schedule_gpu(self, w):
        """Prefill and unsplit GPU forwards, including colocated mixed batches."""
        # vLLM burst: first dispatch is eager. CO can issue one pipelined
        # decode before the pending prompts become eligible for the mixed step.
        if self.pd_steps is not None and w.role == "d":
            while w.waiting and len(w.active) < self.pd_steps.cap:
                w.active.append(w.waiting.popleft())
        dec = w.active.copy()
        new, completed = [], []
        room = BUDGET - len(dec)
        if self.version >= 4 and w.steps == 0:
            room = PROMPT
        if self.version >= 4 and w.role == "co" and w.steps == 1 and dec:
            room = 0
        prefill = 0
        while room and w.waiting and w.role != "d":
            q = w.waiting[0]
            size = min(room, q.remaining)
            new.append(q)
            prefill += size
            room -= size
            q.remaining -= size
            if not q.remaining:
                completed.append(w.waiting.popleft())
        w.steps += 1
        n = len(dec)
        batch = (w, dec, completed)
        if self.pd_steps is None:
            device = self.performance.forward(w.role, w.tp, prefill, n)
            dt = self.cycle(str(w.tp), n + len(new), device)
        else:
            # Whole-graph table includes the scheduling gap. Never charge it a second time.
            dt = self.pd_steps.step(w.role, len(completed), dec)
        self.record(
            w,
            "mixed" if prefill and dec else "prefill" if prefill else "decode",
            self.now + dt,
            dec + new,
        )
        self.event(self.now + dt, Kind.BATCH_STAGE_END, self.finish, *batch)

    def cycle(self, tp, size, device):
        return self.performance.cycle(tp, size, device)

    def ffn(self, batch, layer, left, start):
        """Reserve one layer on the earliest free FFN replica, breaking ties by ID."""
        slots, totals, queue = self.slots, self.totals, self.queue
        single, fixed = len(slots) == 1, self.layout.pool is not None
        callback = self.ffn
        while True:
            attn, ffn, wire = layer
            idx = 0 if single else slots.index(min(slots))
            begin = max(self.now, slots[idx])
            totals["df_queue_ms"] += begin - self.now
            end_ffn = slots[idx] = begin + ffn
            if fixed:
                totals["f_layer_calls"] += 1
            if self.details is not None:
                self.details["ffn_layers"].append(dict(
                    replica=batch[0].index, step_start_ms=start, layer=LAYERS - left + 1,
                    arrival_ms=self.now, start_ms=begin, end_ms=end_ffn, slot=idx))
            if left == 1:
                break
            at = end_ffn + 2 * wire + attn
            left -= 1
            # Long traces spend most events on consecutive FFN calls. If the next
            # callback is also FFN, dispatch it here with exactly the same heap
            # key. A non-FFN event or a tie with one goes back to the main loop.
            if not self._arrival_trace or (queue and queue[0][0] <= at and queue[0][3] != callback):
                self.event(at, Kind.M2N_TRANSFER_END, callback, batch, layer, left, start)
                return
            if at < self.now or not math.isfinite(at):
                raise ValueError("Invalid or noncausal event")
            self._event_id += 1
            if not queue or at < queue[0][0]:
                self.now = at
            else:
                event = (at, 0, self._event_id, callback, (batch, layer, left, start))
                self.now, _, _, _, (batch, layer, left, start) = heapq.heapreplace(queue, event)

        w, dec, _ = batch
        end = start + self.cycle(str(w.tp), len(dec), end_ffn + wire - start)
        if self.keep_steps:
            self.trace.append(
                dict(
                    worker=f"d{w.index}",
                    stage="attention_ffn",
                    start_ms=start,
                    end_ms=end,
                    requests=[q.seq for q in dec],
                )
            )
        self.event(end, Kind.BATCH_STAGE_END, self.finish, *batch)

    def finish(self, w, dec, completed):
        # A step already submitted can finish computing, but may only commit
        # when the worker's connector has returned. Charge the wait once.
        if self.now < w.blocked_until:
            self.totals["d_blocked_ms"] += w.blocked_until - self.now
            self.event(w.blocked_until, Kind.BATCH_STAGE_END, self.finish, w, dec, completed)
            return
        for q in completed:
            q.prefill_end = self.now
        if w.role == "p" and completed:
            count = len(completed)
            overhead = self.performance.prefill_overhead(count)
            by_d = defaultdict(list)
            for q in completed:
                by_d[q.d].append(q)
            for d, jobs in by_d.items():
                self.event(
                    self.now + overhead,
                    Kind.KV_CACHE_TRANSFER_START,
                    self.reserve,
                    w.index,
                    d,
                    jobs,
                )
        if w.role != "p":
            w.active.extend(completed)
            tail = self._decode_tail if self._arrival_trace else self.performance.token_tail(w.role)
            for q in dec + completed:
                q.tokens.append(self.now + tail)
            if self.details is not None and w.role == "d":
                self.details["commits"].append(dict(
                    replica=w.index, commit_ms=self.now, requests=[q.seq for q in dec]))
            w.active = [q for q in w.active if len(q.tokens) < OUTPUT]
        self.event(self.now, Kind.REPLICA_SCHEDULE, self.schedule, w)

    def reserve(self, p, d, jobs):
        if self.performance.kv.dispatch == "ready":
            # Service tables report per-request costs.  A congested destination
            # must never book an idle source for a time in the future.
            self._kv_waiting.extend((p, d, job) for job in jobs)
            self._issue_ready()
            return
        start, cost = self.now, self.performance.kv_cost(len(jobs))
        if self.version >= 5:
            start = max(start, self.sender[p], self.receiver[d])
            self.sender[p] = start + self.performance.kv_sender_cost(len(jobs))
            self.receiver[d] = start + cost
        self.event(start, Kind.KV_CACHE_TRANSFER_START, self.pull, d, jobs, cost)

    def _issue_ready(self):
        """Oldest eligible match. No access to future requests or ready times."""
        pending = []
        for p, d, job in self._kv_waiting:
            if self.now < self.sender[p] or self.now < self.receiver[d]:
                pending.append((p, d, job))
                continue
            cost = self.performance.kv_cost(1)
            send = self.performance.kv_sender_cost(1)
            if not 0 < send <= cost:
                raise ValueError("Invalid sender occupation or receive service")
            self.sender[p] = self.now + send
            self.receiver[d] = self.now + cost
            self.event(self.now, Kind.KV_CACHE_TRANSFER_START, self.pull, d, [job], cost)
            self.event(self.sender[p], Kind.KV_CACHE_TRANSFER_END, self._issue_ready)
            if send < cost:
                self.event(self.receiver[d], Kind.KV_CACHE_TRANSFER_END, self._issue_ready)
        self._kv_waiting = pending

    def pull(self, d, jobs, cost):
        w = self.d[d]
        end = self.now + cost
        if self.version >= 6:
            # Only the initial worker exclusion interval is variable. Incoming
            # requests still need full KV service and the ready delay below.
            w.blocked_until = self.now + cost * self.performance.kv.blocking
        for q in jobs:
            q.pull_start, q.kv_end = self.now, end
        self.totals["kv_busy_replica_ms"] += cost
        self.record(w, "kv", end, jobs)
        self.event(end + self.performance.kv_ready_ms, Kind.KV_CACHE_TRANSFER_END,
                   self.submit, w, jobs)

    def run(self, inputs):
        return self._run(inputs, arrival_trace=False)

    def run_arrival_trace(self, inputs):
        """Replay an AF16 or calibrated PD trace through drain, recording all token times.

        Inputs retain the run() tuple format. Requests include tokens_ms in
        absolute milliseconds. Aggregate metrics still span the full replay.
        """
        if not self.layout.pool and self.pd_steps is None:
            raise ValueError("Long arrival traces require an AF16 layout")
        return self._run(inputs, arrival_trace=True)

    def _run(self, inputs, *, arrival_trace):
        if any(w.steps for w in self.p):
            raise ValueError("Use a fresh engine per burst")
        inputs = arrivals.replay(inputs, self.layout.p, self.layout.d, bounded=not arrival_trace)
        self._arrival_trace = arrival_trace
        if self.pool and not self.layout.diagnostic:
            # capacity() checks one resident batch. HPP2 has at most three
            # A replicas, while H200 needs no HPP2 activation storage.
            resident = len(inputs)
            if arrival_trace:
                resident = min(resident, self.layout.d * self.pool.max_active) if self.heterogeneous else 1
            self.residency = capacity(self.group, *self.cards_af, resident,
                                      max_active=self.pool.max_active)
        # Old replay APIs reject traces over their contract; fixed-card layouts
        # queue excess requests instead. Both use the same scheduling functions.
        if self.slots and not self.layout.pool:
            if max(Counter(d for _, _, d in inputs).values()) > MAX_ACTIVE:
                raise ValueError("This replay supports at most 32 requests per DA. Use AF16 for FIFO admission.")
        if self.keep_details:
            self.details = dict(ffn_layers=[], commits=[], launch_blocks=[])
        jobs = []
        for seq, (arrival, p, d) in enumerate(inputs):
            q = Job(seq, arrival, p, d)
            jobs.append(q)
            self.event(arrival + self.performance.ingress_ms, Kind.REQUEST_ARRIVAL, self.submit, self.p[p], [q])
        if arrival_trace:
            # The fixed input events already have IDs. Keeping only the earliest
            # in the heap preserves ties and bounds heap depth for long streams.
            self._decode_tail = self.performance.token_tail("d")
            upcoming = sorted(self.queue, reverse=True)
            last_input_id = self._event_id
            self.queue = [upcoming.pop()]
        while self.queue:
            if arrival_trace:
                self.now, _, event_id, callback, args = heapq.heappop(self.queue)
                if event_id <= last_input_id and upcoming:
                    heapq.heappush(self.queue, upcoming.pop())
                callback(*args)
            else:
                self.now, _, _, event = heapq.heappop(self.queue)
                event.handle_event(self)
        if self._kv_waiting:
            raise RuntimeError("KV dispatcher did not drain")
        return self._results(jobs)

    def _results(self, jobs):
        close = self.performance.close_ms
        requests = []
        for q in jobs:
            if len(q.tokens) != OUTPUT or q.tokens[0] < (q.kv_end or q.prefill_end):
                raise RuntimeError("Invalid final request state")
            requests.append(
                dict(
                    seq=q.seq,
                    arrival_ms=q.arrival,
                    p=q.p,
                    d=q.d,
                    prefill_end_ms=q.prefill_end,
                    kv_start_ms=q.pull_start,
                    kv_end_ms=q.kv_end,
                    first_ms=q.tokens[0],
                    last_ms=q.tokens[-1],
                    end_ms=q.tokens[-1] + close,
                    ttft=q.tokens[0] - q.arrival,
                    tpot=(q.tokens[-1] - q.tokens[0]) / (OUTPUT - 1),
                    e2e=q.tokens[-1] + close - q.arrival,
                    output=len(q.tokens),
                )
            )
            if self._arrival_trace:
                requests[-1]["tokens_ms"] = q.tokens
        duration = max(r["end_ms"] for r in requests) - min(q.arrival for q in jobs)
        agg = {k: mean(r[k] for r in requests) for k in ("ttft", "tpot", "e2e")}
        agg.update(
            tps=OUTPUT * 1000 * len(jobs) / duration,
            duration_ms=duration,
            tpot_p50=median(r["tpot"] for r in requests),
            ttft_p50=median(r["ttft"] for r in requests),
        )
        agg.update(tps_per_user=1000 / agg["tpot"], tps_per_h200=agg["tps"] / self.layout.h200_count)
        result = dict(
            layout=self.layout.name, placement=self.link, batch=len(jobs), version=self.version,
            hpp2_projection=self.heterogeneous, metrics=agg, totals=dict(self.totals),
            requests=requests, steps=self.trace,
        )
        if self.pd_steps is not None:
            hpp = self.pd_steps.device != "GPU"
            cards = self.layout.d * self.layout.dtp // 2 if hpp else 0
            result.update(hpp2_projection=hpp, hpp2_count=cards, pd_only=True,
                          decode_device=self.pd_steps.device, max_active=self.pd_steps.cap)
            agg["tps_per_h200"] = agg["tps"] / (self.layout.cards - cards)
        if self.pool:
            result.update(direct_m2n=True, bandwidth_GBps=self.rate, hop_us=self.hop_us,
                          hpp2_count=self.pool.cards if self.heterogeneous else 0,
                          width_counts=dict(self.width_counts))
            if self.heterogeneous:
                result.update(sol_metadata(self.sol))
            if self.layout.pool:
                self._verify_split(len(jobs))
                if self.layout.diagnostic:
                    result["diagnostic_only"] = True
                result.update(f_tp=self.f_tp, f_replicas=len(self.slots),
                              assumption="full_residency_zero_endpoint")
            else:
                result.update(weight_stream_layers=0, m2n_protocol="rdma",
                              assumption="full_sram_zero_endpoint")
        if self.details is not None:
            self.details["tokens"] = {j.seq: list(j.tokens) for j in jobs}
            result["details"] = self.details
        return result

    def _verify_split(self, count):
        t = self.totals
        if (t["decode_tokens"] != OUTPUT * count
                or (self.heterogeneous and not math.isclose(
                    t["ffn_device_ms"], t["hpp2_compute_ms"] + t["hpp2_reduce_ms"]))
                or t["m2n_bytes"] != 2 * LAYERS * VECTOR_BYTES * OUTPUT * count
                or t["f_layer_calls"] != LAYERS * t["da_batch_steps"]
                or not math.isclose(t["wire_ms"], t["m2n_bytes"] / (1e6 * self.rate))
                or not math.isclose(t["startup_ms"], t["hops"] * self.hop_us / 1000)
                or any(t[k] for k in ("weight_stream_ms", "pcie_activation_ms", "endpoint_ms"))):
            raise RuntimeError("A/F accounting mismatch")
