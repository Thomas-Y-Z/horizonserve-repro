"""Module B: server-side temporal scheduler for the shared Thinker stage.

Injected through the Thinker's stage config (`scheduler_cls`).  It runs in the
Thinker EngineCore process and controls which *waiting* requests are visible to
vLLM's continuous-batching scheduler at each step boundary:

1. slack protection: urgent requests (slack < guard) are exposed first;
2. long-path admission cap: ordinary long-path prefills are hidden while the
   real downstream in-flight count (read from /dev/shm) plus long requests
   already running in the Thinker reaches the cap (or, for `horizon_work`,
   while the estimated downstream work would exceed the budget);
3. shared-stage path rotation: among non-urgent fresh requests the rotation
   phase decides which path is offered first; the other path is hidden for
   this step if the rotated path has waiting requests;
4. policy switch: native | edf | horizon | temporal_only | spatial_only |
   fixed_sm | horizon_work (hot-switchable through the board's params file).

Hiding = temporarily remove from self.waiting -> super().schedule() -> put back.
Running and preempted requests are never touched.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from pathlib import Path

from vllm.logger import init_logger
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

from horizon.horizon_shm import (H_HIDDEN_TOTAL, H_SCHED_STEPS, ParamWatcher, ShmBoard, request_class)

logger = init_logger(__name__)

TEMPORAL_POLICIES = {"horizon", "temporal_only", "fixed_sm", "horizon_work"}
_WORK_RE = re.compile(r"hz[tai]\d{6,}w(\d+)")
_IN_RE = re.compile(r"hz[tai]\d{6,}(?:w\d+)?m([taiv])")

DEFAULTS = {
    "policy": os.environ.get("HORIZON_POLICY", "native"),
    "slo": {"text": 1.0, "audio": 10.0, "image": 30.0},
    # profiled isolated first-response time per class (seconds)
    "est": {"text": 0.1, "audio": 3.0, "image": 8.0},
    "slack_guard": 0.5,          # seconds
    "long_cap": 4,
    "work_budget": 2000.0,       # horizon_work: estimated downstream work units
    "work_default": 300.0,       # estimated work of a new long request without hint
    "ring": ["short", "short", "long"],
    "demote_missed": False,
    "log_dir": None,
}


class HorizonScheduler(OmniARScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.board = None
        shm = os.environ.get("HORIZON_SHM")
        if shm:
            try:
                self.board = ShmBoard(shm)
            except Exception:  # noqa: BLE001
                logger.exception("HorizonScheduler: cannot open shm board %s", shm)
        self.watch = ParamWatcher(self.board, DEFAULTS) if self.board else None
        self._params = dict(DEFAULTS)
        self._cls: dict[str, str] = {}
        self._work_hint: dict[str, float] = {}
        self._fine: dict[str, str] = {}
        self._first_tok: dict[str, float] = {}
        self._first_sched: dict[str, float] = {}
        self._ring_pos = 0
        self._log_dir = None
        self._step_log = None
        self._req_log = None
        self._params_version = -1
        self._dec_ns: deque[int] = deque(maxlen=20000)
        self._stats = {"steps": 0, "temporal_steps": 0, "hidden_steps": 0, "hidden_reqs": 0,
                       "cap_hidden": 0, "rot_hidden": 0, "urgent_steps": 0, "urgent_reqs": 0}
        self._next_flush = time.monotonic() + 1.0
        logger.warning("HorizonScheduler active (board=%s, policy=%s)", shm, self._params["policy"])

    # ------------------------------------------------------------- helpers
    def _refresh_params(self):
        if not self.watch:
            return
        p = self.watch.get()
        if self.watch.version != self._params_version:
            self._params_version = self.watch.version
            self._params = dict(p)
            log_dir = p.get("log_dir")
            if log_dir != self._log_dir:
                self._close_logs()
                self._log_dir = log_dir
                if log_dir:
                    Path(log_dir).mkdir(parents=True, exist_ok=True)
                    self._step_log = open(Path(log_dir) / "sched_steps.jsonl", "a", buffering=1 << 16)
                    self._req_log = open(Path(log_dir) / "thinker_requests.jsonl", "a", buffering=1 << 16)
                self._dec_ns.clear()
                for k in self._stats:
                    self._stats[k] = 0
            logger.warning("HorizonScheduler params v%d: policy=%s cap=%s guard=%s",
                           self._params_version, p.get("policy"), p.get("long_cap"), p.get("slack_guard"))

    def _close_logs(self):
        for f in (self._step_log, self._req_log):
            if f:
                try:
                    f.flush()
                    f.close()
                except Exception:  # noqa: BLE001
                    pass
        self._step_log = self._req_log = None

    def _class_of(self, request) -> str:
        rid = request.request_id
        c = self._cls.get(rid)
        if c is None:
            c = request_class(rid) or request_class(getattr(request, "external_req_id", "") or "") or "text"
            self._cls[rid] = c
            m = _WORK_RE.search(rid)
            if m:
                self._work_hint[rid] = float(m.group(1))
            m = _IN_RE.search(rid)
            if m:  # paper-like workload: per (output:input) class SLO / estimate
                self._fine[rid] = f"{c}:{m.group(1)}"
        return c

    def add_request(self, request) -> None:  # type: ignore[override]
        self._class_of(request)
        super().add_request(request)

    # ------------------------------------------------------------ schedule
    def schedule(self):  # type: ignore[override]
        self._refresh_params()
        p = self._params
        policy = p.get("policy", "native")
        hidden: list = []
        t0 = time.perf_counter_ns()
        record = None
        if policy == "edf" and len(self.waiting) > 1:
            self._reorder_edf(p)
        elif policy in TEMPORAL_POLICIES and len(self.waiting) > 0:
            hidden, record = self._horizon_order(p, policy)
        dec = time.perf_counter_ns() - t0
        if policy != "native":
            self._dec_ns.append(dec)
        if self.board is not None:
            self.board.add(H_SCHED_STEPS)
            if hidden:
                self.board.add(H_HIDDEN_TOTAL, len(hidden))
        try:
            out = super().schedule()
        finally:
            if hidden:
                for r in hidden:
                    self.waiting.append(r)
        now = time.time()
        for nr in out.scheduled_new_reqs:
            self._first_sched.setdefault(nr.req_id, now)
        if record is not None and self._step_log is not None:
            record["dec_us"] = round(dec / 1000, 2)
            record["admitted"] = [self._cls.get(nr.req_id, "?")[0] for nr in out.scheduled_new_reqs]
            self._step_log.write(json.dumps(record) + "\n")
        self._stats["steps"] += 1
        if time.monotonic() >= self._next_flush:
            self._flush_stats()
        return out

    def _slo(self, rid, p) -> float:
        c = self._cls.get(rid, "text")
        return p["slo"].get(self._fine.get(rid, c), p["slo"].get(c, 10.0))

    def _est(self, rid, p) -> float:
        c = self._cls.get(rid, "text")
        return p["est"].get(self._fine.get(rid, c), p["est"].get(c, 0.0))

    def _deadline(self, r, p) -> float:
        self._class_of(r)
        return r.arrival_time + self._slo(r.request_id, p)

    def _reorder_edf(self, p):
        reqs = list(self.waiting)
        fixed = [r for r in reqs if r.status != RequestStatus.WAITING or r.num_computed_tokens > 0]
        fresh = [r for r in reqs if not (r.status != RequestStatus.WAITING or r.num_computed_tokens > 0)]
        fresh.sort(key=lambda r: self._deadline(r, p))
        self.waiting.clear()
        self.waiting.extend(fixed + fresh)

    def _horizon_order(self, p, policy):
        now = time.time()
        reqs = list(self.waiting)
        fixed, short, long_ = [], [], []
        for r in reqs:
            if r.status != RequestStatus.WAITING or r.num_computed_tokens > 0:
                fixed.append(r)
            elif self._class_of(r) == "text":
                short.append(r)
            else:
                long_.append(r)
        if not short and not long_:
            return [], None
        gfrac = p.get("slack_guard_frac")

        def guard_of(r):
            # guard proportional to the class SLO when slack_guard_frac is set, else absolute seconds
            return float(gfrac) * self._slo(r.request_id, p) if gfrac is not None else float(p["slack_guard"])

        def slack(r):
            return r.arrival_time + self._slo(r.request_id, p) - now - self._est(r.request_id, p)

        def salvageable(r):
            return r.arrival_time + self._slo(r.request_id, p) - now > 0

        urgent = [r for r in short + long_ if slack(r) < guard_of(r) and salvageable(r)]
        urgent.sort(key=slack)
        uset = {id(r) for r in urgent}
        short_n = [r for r in short if id(r) not in uset]
        long_n = [r for r in long_ if id(r) not in uset]
        if p.get("demote_missed"):
            short_n.sort(key=lambda r: (not salvageable(r), r.arrival_time))
            long_n.sort(key=lambda r: (not salvageable(r), r.arrival_time))

        # long-path admission cap on real downstream state
        running_long = [r for r in self.running if self._cls.get(r.request_id, "text") != "text"]
        downstream = self.board.inflight if self.board is not None else 0
        hidden, cap_hidden, rot_hidden = [], 0, 0
        if policy == "horizon_work" and self.board is not None:
            work_now = self.board.inflight_work + sum(
                self._work_hint.get(r.request_id, p["work_default"]) for r in running_long)
            budget = float(p["work_budget"])
            keep = []
            for r in long_n:
                w = self._work_hint.get(r.request_id, p["work_default"])
                if work_now + w <= budget or (work_now == 0):
                    keep.append(r)
                    work_now += w
                else:
                    hidden.append(r)
            cap_hidden = len(hidden)
            long_n = keep
        else:
            room = int(p["long_cap"]) - downstream - len(running_long)
            # urgent long requests also consume the room they will occupy
            if p.get("cap_count_urgent", True):
                room -= sum(1 for r in urgent if self._cls[r.request_id] != "text")
            if room < len(long_n):
                keep_n = max(room, 0)
                hidden = long_n[keep_n:]
                long_n = long_n[:keep_n]
                cap_hidden = len(hidden)

        # path rotation among ordinary fresh requests
        ring = p.get("ring") or ["short", "long"]
        phase = ring[self._ring_pos % len(ring)]
        if short_n and long_n:
            if phase == "short":
                first, second = short_n, long_n
            else:
                first, second = long_n, short_n
            # rotation: only the rotated path is visible this step (if it has requests)
            hidden += second
            rot_hidden = len(second)
            order = first
            self._ring_pos += 1
        else:
            order = short_n or long_n
            if order:
                # advance the ring past phases with no candidates so it stays fair
                self._ring_pos += 1
        self.waiting.clear()
        self.waiting.extend(fixed + urgent + order)

        st = self._stats
        st["temporal_steps"] += 1
        if hidden:
            st["hidden_steps"] += 1
            st["hidden_reqs"] += len(hidden)
            st["cap_hidden"] += cap_hidden
            st["rot_hidden"] += rot_hidden
        if urgent:
            st["urgent_steps"] += 1
            st["urgent_reqs"] += len(urgent)
        record = None
        if hidden or urgent:
            record = {"t": round(now, 4), "phase": phase, "n_short": len(short), "n_long": len(long_),
                      "urgent": len(urgent), "cap_hidden": cap_hidden, "rot_hidden": rot_hidden,
                      "downstream": downstream, "running_long": len(running_long),
                      "running": len(self.running)}
        return hidden, record

    # ------------------------------------------------- outputs / finishing
    def update_from_output(self, scheduler_output, model_runner_output):  # type: ignore[override]
        out = super().update_from_output(scheduler_output, model_runner_output)
        now = None
        for rid in scheduler_output.num_scheduled_tokens:
            if rid in self._first_tok:
                continue
            r = self.requests.get(rid)
            if r is not None and r.num_output_tokens > 0:
                now = now or time.time()
                self._first_tok[rid] = now
        return out

    def _free_request(self, request, delay_free_blocks: bool = False):  # type: ignore[override]
        rid = request.request_id
        cls = self._cls.pop(rid, None) or self._class_of(request)
        self._cls.pop(rid, None)
        now = time.time()
        n_out = request.num_output_tokens
        aborted = request.status == RequestStatus.FINISHED_ABORTED
        if cls != "text" and not aborted and self.board is not None:
            work = self._work_hint.get(rid) or float(max(n_out, 1))
            if cls == "audio":
                work = float(max(n_out, 1))  # downstream (Talker) work scales with Thinker output
            try:
                self.board.thinker_finished_long(rid, work)
            except Exception:  # noqa: BLE001
                logger.exception("board update failed")
        self._work_hint.pop(rid, None)
        fine = self._fine.pop(rid, None)
        ft = self._first_tok.pop(rid, None)
        fs = self._first_sched.pop(rid, None)
        if self._req_log is not None:
            rec = {"rid": rid, "cls": cls, "fine": fine, "arrival": round(request.arrival_time, 4),
                   "first_sched": round(fs, 4) if fs else None, "first_tok": round(ft, 4) if ft else None,
                   "finish": round(now, 4), "n_out": n_out, "n_prompt": request.num_prompt_tokens,
                   "status": request.status.name}
            if ft and n_out > 1:
                rec["tpot_ms"] = round((now - ft) * 1000 / (n_out - 1), 3)
            self._req_log.write(json.dumps(rec) + "\n")
        return super()._free_request(request, delay_free_blocks)

    def _flush_stats(self):
        self._next_flush = time.monotonic() + 1.0
        if self._step_log is None:
            return
        d = sorted(self._dec_ns)
        stats = dict(self._stats)
        if d:
            stats.update(dec_n=len(d), dec_mean_us=round(sum(d) / len(d) / 1000, 2),
                         dec_p50_us=round(d[len(d) // 2] / 1000, 2),
                         dec_p99_us=round(d[min(len(d) - 1, int(len(d) * 0.99))] / 1000, 2),
                         dec_max_us=round(d[-1] / 1000, 2))
        stats.update(kind="stats", t=round(time.time(), 3), policy=self._params.get("policy"),
                     waiting=len(self.waiting), running=len(self.running))
        try:
            (Path(self._log_dir) / "sched_stats.json").write_text(json.dumps(stats))
        except Exception:  # noqa: BLE001
            pass
        self._step_log.flush()
        if self._req_log:
            self._req_log.flush()
