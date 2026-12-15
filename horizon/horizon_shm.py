"""Module A: cross-stage control board in /dev/shm.

One board per GPU and run tag: /dev/shm/horizon_ctrl_gpu{i}_{tag}. Every stage
process of that server maps the same file:

* header (float64[64]): compact counters, current Thinker SM, EWMA, policy code
* slot table (MAX_SLOTS rows): one row per long-path request that has left the
  Thinker but has not produced its final output yet.  The counters are derived
  from the slot table under an flock, so a crashed hook cannot drift a counter
  forever: stale slots are swept after SLOT_TTL_S.

Reads are lock-free (aligned 8-byte loads); writes take an fcntl lock on a
sidecar lock file, which costs a few microseconds.
"""
from __future__ import annotations

import fcntl
import json
import mmap
import os
import re
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

MAGIC = 0x484F5249  # "HORI"
HDR = 64
MAX_SLOTS = 512
SLOT_TTL_S = float(os.environ.get("HORIZON_SLOT_TTL_S", "900"))

# header indices
H_MAGIC = 0
H_ACTIVE = 1            # downstream_active_count: requests inside a downstream stage engine
H_INFLIGHT = 2          # downstream_queued_or_inflight: left Thinker, final output not done
H_THINKER_SM = 3        # current_thinker_sm (0 = full device)
H_BW_EWMA = 4           # PyNVML memory-activity EWMA (percent)
H_POLICY = 5            # policy code (informational)
H_INFLIGHT_WORK = 6     # sum of estimated downstream work of inflight slots
H_ACTIVE_PULSES = 7     # number of 0 -> >0 transitions of ACTIVE
H_ENTER = 8             # total downstream stage entries
H_EXIT = 9              # total downstream stage exits
H_GC_SWITCHES = 10
H_GC_LIMITED_STEPS = 11
H_THINKER_STEPS = 12
H_HIDDEN_TOTAL = 13     # total request-steps hidden by HorizonScheduler
H_SCHED_STEPS = 14
H_LAST_UPDATE = 15
H_SWEPT = 16            # stale slots reclaimed
H_THINKER_FINISH_LONG = 17
H_FINAL_DONE = 18
H_NVML_SAMPLES = 19
H_DOWNSTREAM_ERRORS = 20
H_ACTIVE_STEPS = 21     # Thinker steps executed while downstream active
H_ABORTED = 22          # slots released by client aborts

# slot states
S_FREE, S_QUEUED, S_ACTIVE = 0, 1, 2

_KEY_RE = re.compile(r"hz([tai])(\d{6,})")

POLICY_CODES = {"native": 0, "edf": 1, "horizon": 2, "temporal_only": 3, "spatial_only": 4,
                "fixed_sm": 5, "horizon_work": 6, "mps": 7, "edf_mps": 8}


def request_class(request_id: str) -> str | None:
    """Request ids carry the client token hz{t|a|i}{seq}; t=text, a=audio, i=image."""
    m = _KEY_RE.search(request_id or "")
    if not m:
        return None
    return {"t": "text", "a": "audio", "i": "image"}[m.group(1)]


def request_key(request_id: str) -> int:
    m = _KEY_RE.search(request_id or "")
    token = m.group(0) if m else (request_id or "")
    return zlib.crc32(token.encode()) or 1


def board_path(gpu: int | str | None = None, tag: str | None = None) -> Path:
    explicit = os.environ.get("HORIZON_SHM")
    if explicit and gpu is None:
        return Path(explicit)
    return Path(f"/dev/shm/horizon_ctrl_gpu{gpu}_{tag}")


class ShmBoard:
    def __init__(self, path: Path | str | None = None, create: bool = False):
        self.path = Path(path) if path else board_path()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        size = HDR * 8 + MAX_SLOTS * 8 + MAX_SLOTS * 3 * 8
        if create:
            with open(self.path, "wb") as f:
                f.write(b"\0" * size)
            self.lock_path.touch()
        fd = os.open(self.path, os.O_RDWR)
        self._mm = mmap.mmap(fd, size)
        os.close(fd)
        self.h = np.frombuffer(self._mm, dtype=np.float64, count=HDR, offset=0)
        self.keys = np.frombuffer(self._mm, dtype=np.int64, count=MAX_SLOTS, offset=HDR * 8)
        self.slots = np.frombuffer(self._mm, dtype=np.float64, count=MAX_SLOTS * 3,
                                   offset=HDR * 8 + MAX_SLOTS * 8).reshape(MAX_SLOTS, 3)
        # slots[:, 0] = t_enter (wall), [:, 1] = state, [:, 2] = est_work
        if create:
            self.h[H_MAGIC] = MAGIC
        self._lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        self.params_path = self.path.with_name(self.path.name + ".params.json")

    # ---------------------------------------------------------------- locking
    @contextmanager
    def locked(self):
        fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)

    def _recount(self, now: float):
        st = self.slots[:, 1]
        used = st != S_FREE
        stale = used & (now - self.slots[:, 0] > SLOT_TTL_S)
        if stale.any():
            self.slots[stale] = 0
            self.keys[stale] = 0
            self.h[H_SWEPT] += int(stale.sum())
            st = self.slots[:, 1]
            used = st != S_FREE
        prev_active = self.h[H_ACTIVE]
        active = float((st == S_ACTIVE).sum())
        self.h[H_ACTIVE] = active
        self.h[H_INFLIGHT] = float(used.sum())
        self.h[H_INFLIGHT_WORK] = float(self.slots[used, 2].sum())
        if prev_active == 0 and active > 0:
            self.h[H_ACTIVE_PULSES] += 1
        self.h[H_LAST_UPDATE] = now

    def _find(self, key: int):
        idx = np.nonzero(self.keys == key)[0]
        return int(idx[0]) if len(idx) else None

    def _alloc(self, key: int, now: float, state: int, work: float):
        free = np.nonzero(self.slots[:, 1] == S_FREE)[0]
        if not len(free):
            return None
        i = int(free[0])
        self.keys[i] = key
        self.slots[i] = (now, state, work)
        return i

    # ------------------------------------------------------------ transitions
    def thinker_finished_long(self, request_id: str, est_work: float):
        """Called by the Thinker scheduler when a long-path request leaves stage 0."""
        key, now = request_key(request_id), time.time()
        with self.locked():
            i = self._find(key)
            if i is None:
                self._alloc(key, now, S_QUEUED, est_work)
            else:
                self.slots[i, 2] = est_work
            self.h[H_THINKER_FINISH_LONG] += 1
            self._recount(now)

    def downstream_enter(self, request_id: str, est_work: float = 0.0):
        key, now = request_key(request_id), time.time()
        with self.locked():
            i = self._find(key)
            if i is None:
                i = self._alloc(key, now, S_ACTIVE, est_work)
            else:
                self.slots[i, 1] = S_ACTIVE
            self.h[H_ENTER] += 1
            self._recount(now)

    def downstream_exit(self, request_id: str, final: bool, error: bool = False):
        key, now = request_key(request_id), time.time()
        with self.locked():
            i = self._find(key)
            if i is not None:
                if final or error:
                    self.keys[i] = 0
                    self.slots[i] = 0
                else:
                    self.slots[i, 1] = S_QUEUED
            self.h[H_EXIT] += 1
            if final and not error:
                self.h[H_FINAL_DONE] += 1
            if error:
                self.h[H_DOWNSTREAM_ERRORS] += 1
            self._recount(now)

    def abort_request(self, request_id: str):
        """Client abort seen by the orchestrator: release the request's slot whatever its state
        (a request aborted between stages would otherwise never reach a downstream exit hook)."""
        key, now = request_key(request_id), time.time()
        with self.locked():
            i = self._find(key)
            if i is not None:
                self.keys[i] = 0
                self.slots[i] = 0
                self.h[H_ABORTED] += 1
            self._recount(now)

    def sweep(self):
        with self.locked():
            self._recount(time.time())

    # ----------------------------------------------------------------- reads
    @property
    def active(self) -> int:
        return int(self.h[H_ACTIVE])

    @property
    def inflight(self) -> int:
        return int(self.h[H_INFLIGHT])

    @property
    def inflight_work(self) -> float:
        return float(self.h[H_INFLIGHT_WORK])

    def add(self, idx: int, value: float = 1.0):
        # single-writer counters (only one process writes each of these)
        self.h[idx] += value

    def snapshot(self) -> dict:
        return {
            "t": time.time(), "active": int(self.h[H_ACTIVE]), "inflight": int(self.h[H_INFLIGHT]),
            "inflight_work": float(self.h[H_INFLIGHT_WORK]), "thinker_sm": int(self.h[H_THINKER_SM]),
            "bw_ewma": round(float(self.h[H_BW_EWMA]), 2), "active_pulses": int(self.h[H_ACTIVE_PULSES]),
            "enter": int(self.h[H_ENTER]), "exit": int(self.h[H_EXIT]),
            "gc_switches": int(self.h[H_GC_SWITCHES]), "gc_limited_steps": int(self.h[H_GC_LIMITED_STEPS]),
            "thinker_steps": int(self.h[H_THINKER_STEPS]), "active_steps": int(self.h[H_ACTIVE_STEPS]),
            "hidden_total": int(self.h[H_HIDDEN_TOTAL]), "sched_steps": int(self.h[H_SCHED_STEPS]),
            "swept": int(self.h[H_SWEPT]), "thinker_finish_long": int(self.h[H_THINKER_FINISH_LONG]),
            "final_done": int(self.h[H_FINAL_DONE]), "nvml_samples": int(self.h[H_NVML_SAMPLES]),
            "downstream_errors": int(self.h[H_DOWNSTREAM_ERRORS]), "aborted": int(self.h[H_ABORTED]),
        }

    def reset_counters(self):
        """Zero the cumulative counters between runs (keeps live slots)."""
        with self.locked():
            for i in (H_ACTIVE_PULSES, H_ENTER, H_EXIT, H_GC_SWITCHES, H_GC_LIMITED_STEPS, H_THINKER_STEPS,
                      H_HIDDEN_TOTAL, H_SCHED_STEPS, H_SWEPT, H_THINKER_FINISH_LONG, H_FINAL_DONE,
                      H_NVML_SAMPLES, H_DOWNSTREAM_ERRORS, H_ACTIVE_STEPS, H_ABORTED):
                self.h[i] = 0

    def clear_slots(self):
        with self.locked():
            self.keys[:] = 0
            self.slots[:] = 0
            self._recount(time.time())

    # ---------------------------------------------------------- hot params
    def write_params(self, params: dict):
        tmp = self.params_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(params))
        os.replace(tmp, self.params_path)
        self.h[H_POLICY] = POLICY_CODES.get(params.get("policy", ""), -1)


class ParamWatcher:
    """Re-reads the board's params JSON when its mtime changes (checked at most every 0.2 s)."""

    def __init__(self, board: ShmBoard, defaults: dict):
        self.board = board
        self.params = dict(defaults)
        self._mtime = None
        self._next = 0.0
        self.version = 0

    def get(self) -> dict:
        now = time.monotonic()
        if now >= self._next:
            self._next = now + 0.2
            try:
                m = os.stat(self.board.params_path).st_mtime_ns
                if m != self._mtime:
                    self._mtime = m
                    self.params.update(json.loads(self.board.params_path.read_text()))
                    self.version += 1
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        return self.params
