"""Module C (part 2): Thinker worker with bandwidth-guided SM throttling.

* downstream_active_count == 0 (read from /dev/shm)  -> Thinker runs on the full device.
* downstream active, spatial == "feedback": PyNVML memory activity drives an EWMA
  B(t) = a*u(t) + (1-a)*B(t-1); B > b_high steps the Thinker down one rung,
  B < b_low steps it up one rung (dwell time between moves).
* downstream active, spatial == "fixed": fixed rung (Fixed-SM ablation).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import torch

from vllm_omni.worker.gpu_ar_worker import GPUARWorker

from horizon.green import GreenContextLadder
from horizon.horizon_shm import (H_ACTIVE_STEPS, H_BW_EWMA, H_GC_LIMITED_STEPS, H_GC_SWITCHES,
                                 H_NVML_SAMPLES, H_THINKER_SM, H_THINKER_STEPS, ParamWatcher, ShmBoard)

log = logging.getLogger(__name__)

SPATIAL_DEFAULTS = {"spatial": "off", "fixed_sm": 64, "ewma_alpha": 0.3, "b_high": 60.0, "b_low": 35.0,
                    "sample_ms": 100.0, "dwell_ms": 200.0, "min_sm": 32, "log_dir": None}


class HorizonThinkerWorker(GPUARWorker):
    def init_device(self):
        super().init_device()
        rungs = [int(x) for x in os.environ.get("HORIZON_SM_LADDER", "").split(",") if x]
        self._ladder = GreenContextLadder(self.device, rungs or None)
        self._board = ShmBoard(os.environ["HORIZON_SHM"])
        self._watch = ParamWatcher(self._board, SPATIAL_DEFAULTS)
        self._level = len(self._ladder.levels) - 1      # full
        self._board.h[H_THINKER_SM] = self._ladder.total
        self._ewma = None
        self._next_sample = 0.0
        self._last_move = 0.0
        self._was_active = False
        self._log_dir = None
        self._log = None
        self._pending_stream = None
        import pynvml
        pynvml.nvmlInit()
        self._nvml = pynvml
        self._nvml_dev = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ["HORIZON_GPU_INDEX"]))
        proof = os.environ.get("HORIZON_SPATIAL_PROOF")
        if proof:
            Path(proof).write_text(json.dumps({"ladder": self._ladder.levels, "total": self._ladder.total}) + "\n")

    # ------------------------------------------------------------------
    def _logf(self, p):
        d = p.get("log_dir")
        if d != self._log_dir:
            if self._log:
                self._log.close()
            self._log_dir, self._log = d, None
            if d:
                Path(d).mkdir(parents=True, exist_ok=True)
                self._log = open(Path(d) / "shm_and_sm.jsonl", "a", buffering=1 << 16)
        return self._log

    def _emit(self, p, rec):
        f = self._logf(p)
        if f:
            f.write(json.dumps(rec) + "\n")

    def _decide(self):
        p = self._watch.get()
        mode = p.get("spatial", "off")
        b = self._board
        active = b.active
        now = time.monotonic()
        full = len(self._ladder.levels) - 1
        prev = self._level
        reason = None
        if mode == "off" or active == 0:
            target = full
            if prev != full:
                reason = "idle" if active == 0 else "off"
        elif mode == "fixed":
            target = self._ladder.index_of(int(p["fixed_sm"]))
            reason = "fixed"
        else:
            target = prev
            if not self._was_active:
                self._last_move = now  # downstream just became active: start from current level
            if now >= self._next_sample:
                self._next_sample = now + float(p["sample_ms"]) / 1000.0
                u = self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_dev).memory
                a = float(p["ewma_alpha"])
                self._ewma = u if self._ewma is None else a * u + (1 - a) * self._ewma
                b.h[H_BW_EWMA] = self._ewma
                b.add(H_NVML_SAMPLES)
                self._emit(p, {"t": round(time.time(), 4), "kind": "nvml", "u_mem": u,
                               "ewma": round(self._ewma, 2), "active": active, "inflight": b.inflight,
                               "sm": self._ladder.levels[prev]})
                if now - self._last_move >= float(p["dwell_ms"]) / 1000.0:
                    min_idx = self._ladder.index_of(int(p["min_sm"]))
                    if self._ewma > float(p["b_high"]) and prev > min_idx:
                        target, reason = prev - 1, "down"
                    elif self._ewma < float(p["b_low"]) and prev < full:
                        target, reason = prev + 1, "up"
        self._was_active = active > 0
        if target != prev:
            self._level = target
            self._last_move = now
            b.add(H_GC_SWITCHES)
            b.h[H_THINKER_SM] = self._ladder.levels[target]
            self._emit(p, {"t": round(time.time(), 4), "kind": "switch", "from": self._ladder.levels[prev],
                           "to": self._ladder.levels[target], "reason": reason, "active": active,
                           "ewma": None if self._ewma is None else round(self._ewma, 2)})
        b.add(H_THINKER_STEPS)
        if active:
            b.add(H_ACTIVE_STEPS)
        return self._ladder.stream_for(self._level)

    def _run(self, fn, *args, **kwargs):
        t0 = time.perf_counter_ns()
        stream = self._decide()
        if stream is None:
            return fn(*args, **kwargs)
        self._board.add(H_GC_LIMITED_STEPS)
        primary = torch.cuda.current_stream(self.device)
        stream.wait_stream(primary)
        dt = time.perf_counter_ns() - t0
        if self._log and self._board.h[H_GC_LIMITED_STEPS] % 500 == 1:
            self._emit(self._watch.params, {"t": round(time.time(), 4), "kind": "switch_overhead_us",
                                            "us": round(dt / 1000, 2)})
        try:
            with torch.cuda.stream(stream):
                return fn(*args, **kwargs)
        finally:
            primary.wait_stream(stream)

    def execute_model(self, scheduler_output, *args, **kwargs):
        if not getattr(scheduler_output, "total_num_scheduled_tokens", 0):
            return super().execute_model(scheduler_output, *args, **kwargs)
        self._step_stream_pending = True
        return self._run(super().execute_model, scheduler_output, *args, **kwargs)

    def sample_tokens(self, *args, **kwargs):
        # sampling of the same step runs on the rung chosen for execute_model
        stream = self._ladder.stream_for(self._level)
        if stream is None:
            return super().sample_tokens(*args, **kwargs)
        primary = torch.cuda.current_stream(self.device)
        stream.wait_stream(primary)
        try:
            with torch.cuda.stream(stream):
                return super().sample_tokens(*args, **kwargs)
        finally:
            primary.wait_stream(stream)
