"""Module C (part 1): pre-allocated CUDA Green Context SM ladder.

Each rung is a Green Context restricted to N SMs plus a non-blocking stream,
wrapped as torch.cuda.ExternalStream.  Switching rungs at runtime only swaps
the stream reference.  The top rung (`full`) is the ordinary current stream.
"""
from __future__ import annotations

import ctypes
import logging
import os

import torch

log = logging.getLogger(__name__)


def _lib():
    lib = ctypes.CDLL(os.environ["HORIZON_GREEN_LIBRARY"])
    lib.green_stream_create.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint)]
    lib.green_stream_create.restype = ctypes.c_int
    lib.green_query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
                                ctypes.POINTER(ctypes.c_uint)]
    lib.green_query.restype = ctypes.c_int
    return lib


def total_sms(ordinal: int) -> int:
    t, m, a = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    rc = _lib().green_query(ordinal, ctypes.byref(t), ctypes.byref(m), ctypes.byref(a))
    if rc:
        raise RuntimeError(f"green_query failed rc={rc}")
    return t.value


def default_ladder(total: int) -> list[int]:
    """Multiples of 8 between ~25% and ~85% of the device (132 SM -> 32..112)."""
    if total >= 128:
        return [32, 48, 64, 80, 96, 112]
    step = 8
    hi = (int(total * 0.85) // step) * step
    lo = max(step, (int(total * 0.25) // step) * step)
    rungs = list(range(lo, hi + 1, 16)) or [lo]
    return rungs


class GreenRung:
    def __init__(self, device: torch.device, sms: int):
        native_stream, actual = ctypes.c_void_p(), ctypes.c_uint()
        self.context = ctypes.c_void_p()
        rc = _lib().green_stream_create(device.index, sms, ctypes.byref(self.context),
                                        ctypes.byref(native_stream), ctypes.byref(actual))
        if rc or actual.value != sms:
            raise RuntimeError(f"Green Context failed rc={rc} requested={sms} actual={actual.value}")
        self.sms = actual.value
        self.stream = torch.cuda.ExternalStream(native_stream.value, device=device)


class GreenContextLadder:
    def __init__(self, device: torch.device, rungs: list[int] | None = None):
        self.device = device
        self.total = total_sms(device.index)
        rungs = sorted(set(rungs or default_ladder(self.total)))
        bad = [r for r in rungs if r % 8 or r >= self.total]
        if bad:
            raise ValueError(f"ladder rungs must be multiples of 8 below {self.total}: {bad}")
        self.rungs = [GreenRung(device, r) for r in rungs]
        self.levels = [r.sms for r in self.rungs] + [self.total]   # last = full device
        log.warning("GreenContextLadder: total=%d SM, rungs=%s", self.total, self.levels)

    def stream_for(self, level_index: int):
        """None means: run on the ordinary (full-device) current stream."""
        if level_index >= len(self.rungs):
            return None
        return self.rungs[level_index].stream

    def index_of(self, sms: int) -> int:
        best = min(range(len(self.levels)), key=lambda i: abs(self.levels[i] - sms))
        return best
