"""H100 isolation microbenchmark: does throttling the Thinker's SMs relieve a co-located
bandwidth-bound downstream stage?

* thinker proxy: decode-like GEMM [B x K] @ [K x N] in bf16 (weight streaming, HBM-bound)
  launched on a Green Context rung of `sms` SMs (or the full device).
* downstream proxy: elementwise y = a*x + y over 1 GiB (pure HBM streaming), full device.

Modes
  proc      two separate processes, no MPS (default time-sliced sharing)
  mps       two separate processes attached to a per-GPU MPS daemon
  thread    one process, two streams (truly concurrent kernels)
  alone     downstream alone (baseline) / thinker alone per rung

usage: python -m horizon.microbench --gpu 0 --out x.json --modes alone,proc,thread[,mps]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def _thinker_step(torch, w, x):
    return x @ w


def run_role(role, sms, seconds, start_at, out):
    import torch
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    res = {}
    stream = None
    if role == "think" and sms and sms > 0:
        from horizon.green import GreenRung
        stream = GreenRung(dev, sms).stream
    if role == "think":
        w = torch.randn(3584, 18944, device=dev, dtype=torch.bfloat16)
        x = torch.randn(16, 3584, device=dev, dtype=torch.bfloat16)
        fn = lambda: x @ w  # noqa: E731
        bytes_per = w.numel() * 2
    elif os.environ.get("HZ_DOWN_KIND", "stream") == "gemv":
        # talker-like decode step: 24 small GEMVs (partial SM occupancy)
        ws = [torch.randn(1536, 8960, device=dev, dtype=torch.bfloat16) for _ in range(4)]
        xd = torch.randn(4, 1536, device=dev, dtype=torch.bfloat16)

        def fn():
            for i in range(24):
                xd @ ws[i % 4]
        bytes_per = 24 * 1536 * 8960 * 2
    else:
        n = (1 << 30) // 4
        a = torch.randn(n, device=dev)
        y = torch.randn(n, device=dev)
        fn = lambda: y.add_(a, alpha=0.5)  # noqa: E731
        bytes_per = n * 4 * 3
    s = stream or torch.cuda.Stream(dev)
    with torch.cuda.stream(s):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        while time.time() < start_at:
            time.sleep(0.001)
        iters, t0 = 0, time.time()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(s)
        while time.time() - t0 < seconds:
            for _ in range(10):
                fn()
            iters += 10
            s.synchronize()
        ev1.record(s)
        ev1.synchronize()
        ms = ev0.elapsed_time(ev1)
    res.update(role=role, sms=sms, iters=iters, ms_per_iter=ms / iters, gbps=bytes_per * iters / (ms / 1e3) / 1e9)
    Path(out).write_text(json.dumps(res))
    return res


def thread_mode(sms, seconds):
    import torch
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    from horizon.green import GreenRung
    results = {}
    start_at = time.time() + 3.0

    def worker(role):
        import tempfile
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".json").name
        results[role] = run_role(role, sms if role == "think" else 0, seconds, start_at, f)

    th = [threading.Thread(target=worker, args=(r,)) for r in ("think", "down")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return results


def nvml_sampler(gpu, stop, samples):
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    while not stop.is_set():
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        samples.append((u.gpu, u.memory))
        time.sleep(0.1)


def driver(a):
    ladder = [int(x) for x in a.ladder.split(",")]
    results = []
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    me = [sys.executable, "-m", "horizon.microbench"]
    tmp = Path(a.out).with_suffix(".d")
    tmp.mkdir(parents=True, exist_ok=True)

    def procs(pairs, extra_env=None):
        start_at = time.time() + 8.0
        ps, files = [], []
        for role, sms in pairs:
            f = tmp / f"{role}_{sms}_{time.time_ns()}.json"
            e = env | (extra_env or {})
            ps.append(subprocess.Popen(me + ["--role", role, "--sms", str(sms), "--seconds", str(a.seconds),
                                             "--start-at", str(start_at), "--result", str(f)], env=e))
            files.append(f)
        stop, samples = threading.Event(), []
        th = threading.Thread(target=nvml_sampler, args=(a.gpu, stop, samples))
        th.start()
        for p in ps:
            p.wait()
        stop.set()
        th.join()
        out = [json.loads(f.read_text()) if f.exists() else None for f in files]
        mem = [m for _, m in samples[20:-5]] or [0]
        return out, sum(mem) / len(mem)

    modes = a.modes.split(",")
    if "alone" in modes:
        r, mem = procs([("down", 0)])
        results.append({"mode": "alone", "down": r[0], "mem_util": mem})
        for n in ladder:
            r, mem = procs([("think", n)])
            results.append({"mode": "alone", "think": r[0], "mem_util": mem})
            print(json.dumps(results[-1]), flush=True)
    for mode in [m for m in modes if m in ("proc", "mps")]:
        extra = {}
        if mode == "mps":
            from horizon.server import mps_env, start_mps, stop_mps, mps_clients
            start_mps(a.gpu, compat=True)
            extra = mps_env(a.gpu)
        try:
            for n in ladder:
                r, mem = procs([("think", n), ("down", 0)], extra)
                results.append({"mode": mode, "think": r[0], "down": r[1], "mem_util": mem})
                print(json.dumps(results[-1]), flush=True)
        finally:
            if mode == "mps":
                stop_mps(a.gpu, compat=True)
    if "thread" in modes:
        for n in ladder:
            f = tmp / f"thread_{n}.json"
            subprocess.run(me + ["--thread-sms", str(n), "--seconds", str(a.seconds), "--result", str(f)],
                           env=env, check=False)
            r = json.loads(f.read_text()) if f.exists() else {}
            results.append({"mode": "thread", "think": r.get("think"), "down": r.get("down")})
            print(json.dumps(results[-1]), flush=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="microbench.json")
    ap.add_argument("--modes", default="alone,proc,thread")
    ap.add_argument("--ladder", default="32,48,64,80,96,112,0")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--role")
    ap.add_argument("--sms", type=int, default=0)
    ap.add_argument("--start-at", type=float, default=0)
    ap.add_argument("--result")
    ap.add_argument("--thread-sms", type=int)
    a = ap.parse_args()
    if a.role:
        run_role(a.role, a.sms, a.seconds, a.start_at, a.result)
    elif a.thread_sms is not None:
        r = thread_mode(a.thread_sms, a.seconds)
        Path(a.result).write_text(json.dumps(r))
    else:
        driver(a)
