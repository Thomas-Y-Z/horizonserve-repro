"""Module D (part 2): per-GPU experiment worker + node launcher.

  python -m horizon.orchestrate traces --plan plan.json         # pre-generate shared traces
  python -m horizon.orchestrate worker --plan plan.json --gpu i # run that GPU's queue

Plan JSON:
{"name": "...", "results": "<root>/results_h100",
 "gpus": {"0": {"model": "qwen", "mps": false, "points": [
     {"policy": "native", "rate": 2.0, "ratio": 0.35, "seed": 1, "duration": 600, "mm": 0.0}, ...]}}}

Policy -> (scheduler policy, spatial mode, needs MPS)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from horizon.client import LONG, sha256_file, write_trace, make_trace
from horizon.horizon_shm import ShmBoard

POLICIES = {
    "native": ("native", "off"), "edf": ("edf", "off"),
    "mps": ("native", "off"), "edf_mps": ("edf", "off"),
    "horizon": ("horizon", "feedback"), "temporal_only": ("horizon", "off"),
    "spatial_only": ("native", "feedback"), "fixed_sm": ("horizon", "fixed"),
    "horizon_work": ("horizon_work", "feedback"),
    "horizon_mps": ("horizon", "feedback"),
    "fixed_only": ("native", "fixed"),
}
MPS_POLICIES = {"mps", "edf_mps", "horizon_mps"}
V = Path(os.environ.get("V", "/path/to/horizonserve/v2"))
POOLS = V / "data/pools"
SERVER_LOG_FAILURES = ("Timeout waiting for KV cache", "Unexpected error pre-processing", "Missing connector payload",
                       "Failed on request")
TIMEOUTS = {"qwen": {"text": 60, "audio": 120}, "bagel": {"text": 60, "image": 180}}


def _wl(pt):
    return f"_wl{pt['wl']}" if pt.get("wl") else ""


def trace_name(model, pt):
    return f"r{pt['rate']}_p{pt['ratio']}_s{pt['seed']}_d{pt['duration']}_mm{pt.get('mm', 0.0)}" + _wl(pt)


def run_id(pt):
    tag = pt.get("tag", "") + (f"closed{pt['closed']}" if pt.get("closed") else "")
    return f"{pt['policy']}{('-' + tag) if tag else ''}_r{pt['rate']}_p{pt['ratio']}_s{pt['seed']}_d{pt['duration']}" \
           f"_mm{pt.get('mm', 0.0)}" + _wl(pt)


def load_calib(model, wl=None):
    p = V / (f"calib/{model}_{wl}.json" if wl else f"calib/{model}.json")
    return json.loads(p.read_text()) if p.exists() else {}


def ensure_trace(results: Path, model, pt):
    tdir = results / "traces" / model
    tdir.mkdir(parents=True, exist_ok=True)
    path = tdir / (trace_name(model, pt) + ".jsonl")
    if not path.exists():
        cal = load_calib(model, pt.get("wl"))
        tr = make_trace(model, pt["rate"], pt["ratio"], pt["duration"], pt["seed"], POOLS, mm_frac=pt.get("mm", 0.0),
                        image_sizes=tuple(cal.get("image_sizes", [512])), max_tokens=cal.get("max_tokens", 128),
                        image_steps=cal.get("image_steps", 25), workload=pt.get("wl"))
        tmp = path.with_suffix(".tmp")
        write_trace(tr, tmp)
        os.replace(tmp, path)
    return path, sha256_file(path)


def cmd_traces(plan):
    results = Path(plan["results"])
    idx = {}
    for g, spec in plan["gpus"].items():
        for pt in spec["points"]:
            p, sha = ensure_trace(results, spec["model"], pt)
            idx[str(p.relative_to(results))] = sha
    (results / "traces" / f"index_{plan['name']}.json").write_text(json.dumps(idx, indent=1))
    print(f"{len(idx)} traces")


# ---------------------------------------------------------------- audits
def gpu_apps(gpu):
    try:
        out = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,process_name,used_memory",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if parts and parts[0].isdigit():
            rows.append({"pid": int(parts[0]), "name": parts[1], "mem_mib": parts[2]})
    return rows


class Sampler(threading.Thread):
    def __init__(self, srv, board, out: Path, mps: bool, period=1.0):
        super().__init__(daemon=True)
        self.srv, self.board, self.out, self.mps, self.period = srv, board, out, mps, period
        self.stop_ev = threading.Event()
        self.apps, self.mps_obs = [], []
        self.swept, self.swept_bytes = 0, 0

    def sweep_text_kv(self, min_age=3.0):
        """BAGEL's Thinker pushes its KV cache to /dev/shm for *every* request, but the DiT stage only
        consumes it for image requests.  Text-path files are never read or freed; with image inputs
        they are ~280 MB each and exhaust the job's memory within minutes (all Thinker workers were
        OOM-killed at once).  Remove text-path (hzt) KV files a few seconds after they are written."""
        now = time.time()
        for p in Path("/dev/shm").glob("*omni_0_to_1_kv_cache_chatcmpl-hzt*"):
            try:
                st = p.stat()
                if now - st.st_mtime >= min_age:
                    p.unlink()
                    self.swept += 1
                    self.swept_bytes += st.st_size
            except FileNotFoundError:
                pass
            except Exception:  # noqa: BLE001
                pass

    def run(self):
        from horizon.server import mps_clients
        n = 0
        with open(self.out, "a") as f:
            while not self.stop_ev.is_set():
                if self.srv.model == "bagel":
                    self.sweep_text_kv()
                snap = self.board.snapshot()
                snap["kind"] = "board"
                snap["text_kv_swept"], snap["text_kv_swept_mb"] = self.swept, round(self.swept_bytes / 2 ** 20, 1)
                f.write(json.dumps(snap) + "\n")
                if n % 20 == 0:
                    own = set(self.srv.pids())
                    apps = gpu_apps(self.srv.gpu)
                    srv_pids, clients = ([], [])
                    if self.mps:
                        try:
                            srv_pids, clients = mps_clients(self.srv.gpu, self.srv.compat)
                        except Exception:  # noqa: BLE001
                            pass
                        self.mps_obs.append({"t": time.time(), "servers": srv_pids, "clients": clients,
                                             "own_clients": sorted(set(clients) & own)})
                    foreign = [a for a in apps if isinstance(a, dict) and a["pid"] not in own
                               and a["pid"] not in srv_pids] if isinstance(apps, list) else []
                    self.apps.append({"t": time.time(), "apps": apps, "foreign": foreign})
                n += 1
                self.stop_ev.wait(self.period)


def wait_idle(board, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        board.sweep()
        if board.inflight == 0 and board.active == 0:
            return True
        time.sleep(1)
    return False


def summarize_run(out: Path, model, slos, trace_sha, extra):
    from horizon.client import summarize
    reqs = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines() if x.strip()]
    long_cls = LONG[model]
    s = {"classes": summarize(reqs, slos, ["text", long_cls]), "trace_sha256": trace_sha, **extra}
    # thinker TPOT / queueing from server-side records
    tr = out / "thinker_requests.jsonl"
    if tr.exists():
        rows = [json.loads(x) for x in tr.read_text().splitlines() if x.strip()]
        for c in ("text", long_cls):
            tp = sorted(r["tpot_ms"] for r in rows if r.get("cls") == c and r.get("tpot_ms"))
            qw = sorted(r["first_sched"] - r["arrival"] for r in rows if r.get("cls") == c and r.get("first_sched"))
            s["classes"][c]["thinker_tpot_ms_p50"] = tp[len(tp) // 2] if tp else None
            s["classes"][c]["thinker_tpot_ms_mean"] = sum(tp) / len(tp) if tp else None
            s["classes"][c]["thinker_queue_s_p50"] = qw[len(qw) // 2] if qw else None
            s["classes"][c]["thinker_queue_s_p95"] = qw[min(len(qw) - 1, int(0.95 * len(qw)))] if qw else None
        alltp = sorted(r["tpot_ms"] for r in rows if r.get("tpot_ms"))
        s["thinker_tpot_ms_p50"] = alltp[len(alltp) // 2] if alltp else None
        s["thinker_records"] = len(rows)
    st = out / "sched_stats.json"
    if st.exists():
        s["sched_stats"] = json.loads(st.read_text())
    paths = [s["classes"][c] for c in ("text", long_cls)]
    n_arr = sum(v["arrived"] for v in paths)
    n_acc = sum(v["ok"] + v["timeouts"] + v["errors"] for v in paths)
    s["audit"]["complete"] = n_arr == n_acc == extra["trace_len"]
    n_err = sum(v["errors"] for v in paths)
    s["audit"]["error_count"] = n_err
    s["audit"]["no_errors"] = n_err == 0
    s["audit"]["pass"] = all(v for k, v in s["audit"].items() if k != "pass" and isinstance(v, bool))
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def claim(results: Path, model, pt):
    """Atomic per-point claim so several nodes can drain the same queues without duplicates."""
    import socket
    cdir = results / "claims" / model
    cdir.mkdir(parents=True, exist_ok=True)
    c = cdir / (run_id(pt) + ".claim")
    me = f"{socket.gethostname()} {os.getpid()} {time.time()}"
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
            os.write(fd, me.encode())
            os.close(fd)
            return c
        except FileExistsError:
            try:
                age = time.time() - c.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < pt["duration"] + 1200:
                return None
            c.unlink(missing_ok=True)  # stale claim (crashed node)
    return None


def run_point(srv, board, model, pt, results: Path, nonce):
    out = results / "raw" / model / run_id(pt)
    done = out / "summary.json"
    if done.exists():
        try:
            if json.loads(done.read_text())["audit"].get("pass"):
                return "skip"
        except Exception:  # noqa: BLE001
            pass
    c = claim(results, model, pt)
    if c is None:
        return "claimed-elsewhere"
    try:
        if done.exists():
            try:
                if json.loads(done.read_text())["audit"].get("pass"):
                    return "skip"
            except Exception:  # noqa: BLE001
                pass
        if out.exists():
            os.replace(out, out.with_name(out.name + f".failed{int(time.time())}"))
        st = _run_point(srv, board, model, pt, results, nonce, out)
        if st != "ok":
            c.unlink(missing_ok=True)   # allow a retry
        return st
    except BaseException:
        c.unlink(missing_ok=True)
        raise


def _run_point(srv, board, model, pt, results: Path, nonce, out: Path):
    import socket
    cal = load_calib(model, pt.get("wl"))
    sched_policy, spatial = POLICIES[pt["policy"]]
    out.mkdir(parents=True, exist_ok=True)
    trace_path, sha = ensure_trace(results, model, pt)
    (out / "trace.jsonl").write_bytes(trace_path.read_bytes())
    trace_len = sum(1 for _ in trace_path.open())
    if pt.get("closed"):
        cls_counts = {}
        for line in trace_path.open():
            it = json.loads(line)
            c = f"{it['class']}:{it['in']}" if it.get("in") else it["class"]
            cls_counts[c] = cls_counts.get(c, 0) + 1
        trace_len = sum(min(v, pt["closed"]) for v in cls_counts.values())
    slos = cal.get("slo", {"text": 1.0, LONG[model]: 20.0})
    params = {"policy": sched_policy, "spatial": spatial, "log_dir": str(out), "slo": slos,
              "est": cal.get("est", {}), "slack_guard": cal.get("slack_guard", 0.5), "slack_guard_frac": cal.get("slack_guard_frac"),
              "long_cap": cal.get("long_cap", 4), "work_budget": cal.get("work_budget", 2000.0),
              "work_default": cal.get("work_default", 300.0), "ring": cal.get("ring", ["short", "short", "long"]),
              "fixed_sm": cal.get("fixed_sm", 64), "ewma_alpha": cal.get("ewma_alpha", 0.3),
              "b_high": cal.get("b_high", 60.0), "b_low": cal.get("b_low", 35.0),
              "sample_ms": cal.get("sample_ms", 100.0), "dwell_ms": cal.get("dwell_ms", 200.0),
              "min_sm": cal.get("min_sm", 32)}
    params.update(pt.get("params", {}))
    start_clean = wait_idle(board, timeout=420)
    board.clear_slots()
    board.reset_counters()
    board.write_params(params)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (out / "stage_config.yaml").write_bytes(srv.cfg_path.read_bytes())
    time.sleep(1.5)  # let scheduler/worker pick up params (0.2 s poll)
    log_off = srv.log_path.stat().st_size if srv.log_path.exists() else 0
    sampler = Sampler(srv, board, out / "shm_and_sm.jsonl", srv.mps)
    sampler.start()
    t_start = time.time()
    cmd = [sys.executable, "-m", "horizon.client", "--url", srv.url, "--model", model, "--trace", str(trace_path),
           "--pools", str(POOLS), "--out", str(out / "requests.jsonl"), "--nonce", str(nonce),
           "--slo", json.dumps(slos), "--timeout", json.dumps(TIMEOUTS[model])]
    if pt.get("closed"):
        cmd += ["--closed", str(pt["closed"])]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / "client.log").write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
    drained = wait_idle(board, timeout=120)
    time.sleep(2.0)
    sampler.stop_ev.set()
    sampler.join()
    snap = board.snapshot()
    (out / "board_final.json").write_text(json.dumps(snap, indent=1))
    # requests that the API reports as 200 but that failed inside a stage (e.g. the DiT gives up waiting
    # for the Thinker KV after 30 s and generates unconditioned) only show up in the server log
    bad = {}
    try:
        with open(srv.log_path, "rb") as f:
            f.seek(log_off)
            text = f.read().decode(errors="replace")
        for pat in SERVER_LOG_FAILURES:
            bad[pat] = text.count(pat)
    except Exception as exc:  # noqa: BLE001
        bad["read_error"] = str(exc)
    foreign = [a for obs in sampler.apps for a in obs.get("foreign", [])]
    audit = {"client_rc0": r.returncode == 0, "exclusive": not foreign, "start_clean": start_clean,
             "drained_info": drained, "server_alive": srv.proc.poll() is None,
             "server_log_clean": not any(v for k, v in bad.items() if k != "read_error"),
             "server_log_failures": bad}
    if srv.mps:
        own_counts = [len(o["own_clients"]) for o in sampler.mps_obs]
        need = 3 if model == "qwen" else 2
        audit["mps_attached"] = bool(own_counts) and max(own_counts) >= need
    if spatial == "feedback" or spatial == "fixed":
        audit["gc_limited_steps_nonzero"] = snap["gc_limited_steps"] > 0
        audit["shm_pulses_nonzero"] = snap["active_pulses"] > 0
        if spatial == "feedback":
            audit["nvml_samples_nonzero"] = snap["nvml_samples"] > 0
    if sched_policy in ("horizon", "horizon_work"):
        audit["sched_log"] = (out / "sched_stats.json").exists()
    audit["text_kv_swept"] = sampler.swept
    gpu_audit = {"apps": sampler.apps, "mps": sampler.mps_obs, "server_pids": srv.pids(), "foreign": foreign}
    (out / "gpu_audit.json").write_text(json.dumps(gpu_audit, indent=1))
    extra = {"run_id": run_id(pt), "model": model, "gpu": srv.gpu, "host": socket.gethostname(),
             "point": pt, "audit": audit,
             "t_start": t_start, "t_end": time.time(), "trace_len": trace_len, "board": snap,
             "mps": srv.mps, "nonce": nonce}
    s = summarize_run(out, model, slos, sha, extra)
    return "ok" if s["audit"]["pass"] else "fail"


def engine_dead(results: Path, model, pt) -> bool:
    """A stage engine can die while the API process stays up; then every later request fails."""
    try:
        s = json.loads((results / "raw" / model / run_id(pt) / "summary.json").read_text())
        arrived = sum(s["classes"][c]["arrived"] for c in ("text", LONG[model]))
        return s["audit"].get("error_count", 0) > 0.2 * max(arrived, 1)
    except Exception:  # noqa: BLE001
        return False


def cmd_worker(plan, gpu, deadline):
    from horizon.server import Server
    spec = plan["gpus"][str(gpu)]
    model, mps = spec["model"], bool(spec.get("mps"))
    results = Path(plan["results"])
    logp = results / "logs" / f"worker_gpu{gpu}_{plan['name']}.log"
    logp.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        with logp.open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    srv_dir = results / "servers" / f"gpu{gpu}_{plan['name']}_{int(time.time())}"
    green = not mps or spec.get("mps_compat", False)
    srv = Server(model, gpu, f"{plan['name']}", srv_dir, green=green, mps=mps,
                 compat=(not mps) or spec.get("mps_compat", False), cfg_kwargs=spec.get("cfg", {}))
    restarts = 0
    try:
        log(f"start server model={model} mps={mps} green={green}")
        dt = srv.start()
        log(f"server ready in {dt:.0f}s pids={srv.pids()}")
        for k, pt in enumerate(spec["points"]):
            if time.time() > deadline - pt["duration"] - 180:
                log(f"deadline: skip {run_id(pt)}")
                continue
            nonce = (int(time.time()) + k) % 10000
            try:
                st = run_point(srv, srv.board, model, pt, results, nonce)
                log(f"{run_id(pt)} -> {st}")
            except Exception:  # noqa: BLE001
                log(f"{run_id(pt)} EXC {traceback.format_exc()}")
                st = "fail"
            if srv.proc.poll() is not None or (st == "fail" and (not srv.healthy() or engine_dead(results, model, pt))):
                if restarts >= 2:
                    log("too many restarts; abort worker")
                    break
                restarts += 1
                log("restarting server")
                srv.stop()
                srv = Server(model, gpu, f"{plan['name']}", srv_dir.with_name(srv_dir.name + f"_r{restarts}"),
                             green=green, mps=mps, compat=(not mps) or spec.get("mps_compat", False),
                             cfg_kwargs=spec.get("cfg", {}))
                srv.start()
    finally:
        srv.stop()
        log("worker done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["traces", "worker"])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text())
    if a.cmd == "traces":
        cmd_traces(plan)
    else:
        cmd_worker(plan, a.gpu, a.deadline)
