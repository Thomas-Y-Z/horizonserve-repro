"""Launch / stop one vLLM-Omni server bound to one GPU, with per-GPU isolation.

Isolation per GPU i: CUDA_VISIBLE_DEVICES, port 18590+i, /dev/shm board,
MPS pipe/log dirs, TMPDIR.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import time
from pathlib import Path

V = Path(os.environ.get("V", "/path/to/horizonserve/v2"))
CODE = Path(os.environ.get("CODE", V / "code"))
RT = Path(os.environ.get("RT", "/path/to/horizonserve/run/.runtime"))
COMPAT = os.environ.get("COMPAT", "/path/to/horizonserve/compat/12-8/usr/local/cuda-12.8/compat")
PY = str(RT / "venv/bin/python")
MPS_CONTROL = "/usr/bin/nvidia-cuda-mps-control"
MODELS = {"qwen": os.environ.get("QWEN_MODEL", str(RT / "model")),
          "bagel": os.environ.get("BAGEL_MODEL", str(V / "models/BAGEL-7B-MoT"))}
SERVED = {"qwen": "qwen", "bagel": "bagel"}


def port_of(gpu):
    return 18590 + gpu


def gpu_uuid(gpu):
    out = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                                  text=True, timeout=20)
    return out.strip()


def mps_dirs(gpu):
    base = Path(f"/tmp/hzmps{gpu}")
    return base / "pipe", base / "log"


def mps_env(gpu):
    pipe, logd = mps_dirs(gpu)
    return {"CUDA_MPS_PIPE_DIRECTORY": str(pipe), "CUDA_MPS_LOG_DIRECTORY": str(logd)}


def mps_command(gpu, cmd, compat=False):
    env = os.environ | mps_env(gpu)
    if compat:
        env["LD_LIBRARY_PATH"] = COMPAT + ":" + env.get("LD_LIBRARY_PATH", "")
    r = subprocess.run([MPS_CONTROL], input=cmd + "\n", env=env, text=True, capture_output=True, timeout=30)
    return r.stdout.strip()


def start_mps(gpu, compat=False):
    pipe, logd = mps_dirs(gpu)
    pipe.mkdir(parents=True, exist_ok=True)
    logd.mkdir(parents=True, exist_ok=True)
    env = os.environ | mps_env(gpu) | {"CUDA_VISIBLE_DEVICES": gpu_uuid(gpu)}
    if compat:
        env["LD_LIBRARY_PATH"] = COMPAT + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([MPS_CONTROL, "-d"], env=env, check=True, timeout=30)
    time.sleep(1.0)


def stop_mps(gpu, compat=False):
    try:
        mps_command(gpu, "quit", compat)
    except Exception:  # noqa: BLE001
        pass


def mps_clients(gpu, compat=False):
    servers = [s for s in mps_command(gpu, "get_server_list", compat).split() if s.isdigit()]
    clients = []
    for s in servers:
        clients += [c for c in mps_command(gpu, f"get_client_list {s}", compat).split() if c.isdigit()]
    return [int(s) for s in servers], [int(c) for c in clients]


class Server:
    def __init__(self, model, gpu, tag, outdir: Path, green=True, mps=False, compat=True,
                 extra_env=None, cfg_kwargs=None):
        self.model, self.gpu, self.tag, self.outdir = model, gpu, tag, Path(outdir)
        self.green, self.mps, self.compat = green, mps, compat
        self.port = port_of(gpu)
        self.url = f"http://127.0.0.1:{self.port}"
        self.shm = f"/dev/shm/horizon_ctrl_gpu{gpu}_{tag}"
        self.proc = None
        self.extra_env = extra_env or {}
        self.cfg_kwargs = cfg_kwargs or {}
        self.uuid = None

    def env(self):
        tmp = V / f"tmp/gpu{self.gpu}"
        tmp.mkdir(parents=True, exist_ok=True)
        e = dict(os.environ)
        e.update({
            "CUDA_VISIBLE_DEVICES": str(self.gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HORIZON_GPU_INDEX": str(self.gpu), "HORIZON_SHM": self.shm, "HORIZON_CODE": str(CODE),
            "HORIZON_GREEN_LIBRARY": str(V / "build/green_ladder.so"),
            "HORIZON_SPATIAL_PROOF": str(self.outdir / "spatial_proof.json"),
            "PYTHONPATH": f"{CODE}:{CODE}/horizon_site",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "2", "TMPDIR": str(tmp), "VLLM_CACHE_ROOT": str(tmp / "vllmcache"),
            "TRITON_CACHE_DIR": str(tmp / "triton"), "TORCHINDUCTOR_CACHE_DIR": str(tmp / "inductor"),
            "HORIZON_FINAL_STAGES": "code2wav" if self.model == "qwen" else "dit",
            "HORIZON_DOWNSTREAM_STAGES": "talker,code2wav" if self.model == "qwen" else "dit",
        })
        e.update(mps_env(self.gpu))
        if self.compat:
            e["LD_LIBRARY_PATH"] = COMPAT + ":" + e.get("LD_LIBRARY_PATH", "")
        if self.mps:
            self.uuid = self.uuid or gpu_uuid(self.gpu)
            e["CUDA_VISIBLE_DEVICES"] = self.uuid
            e["HORIZON_MPS_PYTHON_UUID"] = self.uuid
        e.update(self.extra_env)
        return e

    def start(self, timeout=900):
        from horizon.horizon_shm import ShmBoard
        from horizon import stage_cfg
        import yaml
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.board = ShmBoard(self.shm, create=True)
        cfg = (stage_cfg.qwen if self.model == "qwen" else stage_cfg.bagel)(self.green, **self.cfg_kwargs)
        cfg_path = self.outdir / "stage_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        self.cfg_path = cfg_path
        if self.mps:
            start_mps(self.gpu, compat=self.compat)
        cmd = [str(RT / "venv/bin/vllm-omni"), "serve", MODELS[self.model], "--omni",
               "--stage-configs-path", str(cfg_path), "--host", "127.0.0.1", "--port", str(self.port),
               "--served-model-name", SERVED[self.model], "--stage-init-timeout", "600",
               "--init-timeout", "900", "--trust-remote-code"]
        self.log_path = self.outdir / "server.log"
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(cmd, env=self.env(), start_new_session=True, stdout=self._log,
                                     stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode}; see {self.log_path}")
            if self.healthy():
                return time.time() - t0
            time.sleep(3)
        raise RuntimeError(f"server not healthy after {timeout}s")

    def healthy(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def pids(self):
        """All PIDs in the server's process tree."""
        import psutil
        if not self.proc:
            return []
        try:
            p = psutil.Process(self.proc.pid)
            return [p.pid] + [c.pid for c in p.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        if self.mps:
            stop_mps(self.gpu, compat=self.compat)
        try:
            Path(self.shm).unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    # smoke: python -m horizon.server <model> <gpu> <outdir> [--mps] [--nogreen] [--stock-libcuda]
    import sys
    model, gpu, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    s = Server(model, gpu, "smoke", out, green="--nogreen" not in sys.argv, mps="--mps" in sys.argv,
               compat="--stock-libcuda" not in sys.argv, cfg_kwargs=json.loads(os.environ.get("HORIZON_CFG", "{}")))
    try:
        dt = s.start()
        print(json.dumps({"ready_s": round(dt, 1), "url": s.url, "pids": s.pids()}), flush=True)
        if "--hold" in sys.argv:
            while s.proc.poll() is None:
                time.sleep(5)
    finally:
        if "--hold" not in sys.argv:
            s.stop()
