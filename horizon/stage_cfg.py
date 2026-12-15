"""Generate per-server stage configs from the stock vLLM-Omni YAMLs.

All five policies run with the same config; only the Thinker gets the
HorizonScheduler (pass-through for `native`) and, when Green Contexts are
available, HorizonThinkerWorker (full device unless spatial control is on).
"""
from __future__ import annotations

import argparse
from importlib.util import find_spec
from pathlib import Path

import yaml

SCHED = "horizon.scheduler.HorizonScheduler"
WORKER = "horizon.worker.HorizonThinkerWorker"


def stock(name):
    return yaml.safe_load((Path(find_spec("vllm_omni").origin).parent / f"model_executor/stage_configs/{name}").read_text())


def qwen(green: bool, thinker_seqs=16, talker_seqs=8, code2wav_seqs=1, talker_max_tokens=512, max_model_len=2048,
         mm_cache_gb=None):
    c = stock("qwen2_5_omni.yaml")
    st = c["stage_args"]
    for s, frac, seqs in zip(st, (0.30, 0.12, 0.08), (thinker_seqs, talker_seqs, code2wav_seqs)):
        s["runtime"].update(devices="0", max_batch_size=seqs)
        s["engine_args"].update(gpu_memory_utilization=frac, max_model_len=max_model_len, max_num_seqs=seqs,
                                max_num_batched_tokens=4096, dtype="bfloat16")
    st[0]["engine_args"]["kv_cache_memory_bytes"] = 3 * 1024 ** 3
    st[1]["engine_args"]["kv_cache_memory_bytes"] = 1 * 1024 ** 3
    st[0]["engine_args"]["scheduler_cls"] = SCHED
    if mm_cache_gb is not None:
        st[0]["engine_args"]["mm_processor_cache_gb"] = mm_cache_gb
    if green:
        st[0]["engine_args"]["worker_cls"] = WORKER
    st[1]["default_sampling_params"]["max_tokens"] = talker_max_tokens
    # codec handoff guard (out-of-range talker tokens crash code2wav in this release)
    st[2]["custom_process_input_func"] = "horizon.stage_inputs.talker_to_wave"
    c["runtime"]["defaults"]["max_inflight"] = 16
    return c


def bagel(green: bool, thinker_seqs=16, steps=25, size=512, dit_batch=1, mm_cache_gb=None):
    c = stock("bagel.yaml")
    st = c["stage_args"]
    st[0]["engine_args"].update(max_num_seqs=thinker_seqs, max_model_len=8192, max_num_batched_tokens=16384,
                                gpu_memory_utilization=0.35, scheduler_cls=SCHED)
    st[0]["runtime"]["max_batch_size"] = thinker_seqs
    if mm_cache_gb is not None:
        # 0 disables the sender/receiver multimodal cache; in this release a request that fails after
        # preprocessing leaves the two sides out of sync and later requests with the same image fail
        st[0]["engine_args"]["mm_processor_cache_gb"] = mm_cache_gb
    if green:
        st[0]["engine_args"]["worker_cls"] = WORKER
    st[1]["runtime"]["max_batch_size"] = dit_batch
    st[1]["default_sampling_params"].update(num_inference_steps=steps, height=size, width=size)
    c["runtime"]["defaults"]["max_inflight"] = 16
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "bagel"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--green", action="store_true")
    ap.add_argument("--steps", type=int, default=25)
    a = ap.parse_args()
    cfg = qwen(a.green) if a.model == "qwen" else bagel(a.green, steps=a.steps)
    a.out.write_text(yaml.safe_dump(cfg, sort_keys=False))
