"""Generate the 8-GPU main plan (Fig. 8 matrix, Fig. 11 ablations, seed-2 hardening, extension).

GPU layout follows the execution doc:
  0 Qwen  Native + EDF            (no MPS, time-sliced stage processes)
  1 Qwen  MPS + EDF+MPS           (per-GPU MPS daemon)
  2 Qwen  HorizonServe (+ workload-aware admission extension)   (MPS daemon + Green Contexts)
  3 Qwen  Fig. 11 ablations       (MPS daemon + Green Contexts)
  4-7     same for BAGEL
Queues are priority-ordered; workers skip points that cannot finish before the job deadline.
"""
import json
import sys

R = "/path/to/horizonserve/v2/results_h100"
# multimodal-input fraction per model (Qwen: LibriSpeech audio inputs; BAGEL: text-only, see REPORT)
MM = {"qwen": float(sys.argv[1]) if len(sys.argv) > 1 else 0.0, "bagel": float(sys.argv[2]) if len(sys.argv) > 2 else 0.0}
MAIN_D, ABL_D = 600, 300

LOADS = {
    "qwen": {"rates": [0.3, 0.5, 0.7, 0.9], "base_ratio": 0.35, "ratio_rate": 0.5, "ratios": [0.5, 0.65]},
    "bagel": {"rates": [0.6, 1.0, 1.3, 1.6], "base_ratio": 0.35, "ratio_rate": 1.0, "ratios": [0.5, 0.65]},
}


CUR = {"model": "qwen"}


def P(pol, rate, ratio, seed=1, dur=MAIN_D, **k):
    d = dict(policy=pol, rate=rate, ratio=ratio, seed=seed, duration=dur, mm=MM[CUR["model"]])
    d.update(k)
    return d


def main_points(model):
    L = LOADS[model]
    pts = [(r, L["base_ratio"]) for r in L["rates"]] + [(L["ratio_rate"], q) for q in L["ratios"]]
    # near-saturation first so the most informative points finish even if time runs short
    order = [1, 2, 4, 3, 0, 5]
    return [pts[i] for i in order]


def seed2_points(model):
    L = LOADS[model]
    return [(L["rates"][1], L["base_ratio"]), (L["rates"][2], L["base_ratio"]), (L["ratio_rate"], L["ratios"][1])]


def abl_points(model):
    L = LOADS[model]
    return [(L["rates"][1], L["base_ratio"]), (L["rates"][2], L["base_ratio"]), (L["ratio_rate"], L["ratios"][1]),
            (L["rates"][0], L["base_ratio"])]


def gpu_queues(model, g0):
    CUR["model"] = model
    mp = main_points(model)
    s2 = seed2_points(model)
    q = {}
    q[str(g0)] = {"model": model, "mps": False,
                  "points": [P(p, r, x) for (r, x) in mp for p in ("native", "edf")] +
                            [P("native", r, x, seed=2) for (r, x) in s2] + [P("edf", r, x, seed=2) for (r, x) in s2[:1]]}
    q[str(g0 + 1)] = {"model": model, "mps": True, "mps_compat": True,
                      "points": [P(p, r, x) for (r, x) in mp for p in ("mps", "edf_mps")] +
                                [P("edf_mps", r, x, seed=2) for (r, x) in s2] + [P("mps", r, x, seed=2) for (r, x) in s2[:1]]}
    q[str(g0 + 2)] = {"model": model, "mps": True, "mps_compat": True,
                      "points": [P("horizon", r, x) for (r, x) in mp] +
                                [P("horizon", r, x, seed=2) for (r, x) in s2] +
                                [P("horizon_work", r, x) for (r, x) in mp]}
    q[str(g0 + 3)] = {"model": model, "mps": True, "mps_compat": True,
                      "points": [P(p, r, x, dur=ABL_D) for (r, x) in abl_points(model)
                                 for p in ("temporal_only", "spatial_only", "fixed_sm", "horizon", "mps")]}
    return q


plan = {"name": "main", "results": R, "gpus": {}}
plan["gpus"].update(gpu_queues("qwen", 0))
plan["gpus"].update(gpu_queues("bagel", 4))
json.dump(plan, open("plans/main.json", "w"), indent=1)
for g, s in plan["gpus"].items():
    mins = sum(p["duration"] / 60 + (2.5 if p["duration"] >= 600 else 2.0) for p in s["points"])
    print(g, s["model"], "mps" if s["mps"] else "-", len(s["points"]), f"~{mins:.0f} min")
