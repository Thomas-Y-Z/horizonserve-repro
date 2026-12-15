"""Tables for the paper-like workload runs (results_pw).

  python -m horizon.pwreport <results_pw root> [--min-duration 600]

Per (model, rate, ratio, seed) group and policy: overall SLO attainment (the paper's metric: all
requests, each judged against its own input:output class SLO), short-path (text) and long-path
attainment, the tightest class, Thinker queueing, and audit status.  Also a per-class table and a
paired per-request comparison of each policy against MPS on the same trace.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ORDER = ["mps", "edf_mps", "temporal_only", "spatial_only", "fixed_sm-fx32", "horizon"]
LABEL = {"mps": "MPS", "edf_mps": "EDF+MPS", "temporal_only": "Temporal-only (no SM throttle)",
         "spatial_only": "Spatial-only (no rotation/cap)", "fixed_sm-fx32": "Horizon + two-level 32 SM",
         "horizon": "HorizonServe"}


def pctl(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)] if xs else None


def load(root: Path, min_dur):
    runs = []
    for s in sorted(root.glob("raw/*/*/summary.json")):
        d = s.parent
        if ".failed" in d.name:
            continue
        j = json.loads(s.read_text())
        pt = j["point"]
        if pt["duration"] < min_dur:
            continue
        slos = json.loads((d / "params.json").read_text())["slo"]
        reqs = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines() if x.strip()]
        th = [json.loads(x) for x in (d / "thinker_requests.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "thinker_requests.jsonl").exists() else []
        pol = pt["policy"] + (f"-{pt['tag']}" if pt.get("tag") else "")
        met = {r["seq"]: (r["status"] == "ok" and r["first_output_s"] is not None
                          and r["first_output_s"] <= slos.get(r["fine"], slos.get(r["class"])))
               for r in reqs}
        q_text = [t["first_sched"] - t["arrival"] for t in th if t.get("first_sched") and t["cls"] == "text"]
        q_all = [t["first_sched"] - t["arrival"] for t in th if t.get("first_sched")]
        c = j["classes"]
        long_cls = "audio" if j["model"] == "qwen" else "image"
        fine = c.get("_fine", {})
        runs.append({"model": j["model"], "pol": pol, "rate": pt["rate"], "ratio": pt["ratio"], "seed": pt["seed"],
                     "dur": pt["duration"], "audit": j["audit"]["pass"], "audit_detail": j["audit"],
                     "all": c["_all"]["slo_attainment"], "text": c["text"]["slo_attainment"],
                     "long": c[long_cls]["slo_attainment"], "fine": {k: v["slo_attainment"] for k, v in fine.items()},
                     "fine_p95": {k: v["p95_offered_s"] for k, v in fine.items()},
                     "q_text_p95": pctl(q_text, 0.95), "q_all_p50": pctl(q_all, 0.5),
                     "tpot": j.get("thinker_tpot_ms_p50"), "met": met, "n": len(reqs), "dir": str(d)})
    return runs


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--min-duration", type=int, default=600)
    a = ap.parse_args()
    runs = load(a.root, a.min_duration)
    groups = {}
    for r in runs:
        groups.setdefault((r["model"], r["rate"], r["ratio"], r["seed"]), {})[r["pol"]] = r
    out = []
    for model in ("qwen", "bagel"):
        gk = sorted(k for k in groups if k[0] == model)
        if not gk:
            continue
        out.append(f"\n### {model}: overall / short-path (text) / long-path SLO attainment\n")
        out.append("| rate | long ratio | seed | " + " | ".join(LABEL[p] for p in ORDER) + " |")
        out.append("|---|---|---|" + "---|" * len(ORDER))
        for k in gk:
            g = groups[k]
            cells = []
            for p in ORDER:
                r = g.get(p)
                cells.append("–" if r is None else
                             f"{f2(r['all'])} / {f2(r['text'])} / {f2(r['long'])}" + ("" if r["audit"] else " †"))
            out.append(f"| {k[1]} | {k[2]} | {k[3]} | " + " | ".join(cells) + " |")
        out.append(f"\n### {model}: per-class attainment (class = output:input)\n")
        for k in gk:
            g = groups[k]
            classes = sorted({c for r in g.values() for c in r["fine"]})
            out.append(f"\n{model} rate {k[1]}, long ratio {k[2]}, seed {k[3]}\n")
            out.append("| policy | " + " | ".join(classes) + " | Thinker queue p95, text (s) | TPOT p50 (ms) |")
            out.append("|---|" + "---|" * (len(classes) + 2))
            for p in ORDER:
                r = g.get(p)
                if r:
                    out.append(f"| {LABEL[p]} | " + " | ".join(f2(r["fine"].get(c)) for c in classes)
                               + f" | {f2(r['q_text_p95'])} | {f2(r['tpot'])} |")
        out.append(f"\n### {model}: paired per-request effect vs MPS (same trace): requests gained / lost\n")
        out.append("| rate | long ratio | seed | " + " | ".join(LABEL[p] for p in ORDER if p != "mps") + " |")
        out.append("|---|---|---|" + "---|" * (len(ORDER) - 1))
        for k in gk:
            g = groups[k]
            base = g.get("mps")
            cells = []
            for p in ORDER:
                if p == "mps":
                    continue
                r = g.get(p)
                if not r or not base:
                    cells.append("–")
                    continue
                gain = sum(1 for s, m in r["met"].items() if m and not base["met"].get(s, False))
                lost = sum(1 for s, m in r["met"].items() if not m and base["met"].get(s, False))
                cells.append(f"+{gain} / −{lost}")
            out.append(f"| {k[1]} | {k[2]} | {k[3]} | " + " | ".join(cells) + " |")
    bad = [r for r in runs if not r["audit"]]
    if bad:
        out.append("\n† failed audit:\n")
        for r in bad:
            det = {k: v for k, v in r["audit_detail"].items() if v is not True}
            out.append(f"- {Path(r['dir']).name}: {json.dumps(det)}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
