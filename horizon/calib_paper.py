"""Build calib/<model>_paper.json for the paper-like workload from isolated per-class runs.

  python -m horizon.calib_paper <model> <isolated requests.jsonl> [<isolated requests.jsonl> ...]

SLO rule (paper §6.1): every class (input:output) gets 5x its isolated p95 first-response latency.
`est` (expected isolated first response, used by the slack estimate) is the isolated p50.
Controller parameters (cap, thresholds, ladder floor, guard) are copied from the main-campaign
calibration calib/<model>.json, so only the class table changes.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

V = Path(os.environ.get("V", "/path/to/horizonserve/v2"))
MULT = 5.0


def pctl(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def main():
    model, files = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    rows = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    base = json.loads((V / f"calib/{model}.json").read_text())
    by_fine, by_path = {}, {}
    for r in rows:
        if r["status"] != "ok" or r["first_output_s"] is None:
            continue
        by_fine.setdefault(r["fine"], []).append(r["first_output_s"])
        by_path.setdefault(r["class"], []).append(r["first_output_s"])
    slo, est, iso = {}, {}, {}
    for k, xs in list(by_fine.items()) + list(by_path.items()):
        p95, p50 = pctl(xs, 0.95), pctl(xs, 0.5)
        slo[k] = round(MULT * p95, 3)
        est[k] = round(p50, 3)
        iso[k] = {"n": len(xs), "p50": round(p50, 4), "p95": round(p95, 4), "max": round(max(xs), 4)}
    errors = sum(r["status"] != "ok" for r in rows)
    cal = dict(base)
    cal.update(slo=slo, est=est, iso_paper=iso, slo_rule=f"every input:output class = {MULT:g}x isolated p95",
               calib_errors=errors, workload="paper")
    out = V / f"calib/{model}_paper.json"
    out.write_text(json.dumps(cal, indent=1))
    print(json.dumps({"out": str(out), "slo": slo, "est": est, "errors": errors}, indent=1))


if __name__ == "__main__":
    main()
