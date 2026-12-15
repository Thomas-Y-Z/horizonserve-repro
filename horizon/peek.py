"""Quick one-line-per-run view of results: python -m horizon.peek <results_root> [filter]"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
flt = sys.argv[2] if len(sys.argv) > 2 else ""
for p in sorted(root.glob("raw/*/*/summary.json"), key=lambda p: p.stat().st_mtime):
    if flt not in str(p):
        continue
    s = json.loads(p.read_text())
    b = s["board"]
    bad = [k for k, v in s["audit"].items() if v is False]
    out = [p.parent.parent.name[:5], p.parent.name[:40], "pass" if s["audit"]["pass"] else "FAIL:" + ",".join(bad)]
    for c, v in s["classes"].items():
        r = lambda x: None if x is None else round(x, 2)  # noqa: E731
        out.append(f"{c[:3]} n={v['arrived']} ok={v['ok']} to={v['timeouts']} er={v['errors']} "
                   f"att={r(v['slo_attainment'])} p50={r(v['p50_ok_s'])} p95={r(v['p95_ok_s'])} "
                   f"q95={r(v.get('thinker_queue_s_p95'))} tpot={v.get('thinker_tpot_ms_p50')}")
    out.append(f"sm={b['thinker_sm']} lim={b['gc_limited_steps']}/{b['thinker_steps']} sw={b['gc_switches']} "
               f"ewma={b['bw_ewma']} hid={b['hidden_total']}")
    print(" | ".join(out))
