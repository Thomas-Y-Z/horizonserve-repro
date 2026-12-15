import json, sys
from pathlib import Path
for d in sys.argv[1:]:
    recs = [json.loads(x) for x in (Path(d) / "shm_and_sm.jsonl").read_text().splitlines() if '"nvml"' in x]
    u = sorted(r["u_mem"] for r in recs)
    e = sorted(r["ewma"] for r in recs)
    q = lambda v, p: v[int(p * (len(v) - 1))] if v else None  # noqa: E731
    sw = [json.loads(x) for x in (Path(d) / "shm_and_sm.jsonl").read_text().splitlines() if '"switch"' in x]
    print(Path(d).name, "n", len(u), "u_mem p10/50/90", q(u, .1), q(u, .5), q(u, .9), "ewma p10/50/90",
          q(e, .1), q(e, .5), q(e, .9), "switches", len(sw), "levels", sorted({s["to"] for s in sw}))
