import json, sys
for x in json.load(open(sys.argv[1])):
    t = x.get("think") or {}
    d = x.get("down") or {}
    print(x["mode"], t.get("sms"), "think_ms", round(t["ms_per_iter"], 4) if t else None,
          "down_ms", round(d["ms_per_iter"], 4) if d else None, "mem", round(x.get("mem_util") or 0, 1))
