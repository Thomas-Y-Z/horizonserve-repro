"""Aggregate results_h100/raw/**/summary.json -> summary_all.csv, paired_effects.csv,
STATUS.md and figures/.

  python -m horizon.analyze <results_root> [--plans plan1.json,plan2.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

LONG = {"qwen": "audio", "bagel": "image"}
POL_ORDER = ["native", "edf", "mps", "edf_mps", "horizon", "horizon_work", "horizon_mps", "temporal_only",
             "spatial_only", "fixed_sm"]
LABEL = {"native": "Native", "edf": "EDF", "mps": "MPS", "edf_mps": "EDF+MPS", "horizon": "HorizonServe",
         "horizon_work": "Horizon (work-aware)", "horizon_mps": "Horizon+MPS", "temporal_only": "Temporal-only",
         "spatial_only": "Spatial-only", "fixed_sm": "Fixed-SM"}


def load(root: Path):
    rows = []
    for p in sorted((root / "raw").glob("*/*/summary.json")):
        if ".failed" in p.parent.name:
            continue
        s = json.loads(p.read_text())
        pt = s["point"]
        long_cls = LONG[s["model"]]
        r = {"model": s["model"], "policy": pt["policy"], "tag": pt.get("tag", ""), "rate": pt["rate"],
             "ratio": pt["ratio"], "seed": pt["seed"], "duration": pt["duration"], "mm": pt.get("mm", 0.0),
             "gpu": s["gpu"], "run_id": s["run_id"], "trace_sha256": s["trace_sha256"],
             "audit_pass": s["audit"].get("pass"), "audit": json.dumps(s["audit"]),
             "thinker_tpot_ms_p50": s.get("thinker_tpot_ms_p50")}
        tot_arr = tot_ok = 0
        for c, short in (("text", "text"), (long_cls, "long")):
            v = s["classes"][c]
            tot_arr += v["arrived"]
            tot_ok += (v["slo_attainment"] or 0) * v["arrived"]
            for k in ("arrived", "ok", "timeouts", "errors", "slo_s", "slo_attainment", "p95_ok_s", "p50_ok_s",
                      "p95_offered_s", "thinker_tpot_ms_p50", "thinker_queue_s_p50", "thinker_queue_s_p95"):
                r[f"{short}_{k}"] = v.get(k)
        r["overall_slo_attainment"] = tot_ok / tot_arr if tot_arr else None
        # sensitivity: paper's rule (5x isolated p95 for every class). Our long SLO = 3x, so rescale.
        rq = root / "raw" / s["model"] / s["run_id"] / "requests.jsonl"
        if rq.exists():
            reqs = [json.loads(x) for x in rq.read_text().splitlines() if x.strip()]
            lr = [x for x in reqs if x.get("class") == long_cls]
            slo5 = (r["long_slo_s"] or 0) / 3.0 * 5.0
            r["long_slo5x_s"] = slo5
            r["long_slo_attainment_5x"] = (sum(1 for x in lr if x.get("status") == "ok" and x.get("first_output_s")
                                               is not None and x["first_output_s"] <= slo5) / len(lr)) if lr else None
        st = s.get("sched_stats") or {}
        for k in ("dec_mean_us", "dec_p50_us", "dec_p99_us", "dec_max_us", "hidden_reqs", "cap_hidden",
                  "rot_hidden", "urgent_reqs", "temporal_steps", "steps"):
            r[f"sched_{k}"] = st.get(k)
        b = s.get("board") or {}
        for k in ("gc_switches", "gc_limited_steps", "thinker_steps", "active_steps", "active_pulses",
                  "nvml_samples", "hidden_total", "swept", "downstream_errors"):
            r[f"board_{k}"] = b.get(k)
        rows.append(r)
    return rows


def write_csv(rows, path: Path):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def paired(root: Path, rows):
    """Per-request paired differences vs Native on the same trace (same seq)."""
    by_point = defaultdict(dict)
    for r in rows:
        by_point[(r["model"], r["trace_sha256"])][(r["policy"], r["tag"])] = r
    out = []
    for (model, sha), pols in by_point.items():
      for base_pol in ("native", "mps"):
        base = pols.get((base_pol, ""))
        if not base:
            continue
        breq = {x["seq"]: x for x in map(json.loads, (root / "raw" / model / base["run_id"] / "requests.jsonl")
                                         .read_text().splitlines())}
        for (pol, tag), r in pols.items():
            if pol == base_pol and not tag:
                continue
            req = [json.loads(x) for x in (root / "raw" / model / r["run_id"] / "requests.jsonl").read_text().splitlines()]
            for c in ("text", LONG[model]):
                diffs, n, both_ok, flips_good, flips_bad = [], 0, 0, 0, 0
                slo = r["text_slo_s"] if c == "text" else r["long_slo_s"]
                for x in req:
                    if x["class"] != c:
                        continue
                    n += 1
                    b = breq.get(x["seq"])
                    ok_x = x["status"] == "ok" and x["first_output_s"] is not None
                    ok_b = b and b["status"] == "ok" and b["first_output_s"] is not None
                    met_x = ok_x and x["first_output_s"] <= slo
                    met_b = ok_b and b["first_output_s"] <= slo
                    flips_good += int(met_x and not met_b)
                    flips_bad += int(met_b and not met_x)
                    if ok_x and ok_b:
                        both_ok += 1
                        diffs.append(x["first_output_s"] - b["first_output_s"])
                diffs.sort()
                out.append({"base": base_pol, "model": model, "trace_sha256": sha[:12], "rate": r["rate"], "ratio": r["ratio"],
                            "seed": r["seed"], "policy": pol, "tag": tag, "class": c, "n": n, "both_ok": both_ok,
                            "median_delta_s": diffs[len(diffs) // 2] if diffs else None,
                            "mean_delta_s": sum(diffs) / len(diffs) if diffs else None,
                            "slo_gained": flips_good, "slo_lost": flips_bad,
                            "net_slo_delta": (flips_good - flips_bad) / n if n else None})
    return out


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def status_md(rows, plans, root: Path):
    lines = ["# STATUS (auto-generated)", ""]
    have = {(r["model"], r["run_id"]): r for r in rows}
    planned = []
    for plan in plans:
        for g, spec in plan["gpus"].items():
            for pt in spec["points"]:
                from horizon.orchestrate import run_id
                planned.append((plan["name"], g, spec["model"], run_id(pt)))
    if planned:
        done = sum(1 for _, _, m, rid in planned if (m, rid) in have)
        passed = sum(1 for _, _, m, rid in planned if (m, rid) in have and have[(m, rid)]["audit_pass"])
        lines += [f"Planned points: {len(planned)}; completed: {done}; audit pass: {passed}", ""]
        lines += ["| plan | gpu | model | run | done | audit | arrivals | text SLO | long SLO |", "|---|---|---|---|---|---|---|---|---|"]
        for name, g, m, rid in planned:
            r = have.get((m, rid))
            if r:
                arr = (r["text_arrived"] or 0) + (r["long_arrived"] or 0)
                lines.append(f"| {name} | {g} | {m} | {rid} | yes | {'pass' if r['audit_pass'] else 'FAIL'} | {arr} | "
                             f"{fmt(r['text_slo_attainment'])} | {fmt(r['long_slo_attainment'])} |")
            else:
                lines.append(f"| {name} | {g} | {m} | {rid} | no | – | – | – | – |")
    tot = defaultdict(int)
    for r in rows:
        for c in ("text", "long"):
            for k in ("arrived", "ok", "timeouts", "errors"):
                tot[k] += r.get(f"{c}_{k}") or 0
    lines += ["", f"Requests over all completed runs: arrived {tot['arrived']}, ok {tot['ok']}, "
                  f"timeouts {tot['timeouts']}, errors {tot['errors']}"]
    fails = [r for r in rows if not r["audit_pass"]]
    if fails:
        lines += ["", "## Audit failures", ""] + [f"- {r['model']}/{r['run_id']}: {r['audit']}" for r in fails]
    (root / "STATUS.md").write_text("\n".join(lines) + "\n")


def figures(rows, root: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)
    colors = {"native": "#6b7280", "edf": "#2563eb", "mps": "#d97706", "edf_mps": "#9333ea", "horizon": "#dc2626",
              "horizon_work": "#be185d", "horizon_mps": "#7f1d1d", "temporal_only": "#059669",
              "spatial_only": "#0891b2", "fixed_sm": "#65a30d"}
    main_pols = ["native", "edf", "mps", "edf_mps", "horizon"]

    def curve(model, xkey, fixed_key, fixed_val, name):
        pols = main_pols + ["horizon_work"]
        base = [r for r in rows if r["model"] == model and not r["tag"] and r[fixed_key] == fixed_val
                and r["duration"] == 600 and r["policy"] in pols]
        sel = [r for r in base if r["seed"] == 1]
        if not sel:
            return
        long_lbl = LONG[model]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        panels = (("text_slo_attainment", "text SLO attainment", False),
                  ("long_slo_attainment", f"{long_lbl} SLO attainment", False),
                  ("overall_slo_attainment", "overall SLO attainment", False),
                  ("text_p95_offered_s", "text p95 TTFT, all offered (s)", True),
                  ("long_p95_offered_s", f"{long_lbl} p95 first response, all offered (s)", True),
                  ("thinker_tpot_ms_p50", "Thinker TPOT p50 (ms)", False))
        for ax, (key, title, logy) in zip(axes.flat, panels):
            for pol in pols:
                pts = sorted((r[xkey], r[key]) for r in sel if r["policy"] == pol and r[key] is not None)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=LABEL[pol], color=colors[pol],
                            linestyle="--" if pol == "horizon_work" else "-")
                s2 = [(r[xkey], r[key]) for r in base if r["policy"] == pol and r["seed"] != 1 and r[key] is not None]
                if s2:
                    ax.scatter([p[0] for p in s2], [p[1] for p in s2], marker="D", facecolors="none",
                               edgecolors=colors[pol], s=36, zorder=3)
            if "attainment" in key:
                ax.set_ylim(-0.02, 1.02)
            if key.startswith("text_p95") or key.startswith("long_p95"):
                slo = next((r[key.replace("p95_offered_s", "slo_s")] for r in sel), None)
                if slo:
                    ax.axhline(slo, color="k", ls=":", lw=1, label="SLO")
            if logy:
                ax.set_yscale("log")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("arrival rate (req/s)" if xkey == "rate" else f"{long_lbl} request ratio")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"{model}: vs {'arrival rate' if xkey == 'rate' else 'long-path ratio'} "
                     f"({fixed_key}={fixed_val}); lines = seed 1, hollow diamonds = seed 2; 600 s per point")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(figdir / f"{name}.{ext}", dpi=150)
        plt.close(fig)

    for model in ("qwen", "bagel"):
        sel = [r for r in rows if r["model"] == model and r["duration"] >= 300]
        if not sel:
            continue
        ratios = defaultdict(int)
        for r in sel:
            ratios[r["ratio"]] += 1
        base_ratio = max(ratios, key=ratios.get)
        curve(model, "rate", "ratio", base_ratio, f"fig8_{model}_rate")
        rates = defaultdict(int)
        for r in sel:
            if r["ratio"] != base_ratio:
                rates[r["rate"]] += 1
        if rates:
            rr = max(rates, key=rates.get)
            curve(model, "ratio", "rate", rr, f"fig8_{model}_ratio")

    # Fig 11 ablation: grouped bars per load point
    abl = ["mps", "temporal_only", "spatial_only", "fixed_sm", "horizon"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for ax, model in zip(axes, ("qwen", "bagel")):
        pts = sorted({(r["rate"], r["ratio"]) for r in rows if r["model"] == model and r["policy"] in
                      ("temporal_only", "spatial_only", "fixed_sm") and r["seed"] == 1})
        width = 0.16
        for i, pol in enumerate(abl):
            vals = []
            for (rate, ratio) in pts:
                c = [r for r in rows if r["model"] == model and r["policy"] == pol and r["rate"] == rate and
                     r["ratio"] == ratio and r["seed"] == 1 and not r["tag"] and r["duration"] == 300]
                vals.append(c[0]["long_slo_attainment"] if c else float("nan"))
            ax.bar([j + (i - 2) * width for j in range(len(pts))], vals, width, label=LABEL[pol], color=colors[pol])
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels([f"{a} req/s, {b:.0%} long" for a, b in pts])
        ax.set_ylabel(f"{LONG[model]} SLO attainment")
        ax.set_title(f"{model}: ablation (300 s, same trace per group, all on MPS; text attainment in summary_all.csv)")
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=5, loc="upper center")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"fig11_ablation.{ext}", dpi=150)
    plt.close(fig)

    # overhead + SM trace from one horizon run per model
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    hz = [r for r in rows if r["policy"] == "horizon" and r["sched_dec_p50_us"] is not None]
    for model, mk in (("qwen", "o"), ("bagel", "s")):
        pts = [(r["rate"], r["sched_dec_p50_us"], r["sched_dec_p99_us"]) for r in hz if r["model"] == model]
        if pts:
            axes[0].scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, label=f"{model} p50")
            axes[0].scatter([p[0] for p in pts], [p[2] for p in pts], marker=mk, facecolors="none",
                            edgecolors="C0" if model == "qwen" else "C1", label=f"{model} p99")
    axes[0].set_xlabel("rate (req/s)")
    axes[0].set_ylabel("decision time (µs)")
    axes[0].set_title("HorizonScheduler per-step decision")
    axes[0].legend(fontsize=7)
    for ax, model in zip(axes[1:], ("qwen", "bagel")):
        cand = sorted([r for r in rows if r["model"] == model and r["policy"] == "horizon" and r["seed"] == 1
                       and r["duration"] == 600 and not r["tag"]],
                      key=lambda r: -(r["board_gc_switches"] or 0))
        if not cand:
            continue
        path = root / "raw" / model / cand[0]["run_id"] / "shm_and_sm.jsonl"
        recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        board = [x for x in recs if x.get("kind") == "board"]
        if board:
            t0 = board[0]["t"]
            ax.plot([b["t"] - t0 for b in board], [b["thinker_sm"] for b in board], label="Thinker SM", color="#dc2626")
            ax2 = ax.twinx()
            ax2.plot([b["t"] - t0 for b in board], [b["active"] for b in board], label="downstream active",
                     color="#2563eb", alpha=0.6)
            ax2.plot([b["t"] - t0 for b in board], [b["bw_ewma"] / 10 for b in board], label="mem-EWMA/10",
                     color="#059669", alpha=0.6)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
            ax2.set_ylabel("downstream active / EWMA÷10")
        ax.set_title(f"{model}: {cand[0]['run_id']}", fontsize=8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("Thinker SMs")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"overhead_and_sm_trace.{ext}", dpi=150)
    plt.close(fig)


def sens_fig(rows, root: Path):
    """Post-hoc long-path-cap sensitivity (BAGEL): cap2 (main) vs cap4/cap8 tags, same traces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tagged = [r for r in rows if r["model"] == "bagel" and r["tag"]]
    if not tagged:
        return
    pts = sorted({(r["rate"], r["ratio"]) for r in tagged})
    series = [("MPS", lambda r: r["policy"] == "mps" and not r["tag"]),
              ("EDF+MPS", lambda r: r["policy"] == "edf_mps" and not r["tag"]),
              ("Horizon cap2 (main)", lambda r: r["policy"] == "horizon" and not r["tag"]),
              ("Horizon cap4", lambda r: r["policy"] == "horizon" and r["tag"] == "cap4"),
              ("Horizon cap8", lambda r: r["policy"] == "horizon" and r["tag"] == "cap8"),
              ("Horizon cap2, urgent exempt", lambda r: r["policy"] == "horizon" and r["tag"] == "exempt"),
              ("Horizon work-aware", lambda r: r["policy"] == "horizon_work" and not r["tag"])]
    cols = ["#d97706", "#9333ea", "#dc2626", "#f87171", "#fca5a5", "#7f1d1d", "#be185d"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.11
    for i, ((lbl, f), c) in enumerate(zip(series, cols)):
        vals = []
        for rate, ratio in pts:
            m = [r for r in rows if r["model"] == "bagel" and r["rate"] == rate and r["ratio"] == ratio and
                 r["seed"] == 1 and r["duration"] == 600 and f(r)]
            vals.append(m[0]["long_slo_attainment"] if m else float("nan"))
        ax.bar([j + (i - 3) * w for j in range(len(pts))], vals, w, label=lbl, color=c)
    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels([f"{a} req/s, {b:.0%} image" for a, b in pts])
    ax.set_ylabel("image SLO attainment")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.set_title("BAGEL post-hoc sensitivity: long-path admission (600 s, seed 1, same traces)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(root / "figures" / f"sens_bagel_cap.{ext}", dpi=150)
    plt.close(fig)


def microbench_fig(root: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    src = root / "microbench" / "microbench_gemv_proxy.json"
    if not src.exists():
        return
    data = json.loads(src.read_text())
    alone_down = next((x["down"]["ms_per_iter"] for x in data if x["mode"] == "alone" and x.get("down")), None)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for mode, color in (("mps", "#dc2626"), ("thread", "#2563eb"), ("proc", "#6b7280")):
        pts = [((x["think"]["sms"] or 132), x["down"]["ms_per_iter"], x["think"]["ms_per_iter"]) for x in data
               if x["mode"] == mode and x.get("down") and x.get("think")]
        pts.sort()
        lbl = {"mps": "2 processes + MPS", "thread": "1 process, 2 streams", "proc": "2 processes, no MPS"}[mode]
        axes[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=color, label=lbl)
        axes[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="o", color=color, label=lbl)
    if alone_down:
        axes[0].axhline(alone_down, color="k", ls=":", label="downstream alone")
    axes[0].set_title("downstream proxy step (talker-like GEMVs)")
    axes[1].set_title("Thinker proxy step (GEMV on Green Context)")
    for ax in axes:
        ax.set_xlabel("Thinker SMs (Green Context rung; 132 = full)")
        ax.set_ylabel("ms / iteration")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(root / "figures" / f"microbench_sm_ladder.{ext}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--plans", default="")
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    rows = load(a.root)
    write_csv(rows, a.root / "summary_all.csv")
    write_csv(paired(a.root, rows), a.root / "paired_effects.csv")
    plans = [json.loads(Path(p).read_text()) for p in a.plans.split(",") if p]
    status_md(rows, plans, a.root)
    if not a.no_figs:
        figures(rows, a.root)
        microbench_fig(a.root)
        sens_fig(rows, a.root)
    print(f"{len(rows)} runs")
