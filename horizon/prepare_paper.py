"""Extra input pools for the paper-like workload (HorizonServe §6.1).

  python -m horizon.prepare_paper <v2_root>

* cnndm.jsonl : CNN/DailyMail 3.0.0 test articles as long-text summarization prompts
                (articles of 2,000-6,000 characters, i.e. roughly 500-1,500 prompt tokens).
* video.jsonl : synthetic "UCF-101-style" clips (the paper also uses synthetic clips): 4 s, 8 fps,
                320x240 mp4 with a textured background and several moving / rotating objects plus a
                slow camera pan, base64-embedded so the replay client does no I/O.
"""
from __future__ import annotations

import base64
import json
import math
import random
import sys
import tempfile
from pathlib import Path


def cnndm(root: Path, out: Path, n=600):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("abisee/cnn_dailymail", "3.0.0/test-00000-of-00001.parquet", repo_type="dataset",
                           local_dir=str(root / "data/cnndm"))
    rows = pq.read_table(path, columns=["article"]).to_pylist()
    rng = random.Random(0)
    rng.shuffle(rows)
    outrows = []
    for r in rows:
        art = " ".join((r["article"] or "").split())
        if not 2000 <= len(art) <= 6000:
            continue
        outrows.append({"prompt": "Summarize the following news article in three sentences.\n\n" + art,
                        "chars": len(art)})
        if len(outrows) >= n:
            break
    out.write_text("".join(json.dumps(r) + "\n" for r in outrows))
    print("cnndm", len(outrows), "mean chars", sum(r["chars"] for r in outrows) / max(len(outrows), 1))


def _clip(rng: random.Random, path: Path, w=320, h=240, fps=8, secs=4.0):
    import cv2
    import numpy as np
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = np.zeros((h * 2, w * 2, 3), np.uint8)
    c0 = np.array([rng.randrange(256) for _ in range(3)], np.float32)
    c1 = np.array([rng.randrange(256) for _ in range(3)], np.float32)
    yy, xx = np.mgrid[0:h * 2, 0:w * 2]
    t = ((xx + yy) / (w * 2 + h * 2))[..., None]
    base[:] = (c0 * (1 - t) + c1 * t).astype(np.uint8)
    noise = np.random.default_rng(rng.randrange(1 << 30)).integers(0, 40, base.shape, dtype=np.uint8)
    base = cv2.add(base, noise)
    objs = []
    for _ in range(rng.randint(2, 5)):
        objs.append({"kind": rng.choice(["circle", "rect", "tri"]), "r": rng.randint(12, 40),
                     "x": rng.uniform(0, w), "y": rng.uniform(0, h), "vx": rng.uniform(-40, 40),
                     "vy": rng.uniform(-30, 30), "rot": rng.uniform(-2, 2),
                     "col": tuple(int(rng.randrange(256)) for _ in range(3))})
    pan = (rng.uniform(-20, 20), rng.uniform(-15, 15))
    for k in range(int(secs * fps)):
        s = k / fps
        ox = int(w / 2 + pan[0] * s) % w
        oy = int(h / 2 + pan[1] * s) % h
        frame = base[oy:oy + h, ox:ox + w].copy()
        for o in objs:
            x = int((o["x"] + o["vx"] * s) % w)
            y = int((o["y"] + o["vy"] * s) % h)
            if o["kind"] == "circle":
                cv2.circle(frame, (x, y), o["r"], o["col"], -1)
            else:
                n = 4 if o["kind"] == "rect" else 3
                a0 = o["rot"] * s
                pts = np.array([[x + o["r"] * math.cos(a0 + 2 * math.pi * j / n),
                                 y + o["r"] * math.sin(a0 + 2 * math.pi * j / n)] for j in range(n)], np.int32)
                cv2.fillPoly(frame, [pts], o["col"])
        vw.write(frame)
    vw.release()


def video(out: Path, n=200):
    rng = random.Random(0)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i in range(n):
            p = Path(td) / f"c{i}.mp4"
            _clip(rng, p)
            rows.append({"video_b64": base64.b64encode(p.read_bytes()).decode(), "secs": 4.0, "fps": 8})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("video", len(rows), "mean KiB", sum(len(r["video_b64"]) for r in rows) * 3 / 4 / 1024 / len(rows))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pools = root / "data/pools"
    pools.mkdir(parents=True, exist_ok=True)
    what = sys.argv[2:] or ["cnndm", "video"]
    if "cnndm" in what:
        cnndm(root, pools / "cnndm.jsonl")
    if "video" in what:
        video(pools / "video.jsonl")
