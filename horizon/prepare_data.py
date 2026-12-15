"""Build small local JSONL pools from ShareGPT, LibriSpeech test-clean and Food-101.

Run once (CPU only):  python -m horizon.prepare_data <v2_root>
"""
from __future__ import annotations

import base64
import io
import json
import random
import sys
from pathlib import Path


def sharegpt(root: Path, out: Path, n=3000):
    data = json.loads((root / "data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json").read_text())
    rng = random.Random(0)
    rng.shuffle(data)
    rows = []
    for conv in data:
        turns = conv.get("conversations") or []
        if not turns or turns[0].get("from") != "human":
            continue
        text = (turns[0].get("value") or "").strip()
        if not 24 <= len(text) <= 1200 or "```" in text:
            continue
        if sum(ch.isascii() for ch in text) < 0.95 * len(text):
            continue
        rows.append({"prompt": text})
        if len(rows) >= n:
            break
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("sharegpt", len(rows))


def librispeech(root: Path, out: Path, n=400):
    import soundfile as sf
    base = root / "data/LibriSpeech/test-clean"
    rows = []
    for trans in sorted(base.glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            flac = trans.parent / f"{uid}.flac"
            info = sf.info(str(flac))
            dur = info.frames / info.samplerate
            if 2.0 <= dur <= 8.0:
                rows.append({"path": str(flac), "text": text, "dur": round(dur, 2)})
    rng = random.Random(0)
    rng.shuffle(rows)
    rows = rows[:n]
    for r in rows:  # embed audio so the replay client does no decoding
        data, sr = sf.read(r["path"])
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
        r["wav_b64"] = base64.b64encode(buf.getvalue()).decode()
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("librispeech", len(rows))


def food101(root: Path, out: Path, n=400):
    import pyarrow.parquet as pq
    from PIL import Image
    path = root / "data/food101/data/validation-00000-of-00003.parquet"
    table = pq.read_table(path)
    names = None
    meta = table.schema.metadata or {}
    if b"huggingface" in meta:
        feats = json.loads(meta[b"huggingface"])["info"]["features"]
        names = feats["label"].get("names")
    rows = table.to_pylist()
    rng = random.Random(0)
    rng.shuffle(rows)
    outrows = []
    for r in rows[:n]:
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        img.thumbnail((384, 384))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        label = names[r["label"]] if names else str(r["label"])
        outrows.append({"label": label.replace("_", " "), "image_b64": base64.b64encode(buf.getvalue()).decode()})
    out.write_text("".join(json.dumps(r) + "\n" for r in outrows))
    print("food101", len(outrows), "labels", len(set(r["label"] for r in outrows)))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pools = root / "data/pools"
    pools.mkdir(parents=True, exist_ok=True)
    sharegpt(root, pools / "sharegpt.jsonl")
    food101(root, pools / "food101.jsonl")
    librispeech(root, pools / "librispeech.jsonl")
