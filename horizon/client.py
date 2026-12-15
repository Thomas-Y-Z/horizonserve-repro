"""Module D (part 1): seeded Poisson trace generation + open-loop replay client.

The client never queues: every request is sent at its trace offset, so all
queueing happens inside the server (where HorizonScheduler acts).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

QWEN_SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
               "auditory and visual inputs, as well as generating text and speech.")
WAV_PREFIX = re.compile(r"^UklGR")
LONG = {"qwen": "audio", "bagel": "image"}


def load_pool(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# Paper-like workload (HorizonServe §6.1): classes = input modality x output modality.
# Input letters: t = text (half ShareGPT chat, half CNN/DailyMail long-text summarization), a = LibriSpeech
# audio, i = Food-101 image, v = synthetic UCF-101-style video clip.  Input kinds are uniform within a path.
# This gives the paper's class counts: Qwen 4 inputs x {text, speech} = 8, BAGEL 2 inputs x {text, image} = 4.
PAPER_INPUTS = {"qwen": ["t", "a", "i", "v"], "bagel": ["t", "i"]}
PROMPTS = {
    "a": "Listen to this recording and respond to it briefly.",
    "i": "What dish is shown in this photo? Describe it briefly.",
    "v": "Describe what happens in this video clip briefly.",
}
EDIT_PROMPTS = ["Turn this dish into a watercolor painting.", "Show this dish served on a rustic wooden table.",
                "Make this photo look like it was taken at night under warm lamps.",
                "Restyle this dish as a minimalist flat illustration."]


def fine_class(item) -> str:
    return f"{item['class']}:{item['in']}" if item.get("in") else item["class"]


def make_trace(model, rate, ratio, duration, seed, pools_dir: Path, mm_frac=0.0, image_sizes=(512,),
               max_tokens=128, image_steps=25, workload=None):
    """Deterministic trace. Arrivals and request contents use separate RNG streams."""
    if workload == "paper":
        return make_paper_trace(model, rate, ratio, duration, seed, pools_dir, max_tokens, image_steps)
    share = load_pool(pools_dir / "sharegpt.jsonl")
    libri = load_pool(pools_dir / "librispeech.jsonl") if (model == "qwen" and mm_frac > 0) else []
    food = load_pool(pools_dir / "food101.jsonl") if model == "bagel" else []
    arr = random.Random(seed)
    rng = random.Random(seed * 7919 + 17)
    long_cls = LONG[model]
    trace, t = [], 0.0
    while True:
        t += arr.expovariate(rate)
        if t >= duration:
            break
        cls = long_cls if rng.random() < ratio else "text"
        item = {"seq": len(trace), "offset_s": round(t, 6), "class": cls}
        use_mm = rng.random() < mm_frac
        if model == "qwen":
            item["max_tokens"] = max_tokens
            if use_mm and libri:
                item["audio_in"] = rng.randrange(len(libri))
                item["prompt"] = "Listen to this recording and respond to it briefly."
            else:
                item["prompt"] = share[rng.randrange(len(share))]["prompt"]
        else:
            if cls == "image":
                f = food[rng.randrange(len(food))]
                size = rng.choice(list(image_sizes))
                item.update(prompt=f"A high-quality, appetizing food photograph of {f['label']}, natural light.",
                            height=size, width=size, max_tokens=1,
                            work=int(round(image_steps * (size * size) / (512 * 512))))
            elif use_mm and food:
                item.update(image_in=rng.randrange(len(food)), max_tokens=max_tokens,
                            prompt="What dish is shown in this photo? Describe it briefly.")
            else:
                item.update(prompt=share[rng.randrange(len(share))]["prompt"], max_tokens=max_tokens)
        trace.append(item)
    return trace


def make_paper_trace(model, rate, ratio, duration, seed, pools_dir: Path, max_tokens=128, image_steps=25):
    pools = {k: load_pool(pools_dir / f"{k}.jsonl") for k in ("sharegpt", "cnndm", "librispeech", "food101", "video")
             if (pools_dir / f"{k}.jsonl").exists()}
    inputs = PAPER_INPUTS[model]
    arr = random.Random(seed)
    rng = random.Random(seed * 7919 + 17)
    long_cls = LONG[model]
    trace, t = [], 0.0
    while True:
        t += arr.expovariate(rate)
        if t >= duration:
            break
        cls = long_cls if rng.random() < ratio else "text"
        inp = inputs[rng.randrange(len(inputs))]
        item = {"seq": len(trace), "offset_s": round(t, 6), "class": cls, "in": inp}
        if inp == "t":
            if rng.random() < 0.5:
                item.update(src="sharegpt", prompt=pools["sharegpt"][rng.randrange(len(pools["sharegpt"]))]["prompt"])
            else:
                item.update(src="cnndm", prompt=pools["cnndm"][rng.randrange(len(pools["cnndm"]))]["prompt"])
        elif inp == "a":
            item.update(audio_in=rng.randrange(len(pools["librispeech"])), prompt=PROMPTS["a"])
        elif inp == "i":
            item.update(image_in=rng.randrange(len(pools["food101"])), prompt=PROMPTS["i"])
        elif inp == "v":
            item.update(video_in=rng.randrange(len(pools["video"])), prompt=PROMPTS["v"])
        if model == "bagel" and cls == "image":
            item.update(max_tokens=1, work=image_steps)
            if inp == "i":
                # the multistage image path passes the raw text to the Thinker processor, which needs an explicit
                # placeholder to splice in the conditioning image (otherwise: "Failed to apply prompt replacement")
                item["prompt"] = "<|image_pad|>" + EDIT_PROMPTS[rng.randrange(len(EDIT_PROMPTS))]
            elif inp == "t":
                f = pools["food101"][rng.randrange(len(pools["food101"]))]
                item.pop("src", None)
                item["prompt"] = f"A high-quality, appetizing food photograph of {f['label']}, natural light."
        else:
            item["max_tokens"] = max_tokens
        trace.append(item)
    return trace


def write_trace(trace, path: Path) -> str:
    body = "".join(json.dumps(x, sort_keys=True) + "\n" for x in trace)
    path.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------- replay
def build_body(model, item, nonce, pools):
    cls = item["class"]
    token = f"hz{cls[0]}{nonce:04d}{item['seq']:06d}" + (f"w{item['work']}" if item.get("work") else "") \
        + (f"m{item['in']}" if item.get("in") else "")
    body = {"model": model, "request_id": token, "seed": 42}
    if model == "qwen":
        content = mm_content(item, pools)
        body.update(messages=[{"role": "system", "content": QWEN_SYSTEM}, {"role": "user", "content": content}],
                    modalities=[cls], max_tokens=item["max_tokens"], stream=True,
                    stream_options={"include_usage": True})
    else:
        if cls == "image":
            body.update(messages=[{"role": "user", "content": mm_content(item, pools)}], modalities=["image"],
                        max_tokens=1, stream=False)
            # image size comes from the DiT stage defaults: in this release extra_body height/width are
            # forwarded as GLM-Image processor kwargs and break BAGEL's Thinker preprocessing
        else:
            content = item["prompt"]
            if "image_in" in item:
                img = pools["food101"][item["image_in"]]["image_b64"]
                content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                           {"type": "text", "text": item["prompt"]}]
            body.update(messages=[{"role": "user", "content": content}], modalities=["text"],
                        max_tokens=item["max_tokens"], stream=True, stream_options={"include_usage": True})
    return token, body


def mm_content(item, pools):
    """User content with the item's input media (audio / image / video) followed by its text prompt."""
    parts = []
    if "audio_in" in item:
        wav = pools["librispeech"][item["audio_in"]]["wav_b64"]
        parts.append({"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{wav}"}})
    if "image_in" in item:
        img = pools["food101"][item["image_in"]]["image_b64"]
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}})
    if "video_in" in item:
        vid = pools["video"][item["video_in"]]["video_b64"]
        parts.append({"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{vid}"}})
    if not parts:
        return item["prompt"]
    return parts + [{"type": "text", "text": item["prompt"]}]


async def sse_lines(resp):
    """Line splitter without aiohttp's 512 KiB line cap (a whole WAV arrives in one SSE line)."""
    buf = bytearray()
    start = 0
    async for chunk in resp.content.iter_any():
        start = len(buf)
        buf.extend(chunk)
        while True:
            i = buf.find(b"\n", start)
            if i < 0:
                break
            line = bytes(buf[:i])
            del buf[:i + 1]
            start = 0
            yield line
    if buf:
        yield bytes(buf)


async def perform(session, url, model, item, t0_wall, t0_mono, nonce, pools, timeout):
    import aiohttp
    arrived = t0_mono + item["offset_s"]
    token, body = build_body(model, item, nonce, pools)
    rec = {"seq": item["seq"], "class": item["class"], "fine": fine_class(item), "token": token,
           "arrived_s": item["offset_s"],
           "sent_wall": None, "first_output_s": None, "complete_s": None, "status": "ok",
           "completion_tokens": None}
    cls = item["class"]
    try:
        rec["sent_wall"] = time.time()
        to = aiohttp.ClientTimeout(total=timeout)
        async with session.post(url + "/v1/chat/completions", json=body, timeout=to) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
            if not body.get("stream"):
                data = await resp.json(content_type=None)
                now = time.monotonic() - arrived
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                content = msg.get("content")
                has_img = isinstance(content, list) and any(
                    (c.get("type") == "image_url") for c in content if isinstance(c, dict))
                if not has_img:
                    raise RuntimeError(f"no image in response: {str(content)[:200]}")
                rec["first_output_s"] = now
                if data.get("metrics"):
                    rec["server_metrics"] = data["metrics"]
            else:
                done = False
                async for line in sse_lines(resp):
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        raise RuntimeError(str(chunk["error"])[:300])
                    if chunk.get("metrics"):
                        rec["server_metrics"] = chunk["metrics"]
                    usage = chunk.get("usage") or {}
                    if usage.get("completion_tokens"):
                        rec["completion_tokens"] = usage["completion_tokens"]
                    if rec["first_output_s"] is not None:
                        continue
                    kind = chunk.get("modality")
                    for choice in chunk.get("choices", ()):
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        is_audio = bool(delta.get("audio")) or bool(
                            content and (kind == "audio" or WAV_PREFIX.match(content)))
                        is_text = bool(content) and not is_audio and kind != "audio"
                        if (is_audio if cls == "audio" else is_text):
                            rec["first_output_s"] = time.monotonic() - arrived
                            break
                if not done:
                    raise RuntimeError("SSE ended before DONE")
                if rec["first_output_s"] is None:
                    raise RuntimeError("requested modality not received")
    except asyncio.TimeoutError:
        rec.update(status="timeout", error="client deadline")
    except Exception as exc:  # noqa: BLE001
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:400])
    rec["complete_s"] = time.monotonic() - arrived
    return rec


async def replay(url, model, trace, nonce, pools, timeouts, out_path: Path, closed=0):
    import aiohttp
    conn = aiohttp.TCPConnector(limit=0, force_close=False)
    results = []
    async with aiohttp.ClientSession(connector=conn) as session:
        t0_mono = time.monotonic() + 1.0
        t0_wall = time.time() + 1.0
        if closed:
            # isolated calibration: one request at a time, `closed` per class, 0.5 s gaps
            per = {}
            for item in trace:
                key = fine_class(item)
                if per.get(key, 0) >= closed:
                    continue
                per[key] = per.get(key, 0) + 1
                item = dict(item, offset_s=time.monotonic() - t0_mono)
                results.append(await perform(session, url, model, item, t0_wall, t0_mono, nonce, pools,
                                             timeouts[item["class"]]))
                await asyncio.sleep(0.5)
            out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
            return t0_wall, results

        async def one(item):
            delay = t0_mono + item["offset_s"] - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            r = await perform(session, url, model, item, t0_wall, t0_mono, nonce, pools,
                              timeouts[item["class"]])
            results.append(r)
            return r

        await asyncio.gather(*(one(it) for it in trace))
    results.sort(key=lambda r: r["seq"])
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    return t0_wall, results


def pctl(sorted_vals, q):
    if not sorted_vals:
        return None
    return sorted_vals[max(0, math.ceil(q * len(sorted_vals)) - 1)]


def slo_of(r, slos):
    """Per-request SLO: the fine (input:output) class when the table has it, else the path class."""
    return slos.get(r.get("fine") or r["class"], slos.get(r["class"]))


def _class_stats(rows, slos):
    n = len(rows)
    okr = [r for r in rows if r["status"] == "ok" and r["first_output_s"] is not None]
    ok = sorted(r["first_output_s"] for r in okr)
    met = sum(r["first_output_s"] <= slo_of(r, slos) for r in okr)
    offered = ok + [math.inf] * (n - len(ok))
    op95 = pctl(offered, 0.95) if n else None
    return {"arrived": n, "ok": len(ok), "timeouts": sum(r["status"] == "timeout" for r in rows),
            "errors": sum(r["status"] == "error" for r in rows), "met": met,
            "slo_attainment": met / n if n else None, "p95_ok_s": pctl(ok, 0.95), "p50_ok_s": pctl(ok, 0.5),
            "p95_offered_s": None if (op95 is None or math.isinf(op95)) else op95,
            "mean_ok_s": (sum(ok) / len(ok)) if ok else None}


def summarize(results, slos, classes):
    out = {}
    for c in classes:
        out[c] = _class_stats([r for r in results if r["class"] == c], slos)
        out[c]["slo_s"] = slos.get(c)
    fines = sorted({r.get("fine") for r in results if r.get("fine") and r.get("fine") != r["class"]})
    if fines:
        out["_fine"] = {f: dict(_class_stats([r for r in results if r.get("fine") == f], slos), slo_s=slos.get(f))
                        for f in fines}
        out["_all"] = _class_stats(results, slos)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", choices=["qwen", "bagel"], required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--pools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nonce", type=int, default=0)
    ap.add_argument("--slo", type=str, required=True, help='json {"text":1,"audio":10}')
    ap.add_argument("--timeout", type=str, default='{"text":60,"audio":120,"image":120}')
    ap.add_argument("--closed", type=int, default=0)
    a = ap.parse_args()
    trace = [json.loads(x) for x in a.trace.read_text().splitlines() if x.strip()]
    pools = {}
    if any("audio_in" in t for t in trace):
        pools["librispeech"] = load_pool(a.pools / "librispeech.jsonl")
    if any("image_in" in t for t in trace):
        pools["food101"] = load_pool(a.pools / "food101.jsonl")
    if any("video_in" in t for t in trace):
        pools["video"] = load_pool(a.pools / "video.jsonl")
    slos = json.loads(a.slo)
    t0, results = asyncio.run(replay(a.url, a.model, trace, a.nonce, pools, json.loads(a.timeout), a.out,
                                     a.closed))
    classes = ["text", LONG[a.model]]
    print(json.dumps({"t0_wall": t0, "summary": summarize(results, slos, classes)}))


if __name__ == "__main__":
    main()
