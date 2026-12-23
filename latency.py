"""Latency benchmark of the first pass (same model, prompt and settings as results/norm_prompt).

Every image is timed ROUNDS times. The loop goes over all images before repeating, so two calls in a
row never share an image and Ollama cannot reuse the previous image from its cache.

    docker compose run --rm notebook python latency.py
"""
import base64, csv, io, json, statistics, time
from pathlib import Path
import requests
from PIL import Image, ImageOps

URL = "http://127.0.0.1:11434"
SOURCE, OUT = Path("results/norm_prompt"), Path("results/latency")
ROUNDS = 3


def prompts():
    """Take the exact prompts from the notebook, so this cannot drift from the benchmark."""
    nb = json.load(open("qwen38_benchmark.ipynb"))
    src = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("SYSTEM_PROMPT ="))
    ns = {}
    exec(src.split("if COORDS")[0], ns)
    system = ns["SYSTEM_PROMPT"].replace("Coordinates: absolute pixels of the image you are given,",
                                         "Coordinates: normalized to a 0-1000 scale on both axes (NOT pixels),")
    return system, ns["user_prompt"] if "user_prompt" in ns else None, ns["USER_TEMPLATE"]


def prepare(path, max_side):
    """Client-side work before the request: decode, rotate, resize, PNG, base64."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    k = min(1.0, max_side / max(im.size))
    if k < 1.0:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), im.size


def one_call(path, settings, system, template):
    t0 = time.perf_counter()
    b64, (w, h) = prepare(path, settings["max_side"])
    t1 = time.perf_counter()
    user = template.replace("<<NAME>>", path.name).replace("<<W>>", str(w)).replace("<<H>>", str(h))
    body = {"model": settings["model"], "stream": True, "think": False, "keep_alive": "30m",
            "options": settings["options"],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user, "images": [b64]}]}
    first, last = None, {}
    with requests.post(f"{URL}/api/chat", json=body, stream=True, timeout=1800) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            last = json.loads(line)
            if first is None and last.get("message", {}).get("content"):
                first = time.perf_counter()
    t2 = time.perf_counter()
    ns = 1e9
    return {"image": path.name, "sent": f"{w}x{h}",
            "prep_s": t1 - t0, "ttft_s": first - t1, "request_s": t2 - t1, "end_to_end_s": t2 - t0,
            "input_s": last["prompt_eval_duration"] / ns, "output_s": last["eval_duration"] / ns,
            "input_tokens": last["prompt_eval_count"], "output_tokens": last["eval_count"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    settings = json.loads((SOURCE / "settings.json").read_text())
    system, _, template = prompts()
    paths = sorted(Path("images_benchmarking").glob("*.png"), key=lambda p: int(p.stem))

    # cold start: unload the model, then time loading it again
    requests.post(f"{URL}/api/generate", json={"model": settings["model"], "keep_alive": 0}, timeout=600)
    time.sleep(10)
    t = time.perf_counter()
    requests.post(f"{URL}/api/generate", timeout=1800, json={"model": settings["model"], "keep_alive": "30m",
                  "options": {"num_ctx": settings["options"]["num_ctx"]}}).raise_for_status()
    cold = time.perf_counter() - t
    print(f"cold model load: {cold:.1f} s", flush=True)

    rows = []
    for n in range(1, ROUNDS + 1):
        for p in paths:
            row = {"round": n, **one_call(p, settings, system, template)}
            rows.append(row)
            print(f"round {n} {p.name:>7} end_to_end={row['end_to_end_s']:.2f}s ttft={row['ttft_s']:.2f}s "
                  f"input={row['input_s']:.2f}s output={row['output_s']:.2f}s", flush=True)

    with open(OUT / "latency_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (OUT / "latency_info.json").write_text(json.dumps({"cold_load_s": round(cold, 2), "rounds": ROUNDS}))

main()
