"""Can a VLM answer in under 1 second? Time and score several model / image size / prompt setups.

    docker compose run --rm notebook python speed.py
"""
import base64, csv, io, json, statistics, time
from pathlib import Path
import requests
from PIL import Image, ImageOps
import report                                   # reuses match()

URL, OUT = "http://127.0.0.1:11434", Path("results/speed")
BIG, SMALL = "qwen3.8:27b", "qwen3-vl:4b-instruct-q8_0"

SHORT = ("Detect the electrical devices in this electrical panel photo: breakers, contactors, relays, "
         "terminal rows, circuit boards. Coordinates are 0-1000 on both axes. Do not list wires, busbars or "
         'text labels. Return ONLY compact JSON: {"b":[[x1,y1,x2,y2],...]} with at most 15 boxes.')

SETUPS = [("4B, 1536 px, full prompt", SMALL, 1536, "full"),
          ("4B,  768 px, full prompt", SMALL, 768, "full"),
          ("4B,  768 px, short prompt", SMALL, 768, "short"),
          ("4B,  512 px, short prompt", SMALL, 512, "short"),
          ("27B, 768 px, short prompt", BIG, 768, "short")]


def prompts():
    base = json.loads(Path("results/norm_prompt/settings.json").read_text())
    nb = json.load(open("qwen38_benchmark.ipynb"))
    src = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("SYSTEM_PROMPT ="))
    ns = {}
    exec(src.split("if COORDS")[0], ns)
    system = ns["SYSTEM_PROMPT"].replace("Coordinates: absolute pixels of the image you are given,",
                                         "Coordinates: normalized to a 0-1000 scale on both axes (NOT pixels),")
    return system, ns["USER_TEMPLATE"], base["options"]


def parse_boxes(text):
    """Accept both answer shapes; return 0-1000 boxes."""
    try:
        obj = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    items = obj.get("b") if "b" in obj else [c.get("bbox") for c in obj.get("components") or [] if isinstance(c, dict)]
    return [b for b in items or [] if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)]


def truth_boxes(stem):
    out = []
    for line in (report.TRUTH / f"{stem}.txt").read_text().splitlines():
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            out.append([1000 * (cx - w / 2), 1000 * (cy - h / 2), 1000 * (cx + w / 2), 1000 * (cy + h / 2)])
    return out                                   # IoU is unchanged by scaling each axis, so 0-1000 is fine


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    system, template, options = prompts()
    paths = sorted(Path("images_benchmarking").glob("*.png"), key=lambda p: int(p.stem))
    summary, detail = [], []
    for name, model, side, style in SETUPS:
        requests.post(f"{URL}/api/generate", timeout=1800, json={"model": model, "keep_alive": "10m",
                      "options": {"num_ctx": options["num_ctx"]}}).raise_for_status()
        hits = boxes = truths = broken = 0
        times = []
        for p in paths:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((side, side), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode()
            if style == "full":
                user = template.replace("<<NAME>>", p.name).replace("<<W>>", str(im.width)).replace("<<H>>", str(im.height))
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user, "images": [b64]}]
            else:
                messages = [{"role": "user", "content": SHORT, "images": [b64]}]
            start = time.perf_counter()
            r = requests.post(f"{URL}/api/chat", timeout=600, json={"model": model, "messages": messages,
                              "stream": False, "think": False, "keep_alive": "10m", "options": options})
            took = time.perf_counter() - start
            d = r.json()
            error = "" if r.ok else str(d.get("error", r.status_code))[:200]      # a failed answer counts, run goes on
            pred = None if error else parse_boxes(d["message"]["content"])
            truth = truth_boxes(p.stem)
            broken += pred is None
            pred = pred or []
            n = len(report.match(truth, [{"box": b} for b in pred], 0.5))
            hits += n; boxes += len(pred); truths += len(truth); times.append(took)
            detail.append({"setup": name, "image": p.name, "seconds": round(took, 2), "boxes": len(pred), "hits": n,
                           "input_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count"), "error": error})
            with open(OUT / "per_image.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=detail[0]); w.writeheader(); w.writerows(detail)
            if error:
                print(f"{name} {p.name}: {error}", flush=True)
        row = {"setup": name, "median_s": round(statistics.median(times), 2), "fastest_s": round(min(times), 2),
               "slowest_s": round(max(times), 2), "images_under_1s": sum(t < 1 for t in times),
               "hits": f"{hits}/{truths}", "recall": round(hits / truths, 3),
               "precision": round(hits / boxes, 3) if boxes else 0, "unreadable_answers": broken}
        summary.append(row)
        print(row, flush=True)
        with open(OUT / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=summary[0]); w.writeheader(); w.writerows(summary)


if __name__ == "__main__":
    main()
