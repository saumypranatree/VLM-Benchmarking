"""Second pass: show the model each box it proposed and ask whether it really is one device.

Reads results/norm_prompt/, writes results/verified/. Your labels are NOT shown to the model.

    docker compose run --rm notebook python verify.py
"""
import json, time
from pathlib import Path
import requests
from PIL import Image, ImageDraw
import report                      # reuses load(), match() and crop geometry

SOURCE, TARGET = Path("results/norm_prompt"), Path("results/verified")
PAD = 0.25                         # extra surroundings around the box, as a fraction of its size
TYPES = ["terminal_block", "mcb", "circuit_breaker", "contactor", "spd", "relay", "pcb",
         "switch_disconnector", "connector", "cable_duct", "other", "not_a_component"]

QUESTION = ("This is a close-up from a photo of an electrical panel. Judge ONLY what is inside the red rectangle. "
            "Answer is_component=true if the rectangle tightly frames an electrical component: a whole device, "
            "or one continuous row of terminals, circuit board, connector or cable duct. "
            "Answer is_component=false if it frames only wires, busbars, a blank surface, a text label, "
            "or an arbitrary piece of a larger object. Also give the type, or not_a_component.")

SCHEMA = {"type": "object", "required": ["is_component", "type"],
          "properties": {"is_component": {"type": "boolean"}, "type": {"type": "string", "enum": TYPES}}}


def close_up(im, box):
    """Crop the box plus some surroundings, outline the box in red, and size it for the model."""
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
    left, top = max(0, int(x1 - px)), max(0, int(y1 - py))
    right, bottom = min(im.width, int(x2 + px)), min(im.height, int(y2 + py))
    out = im.crop((left, top, right, bottom))
    k = 640 / max(out.size)
    out = out.resize((max(32, round(out.width * k)), max(32, round(out.height * k))), Image.LANCZOS)
    ImageDraw.Draw(out).rectangle([(x1 - left) * k, (y1 - top) * k, (x2 - left) * k, (y2 - top) * k],
                                  outline=(255, 0, 0), width=3)
    return out


def ask(picture, model, stats):
    import base64, io
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    r = requests.post("http://127.0.0.1:11434/api/chat", timeout=600, json={
        "model": model, "stream": False, "think": False, "keep_alive": "30m", "format": SCHEMA,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 200},
        "messages": [{"role": "user", "content": QUESTION, "images": [base64.b64encode(buf.getvalue()).decode()]}]})
    r.raise_for_status()
    d = r.json()
    for key in ("prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration"):
        stats[key] = stats.get(key, 0) + d.get(key, 0)
    return json.loads(d["message"]["content"])


def valid(box):
    return box[2] - box[0] > 1 and box[3] - box[1] > 1


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    settings = json.loads((SOURCE / "settings.json").read_text())
    (TARGET / "settings.json").write_text(json.dumps({**settings, "second_pass": QUESTION, "pad": PAD}, indent=2))
    report.RES = SOURCE
    totals = {"before": [0, 0, 0], "after": [0, 0, 0]}          # hits, model boxes, your boxes
    rows, seconds, calls = [], 0.0, 0
    for stem in sorted((p.stem for p in report.IMAGES.glob("*.png")), key=int):
        im, truth, pred, _ = report.load(stem)
        data = json.loads((SOURCE / f"{stem}.json").read_text())
        start, stats = time.time(), {}
        verdicts = [ask(close_up(im, p["box"]), settings["model"], stats) if valid(p["box"]) else
                    {"is_component": False, "type": "not_a_component"} for p in pred]
        took = time.time() - start
        seconds += took
        data["second_pass"] = {"seconds": round(took, 2), "calls": sum(valid(p["box"]) for p in pred),
                               "input_tokens": stats.get("prompt_eval_count", 0),
                               "output_tokens": stats.get("eval_count", 0),
                               "input_s": round(stats.get("prompt_eval_duration", 0) / 1e9, 2),
                               "output_s": round(stats.get("eval_duration", 0) / 1e9, 2)}
        calls += len(pred)
        keep = [v["is_component"] and v["type"] != "not_a_component" for v in verdicts]
        kept = [p for p, k in zip(pred, keep) if k]

        # same order as report.load(), which only returns well-formed boxes
        comps = [c for c in data["parsed"]["components"]
                 if isinstance(c, dict) and isinstance(c.get("bbox"), list) and len(c["bbox"]) == 4]
        data["parsed"]["components"] = [c for c, k in zip(comps, keep) if k]
        data["verdicts"] = [{**v, "component_id": c.get("component_id"), "kept": k}
                            for c, v, k in zip(comps, verdicts, keep)]
        (TARGET / f"{stem}.json").write_text(json.dumps(data, indent=2))

        before, after = len(report.match(truth, pred, 0.5)), len(report.match(truth, kept, 0.5))
        for name, hit, n in (("before", before, len(pred)), ("after", after, len(kept))):
            totals[name][0] += hit; totals[name][1] += n; totals[name][2] += len(truth)
        report.draw(im, truth, kept, report.match(truth, kept, 0.5), tags=True).save(TARGET / f"{stem}_vs_truth.jpg", quality=90)
        rows.append(f"{stem + '.png':>7}  yours={len(truth):>2}  boxes {len(pred):>2} -> {len(kept):>2}  hits {before:>2} -> {after:>2}")
        print(rows[-1], flush=True)

    lines = rows + [""]
    for name, (hit, n, t) in totals.items():
        lines.append(f"{name:>6}: hits={hit} boxes={n} precision={hit / n:.3f} recall={hit / t:.3f} f1={2 * hit / (n + t):.3f}")
    lines.append(f"second pass: {calls} extra calls, {seconds:.0f} s in total, {seconds / 15:.1f} s per image")
    (TARGET / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
