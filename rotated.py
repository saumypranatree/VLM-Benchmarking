"""Run the same benchmark on the rotated copies and compare with the upright originals.

Your labels are turned by the same angle as each image, so no new labelling is needed.
Writes results/rotated/. Run after results/norm_prompt exists:

    docker compose run --rm notebook python rotated.py
"""
import json, statistics
from pathlib import Path
from PIL import Image, ImageChops, ImageStat
import report                                      # load(), match(), iou()

ROTATED = Path("images_benchmarking/rotated/iloveimg-rotateed")
OUT, BASE = Path("results/rotated"), Path("results/norm_prompt")
TURNS = {"0": None, "90cw": Image.ROTATE_270, "180": Image.ROTATE_180, "90ccw": Image.ROTATE_90}


def turn_box(box, angle, w, h):
    """Move a box in a w x h image to where it lands after the image is turned."""
    x1, y1, x2, y2 = box
    if angle == "90cw":
        return [h - y2, x1, h - y1, x2]
    if angle == "90ccw":
        return [y1, w - x2, y2, w - x1]
    if angle == "180":
        return [w - x2, h - y2, w - x1, h - y1]
    return box


def which_turn(original, rotated):
    """Find the angle by trying all four and keeping the closest match."""
    a, b = original.resize((128, 128)), rotated.resize((128, 128))
    def difference(t):
        c = a if t is None else a.transpose(t)
        return sum(ImageStat.Stat(ImageChops.difference(c, b)).mean)
    return min(TURNS, key=lambda k: difference(TURNS[k]))


def notebook():
    """Load the settings, prompts and functions straight from the benchmark notebook."""
    nb = json.load(open("qwen38_benchmark.ipynb"))
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    g = {}
    for s in src[:5]:
        exec(s.replace("from IPython.display import display", "display = lambda *a: None"), g)
    exec(src[5].split("TEST_IMAGE = 0")[0], g)
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = notebook()
    settings = json.loads((BASE / "settings.json").read_text())
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2))
    g["COORDS"], g["OPTIONS"], g["MAX_SIDE"] = settings["coords"], settings["options"], settings["max_side"]

    stems = sorted((p.stem for p in ROTATED.glob("*.png")), key=int)
    for stem in stems:                              # 1) run the model on every rotated image
        rec, comps, text, obj, overlay = g["run_one"](ROTATED / f"{stem}.png")
        (OUT / f"{stem}.json").write_text(json.dumps({"record": rec, "raw_answer": text, "parsed": obj}, indent=2))
        overlay.save(OUT / f"{stem}_boxes.jpg", quality=90)
        print(f"{stem}.png done: {len(comps)} boxes, {rec['total_s']} s", flush=True)

    rows, total = [], {"up": [0, 0, 0], "rot": [0, 0, 0]}
    for stem in stems:                              # 2) score upright and rotated side by side
        report.RES, report.IMAGES = BASE, Path("images_benchmarking")
        im, truth, pred, rec = report.load(stem)
        data = json.loads((OUT / f"{stem}.json").read_text())
        with Image.open(ROTATED / f"{stem}.png") as f:
            rim = report.ImageOps.exif_transpose(f).convert("RGB")
        angle = which_turn(im, rim)
        w, h = rim.size
        rpred = []
        for c in (data["parsed"] or {}).get("components") or []:
            b = c.get("bbox") if isinstance(c, dict) else None
            if isinstance(b, list) and len(b) == 4:
                rpred.append({"box": [b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000],
                              "id": str(c.get("component_id")), "type": str(c.get("type")), "text": c.get("label_text")})
        rtruth = [turn_box(t, angle, *im.size) for t in truth]
        m, rm = report.match(truth, pred, 0.5), report.match(rtruth, rpred, 0.5)
        # do the two runs find the same things? turn the upright boxes and match them to the rotated ones
        turned = [turn_box(p["box"], angle, *im.size) for p in pred]
        same = report.match(turned, rpred, 0.5)
        for key, hit, n in (("up", len(m), len(pred)), ("rot", len(rm), len(rpred))):
            total[key][0] += hit; total[key][1] += n; total[key][2] += len(truth)
        report.draw(rim, rtruth, rpred, rm, tags=True).save(OUT / f"{stem}_vs_truth.jpg", quality=90)
        rows.append({"image": f"{stem}.png", "rotation": angle, "yours": len(truth),
                     "boxes_upright": len(pred), "boxes_rotated": len(rpred),
                     "hits_upright": len(m), "hits_rotated": len(rm),
                     "boxes_in_both": len(same),
                     "same_type_in_both": sum(1 for i, j, _ in same if pred[i]["type"] == rpred[j]["type"]),
                     "texts_upright": sorted(str(p["text"]) for p in pred if p["text"] not in (None, "", "null")),
                     "texts_rotated": sorted(str(p["text"]) for p in rpred if p["text"] not in (None, "", "null")),
                     "seconds_upright": rec["total_s"], "seconds_rotated": data["record"]["total_s"]})

    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison.csv", index=False)
    print(table.drop(columns=["texts_upright", "texts_rotated"]).to_string(index=False))
    for r in rows:
        if r["rotation"] != "0" and (r["texts_upright"] or r["texts_rotated"]):
            print(r["image"], "\n   upright:", r["texts_upright"], "\n   rotated:", r["texts_rotated"])
    groups = {"all": rows, "turned only": [r for r in rows if r["rotation"] != "0"],
              "unchanged": [r for r in rows if r["rotation"] == "0"]}
    for name, rs in groups.items():
        for key in ("upright", "rotated"):
            hit = sum(r[f"hits_{key}"] for r in rs); n = sum(r[f"boxes_{key}"] for r in rs); t = sum(r["yours"] for r in rs)
            print(f"{name:>11} {key:>8}: hits={hit}/{t} boxes={n} precision={hit / n:.3f} recall={hit / t:.3f} "
                  f"f1={2 * hit / (n + t):.3f}")


if __name__ == "__main__":
    main()
