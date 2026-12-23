"""Build the PDF benchmark report from saved results. The model is NOT run again.

Needs results from verify.py (second pass) and latency.py (timings).

    docker compose run --rm notebook python report.py            # report on results/norm_prompt
"""
import csv, json, statistics, sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

RUN = sys.argv[1] if len(sys.argv) > 1 else "norm_prompt"
IMAGES = Path("images_benchmarking")
TRUTH = IMAGES / "images_with_annotation/annotated_images/labels"
RES = Path("results") / RUN
WORK = RES / "report_files"          # pictures used by the PDF, including every crop
CROPS = RES / "crops"
THRESHOLD = 0.5
EXAMPLE = "13"                       # image used to explain IoU, precision and recall
GREEN, RED, BLUE, PINK = (0, 180, 0), (230, 0, 0), (0, 90, 255), (230, 0, 230)


# ---------- geometry and matching (same logic as notebook section 10) ----------
def area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

def iou(a, b):
    inter = overlap(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0

def match(truth, pred, threshold):
    pairs = sorted(((iou(t, p["box"]), i, j) for i, t in enumerate(truth) for j, p in enumerate(pred)), reverse=True)
    used_t, used_p, out = set(), set(), []
    for v, i, j in pairs:
        if v >= threshold and i not in used_t and j not in used_p:
            used_t.add(i); used_p.add(j); out.append((i, j, v))
    return out


# ---------- loading ----------
def load(stem):
    """All boxes are returned in pixels of the upright ORIGINAL image, so crops keep full detail."""
    with Image.open(IMAGES / f"{stem}.png") as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    data = json.loads((RES / f"{stem}.json").read_text())
    settings = json.loads((RES / "settings.json").read_text())
    coords = settings.get("coords") or settings.get("bbox_mode")
    sent_w, sent_h = data["record"]["sent_size"]
    sx, sy = (w / 1000, h / 1000) if coords == "norm1000" else (w / sent_w, h / sent_h)
    pred = []
    for c in (data["parsed"] or {}).get("components") or []:
        b = c.get("bbox") if isinstance(c, dict) else None
        if isinstance(b, list) and len(b) == 4:
            pred.append({"box": [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy],
                         "id": str(c.get("component_id")), "type": str(c.get("type")), "text": c.get("label_text")})
    truth = []
    for line in (TRUTH / f"{stem}.txt").read_text().splitlines():
        if line.strip():
            _, cx, cy, bw, bh = map(float, line.split())
            truth.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return im, truth, pred, data["record"]


# ---------- pictures ----------
def draw(im, truth, pred, matches, tags=False):
    scale = 1400 / max(im.size)
    out = im.resize((round(im.width * scale), round(im.height * scale)))
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=26)
    hit_t, hit_p = {i for i, _, _ in matches}, {j for _, j, _ in matches}

    def box(b, colour, tag, at_bottom):
        r = [b[0] * scale, b[1] * scale, max(b[0], b[2]) * scale, max(b[1], b[3]) * scale]
        d.rectangle(r, outline=colour, width=5)
        if tags:
            pos = (r[0] + 8, r[3] - 36 if at_bottom else r[1] + 8)
            d.rectangle(d.textbbox(pos, tag, font=font), fill=colour)
            d.text(pos, tag, fill="white", font=font)

    for j, p in enumerate(pred):
        box(p["box"], BLUE if j in hit_p else PINK, f"M{j + 1}", True)
    for i, t in enumerate(truth):
        box(t, GREEN if i in hit_t else RED, f"Y{i + 1}", False)
    return out

def save(picture, name, max_side=1400):
    picture = picture.copy()
    picture.thumbnail((max_side, max_side))
    path = WORK / name
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path, quality=88)
    return path

def crop(im, b):
    x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
    x2, y2 = min(im.width, int(b[2])), min(im.height, int(b[3]))
    return im.crop((x1, y1, x2, y2)) if x2 - x1 > 1 and y2 - y1 > 1 else None

def fit(path, max_w, max_h):
    with Image.open(path) as im:
        w, h = im.size
    k = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * k, height=h * k)


# ---------- PDF helpers ----------
styles = getSampleStyleSheet()
H1, H2, H3, BODY = styles["Title"], styles["Heading2"], styles["Heading3"], styles["BodyText"]
SMALL = styles["BodyText"].clone("small", fontSize=7.5, leading=9)
MONO = styles["Code"].clone("mono", fontSize=7.5, leading=9, leftIndent=0)
WIDTH = A4[0] - 30 * mm

def P(text, style=BODY):
    return Paragraph(text, style)

def table(rows, widths=None):
    t = Table([[P(str(c), SMALL) for c in r] for r in rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f2")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t

def grid(cells, columns=4):
    """cells = list of (picture path, caption)."""
    w = WIDTH / columns
    items = [[fit(p, w - 8, 38 * mm), P(c, SMALL)] for p, c in cells]
    rows = [items[i:i + columns] for i in range(0, len(items), columns)]
    rows[-1] += [""] * (columns - len(rows[-1]))
    t = Table(rows, colWidths=[w] * columns, hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t

def ratio(a, b):
    return a / b if b else 0.0

def verify_question():
    return json.loads(Path("results/verified/settings.json").read_text())["second_pass"]


# ---------- second pass and latency ----------
VERIFIED, LATENCY = Path("results/verified"), Path("results/latency")

def load_latency():
    """Per image: median, fastest and slowest of the repeated runs."""
    runs = list(csv.DictReader(open(LATENCY / "latency_runs.csv")))
    for r in runs:
        for k, v in r.items():
            if k not in ("image", "sent"):
                r[k] = float(v)
    per = {}
    for name in dict.fromkeys(r["image"] for r in runs):
        mine = [r for r in runs if r["image"] == name]
        m = {k: statistics.median(r[k] for r in mine) for k in mine[0] if k not in ("image", "sent", "round")}
        m["sent"] = mine[0]["sent"]
        m["fastest"], m["slowest"] = min(r["end_to_end_s"] for r in mine), max(r["end_to_end_s"] for r in mine)
        m["output_tok_per_s"] = statistics.median(r["output_tokens"] / r["output_s"] for r in mine)
        per[name[:-4]] = m
    return runs, per, json.loads((LATENCY / "latency_info.json").read_text())

def percentile(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

def chart(stems, per, second):
    """Stacked bars: where the time goes for each image."""
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.shapes import Drawing, String
    series = [("preparing the image", "#999999", [per[s]["prep_s"] for s in stems]),
              ("model reads input", "#4c78a8", [per[s]["input_s"] for s in stems]),
              ("model writes answer", "#f58518", [per[s]["output_s"] for s in stems]),
              ("second pass", "#b279a2", [second[s]["seconds"] for s in stems])]
    d = Drawing(WIDTH, 230)
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = 30, 45, WIDTH - 40, 170
    c.data = [v for _, _, v in series]
    c.categoryAxis.categoryNames = [f"{s}.png" for s in stems]
    c.categoryAxis.labels.fontSize = 6.5
    c.categoryAxis.style = "stacked"
    c.valueAxis.valueMin = 0
    for i, (_, colour, _) in enumerate(series):
        c.bars[i].fillColor = colors.HexColor(colour)
        c.bars[i].strokeColor = None
    legend = Legend()
    legend.x, legend.y, legend.fontSize, legend.alignment = 30, 22, 7.5, "right"
    legend.columnMaximum, legend.deltax = 1, 115
    legend.colorNamePairs = [(colors.HexColor(col), name) for name, col, _ in series]
    d.add(c); d.add(legend); d.add(String(0, 220, "seconds", fontSize=7.5))
    return d


# ---------- full metrics and rotation ----------
ROT = Path("results/rotated")

def metrics(truth, pred, threshold):
    m = match(truth, pred, threshold)
    tp = len(m)
    fp, fn = len(pred) - tp, len(truth) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "p": ratio(tp, tp + fp), "r": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(sum(v for _, _, v in m), tp)}

def pooled(items, threshold):
    """Totals over several images; items = list of (truth, pred)."""
    each = [metrics(t, p, threshold) for t, p in items]
    tp, fp, fn = (sum(e[k] for e in each) for k in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn, "p": ratio(tp, tp + fp), "r": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(sum(e["iou"] * e["tp"] for e in each), tp)}

def cells_of(m):
    return [m["tp"], m["fp"], m["fn"], f"{m['p']:.2f}", f"{m['r']:.2f}", f"{m['f1']:.2f}", f"{m['iou']:.2f}" if m["tp"] else "-"]

def load_rotated(stems, data):
    """Rotated run: model boxes and your turned boxes, in pixels of the rotated image."""
    import rotated
    out = {}
    for s in stems:
        im = data[s][0]
        with Image.open(rotated.ROTATED / f"{s}.png") as f:
            rim = ImageOps.exif_transpose(f).convert("RGB")
        angle = rotated.which_turn(im, rim)
        d = json.loads((ROT / f"{s}.json").read_text())
        w, h = rim.size
        pred = []
        for c in (d["parsed"] or {}).get("components") or []:
            b = c.get("bbox") if isinstance(c, dict) else None
            if isinstance(b, list) and len(b) == 4:
                pred.append({"box": [b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000],
                             "id": str(c.get("component_id")), "type": str(c.get("type")), "text": c.get("label_text")})
        truth = [rotated.turn_box(t, angle, *im.size) for t in data[s][1]]
        out[s] = {"im": rim, "angle": angle, "truth": truth, "pred": pred, "record": d["record"]}
    return out

def metric_sections(stems, data, after, lat, second):
    head = ["TP", "FP", "FN", "Precision", "Recall", "F1", "Mean IoU"]
    rot = load_rotated(stems, data)
    story = [P("7. All accuracy metrics", H2),
             P("TP = hits, FP = model boxes with no match, FN = labelled boxes not found. Mean IoU is over the hits only."),
             ]
    versions = {"Upright, first pass": {s: (data[s][1], data[s][2]) for s in stems},
                "Upright, with second pass": {s: (data[s][1], after[s]) for s in stems},
                "Rotated set, first pass": {s: (rot[s]["truth"], rot[s]["pred"]) for s in stems}}
    rows = [["Version", "IoU"] + head]
    for name, v in versions.items():
        for t in (0.5, 0.3):
            rows.append([name, t] + cells_of(pooled(v.values(), t)))
    story += [P("Totals over all images", H3), table(rows, [45 * mm, 12 * mm] + [17 * mm] * 7)]
    for name, v in versions.items():
        for t in (0.5, 0.3):
            rows = [["Image", "Labelled", "Model"] + head]
            for s in stems:
                rows.append([f"{s}.png", len(v[s][0]), len(v[s][1])] + cells_of(metrics(*v[s], t)))
            story += [P(f"{name}, IoU {t}", H3), table(rows)]

    story += [P("Output rule checks, first pass", H3),
              P("Whether the answer followed the instructions. 'extracted' means the JSON had extra text or code fences "
                "around it although the prompt forbids that.")]
    rows = [["Image", "JSON", "Stopped because", "Items", "Bad boxes", "Bad types", "Duplicates", "Over 20", "Labels read"]]
    for s in stems:
        r = data[s][3]
        rows.append([f"{s}.png"] + [r[k] for k in ("json", "done_reason", "components", "bad_boxes", "bad_types",
                                                     "duplicates", "over_limit", "labels_read")])
    story.append(table(rows))

    # --- rotation ---
    turned = [s for s in stems if rot[s]["angle"] != "0"]
    same = [s for s in stems if rot[s]["angle"] == "0"]
    names = {"0": "none", "90cw": "90 clockwise", "90ccw": "90 anticlockwise", "180": "180"}
    story += [PageBreak(), P("8. Rotated images", H2),
              P(f"The same {len(stems)} photos were supplied again, {len(turned)} of them turned. The labels were turned "
                f"by the same angle. The {len(same)} unturned images act as a control.")]
    rows = [["Group (IoU 0.5)", "Version"] + head]
    for label, group in (("Turned images", turned), ("Unturned (control)", same)):
        for version, items in (("upright", [(data[s][1], data[s][2]) for s in group]),
                               ("rotated set", [(rot[s]["truth"], rot[s]["pred"]) for s in group])):
            rows.append([label, version] + cells_of(pooled(items, 0.5)))
    for angle in ("90ccw", "90cw", "180"):
        group = [s for s in stems if rot[s]["angle"] == angle]
        for version, items in (("upright", [(data[s][1], data[s][2]) for s in group]),
                               ("rotated set", [(rot[s]["truth"], rot[s]["pred"]) for s in group])):
            rows.append([f"{names[angle]}: images {', '.join(group)}", version] + cells_of(pooled(items, 0.5)))
    story += [table(rows, [42 * mm, 20 * mm] + [16 * mm] * 7), P("Per image", H3)]
    compare = {r["image"]: r for r in csv.DictReader(open(ROT / "comparison.csv"))}
    rows = [["Image", "Turn", "Labelled", "Boxes up / rot", "Hits up / rot", "Recall up / rot",
             "Found in both", "Same type", "Seconds up / rot"]]
    for s in stems:
        c, n = compare[f"{s}.png"], len(data[s][1])
        rows.append([f"{s}.png", names[rot[s]["angle"]], n, f"{c['boxes_upright']} / {c['boxes_rotated']}",
                     f"{c['hits_upright']} / {c['hits_rotated']}",
                     f"{ratio(int(c['hits_upright']), n):.2f} / {ratio(int(c['hits_rotated']), n):.2f}",
                     c["boxes_in_both"], c["same_type_in_both"],
                     f"{float(c['seconds_upright']):.1f} / {float(c['seconds_rotated']):.1f}"])
    story += [table(rows), P("The rotated set was timed once per image, so its times are less reliable than section 4."),
              P("Printed text on turned images", H3),
              P("Checked by eye on 4.png turned 180 degrees: labels such as M01, M07 and Y0P were reported, but the "
                "breakers there read MCB2, MCB1 and MCB9. The model made text up although the prompt says never to guess.")]
    rows = [["Image", "Read when upright", "Read when turned"]]
    for s in turned:
        c = compare[f"{s}.png"]
        rows.append([f"{s}.png", escape(c["texts_upright"]), escape(c["texts_rotated"])])
    story += [table(rows, [20 * mm, 75 * mm, 80 * mm])]
    for s in turned:
        up_m = match(data[s][1], data[s][2], 0.5)
        r = rot[s]
        rm = match(r["truth"], r["pred"], 0.5)
        pair = [[P(f"Upright: {len(up_m)} of {len(data[s][1])} found", SMALL), P(f"Turned: {len(rm)} of {len(data[s][1])} found", SMALL)],
                [fit(save(draw(data[s][0], data[s][1], data[s][2], up_m, tags=True), f"{s}_up.jpg"), WIDTH / 2 - 6, 95 * mm),
                 fit(save(draw(r["im"], r["truth"], r["pred"], rm, tags=True), f"{s}_rot.jpg"), WIDTH / 2 - 6, 95 * mm)]]
        story.append(KeepTogether([P(f"{s}.png, turned {names[r['angle']]}", H3),
                                   Table(pair, colWidths=[WIDTH / 2] * 2, style=[("VALIGN", (0, 0), (-1, -1), "TOP")])]))
    return story


# ---------- speed test ----------
def speed_section():
    import speed
    base = Path("results/speed")
    summary = list(csv.DictReader(open(base / "summary.csv")))
    detail = list(csv.DictReader(open(base / "per_image.csv")))
    names = [r["setup"] for r in summary]
    story = [P("9. Speed test: can a VLM answer in under 1 second?", H2),
             P("The target for use on a robotic arm is under 1 second per image, inspecting and reporting only. "
               "A smaller model, Qwen3-VL 4B (Q8), and the 27B were timed with smaller images and a much shorter prompt. "
               "<b>No setup reached 1 second for the typical image.</b> The one result under 1 s (7.png, 4B at 1536 px) "
               "was an empty answer of 6 tokens with no boxes, not a fast detection. Each image was run once per setup, so single "
               "times are less reliable than those in section 4."),
             table([["Setup", "Median s", "Fastest s", "Slowest s", "Images under 1 s", "Hits", "Recall", "Precision",
                     "Unreadable answers"]] +
                   [[r["setup"], r["median_s"], r["fastest_s"], r["slowest_s"], r["images_under_1s"], r["hits"],
                     r["recall"], r["precision"], r["unreadable_answers"]] for r in summary],
                   [44 * mm] + [17 * mm] * 8),
             Spacer(1, 6),
             P("The short prompt returns box positions only: <b>no component type and no printed text</b>. It was written "
               "for this test and measured on the same 15 images, so its recall may be optimistic on new images."),
             P("Short prompt", H3), Preformatted(__import__("textwrap").fill(speed.SHORT, 108), MONO),
             P("Where the time goes (4B)", H3),
             P("In a separate check on 4 images at 768 px, reading a new image took about 0.8 s (about 1,100 input "
               "tokens) and writing ran at about 25 tokens per second. A few components took about 2.5 s in total; a "
               "crowded panel took about 13 s. Shrinking the image did not reduce the input tokens."),
             P("What this means", H3),
             P("Because the arm only inspects and reports, it can capture an image, move on and let the model process "
               "it in the background. A strict 1-second limit is not met by full detection with a VLM in this setup. "
               "Asking one narrow question about a close-up might take about 1 s; this was not tested as a task.")]
    for title, key in (("Seconds per image", "seconds"), ("Labelled boxes found per image", "hits"),
                       ("Model boxes per image", "boxes"), ("Output tokens per image", "output_tokens")):
        rows = [["Image"] + names]
        for image in dict.fromkeys(r["image"] for r in detail):
            by = {r["setup"]: r for r in detail if r["image"] == image}
            rows.append([image] + [("failed" if by[n]["error"] else by[n][key]) if n in by else "-" for n in names])
        story += [P(title, H3), table(rows, [20 * mm] + [32 * mm] * len(names))]
    errors = [f"{r['setup']}, {r['image']}: {r['error']}" for r in detail if r["error"]]
    if errors:
        story.append(P("Failed answers (counted as finding nothing): " + escape("; ".join(errors))))
    return story


# ---------- build ----------
def main():
    stems = sorted((p.stem for p in IMAGES.glob("*.png")), key=int)
    data = {s: load(s) for s in stems}
    matches = {s: match(d[1], d[2], THRESHOLD) for s, d in data.items()}
    settings = json.loads((RES / "settings.json").read_text())
    summary = list(csv.DictReader(open("results/score_summary.csv")))
    runs, lat, info = load_latency()
    ver = {s: json.loads((VERIFIED / f"{s}.json").read_text()) for s in stems}
    second = {s: ver[s]["second_pass"] for s in stems}
    keep = {s: [v["kept"] for v in ver[s]["verdicts"]] for s in stems}
    after = {s: [p for p, k in zip(data[s][2], keep[s]) if k] for s in stems}
    after_m = {s: match(data[s][1], after[s], THRESHOLD) for s in stems}
    TP2, pred2 = sum(len(m) for m in after_m.values()), sum(len(a) for a in after.values())
    times = [r["end_to_end_s"] for r in runs]
    full = [lat[s]["end_to_end_s"] + second[s]["seconds"] for s in stems]
    speed = sum(r["output_tokens"] for r in runs) / sum(r["output_s"] for r in runs)
    TP = sum(len(m) for m in matches.values())
    truth_n = sum(len(d[1]) for d in data.values())
    pred_n = sum(len(d[2]) for d in data.values())
    precision, recall = ratio(TP, pred_n), ratio(TP, truth_n)

    story = [P("Component detection benchmark: qwen3.8:27b on LV panel images", H1),
             P(f"Model {escape(settings['model'])} (27.3B parameters, Q4_K_M), served by Ollama on an NVIDIA Thor device. "
               f"{len(stems)} images, {truth_n} hand-labelled boxes. Images were shrunk to at most "
               f"{settings['max_side']} px on the longest side, temperature 0, thinking off."),
             P("1. Result", H2),
             P(f"At an IoU threshold of {THRESHOLD} the model found <b>{TP} of {truth_n}</b> labelled boxes "
               f"(recall <b>{recall:.2f}</b>). It returned {pred_n} boxes, so precision is <b>{precision:.2f}</b>. "
               f"Median time per image for this first pass was <b>{statistics.median(times):.1f} s</b>, "
               f"with {speed:.1f} output tokens per second."),
             P(f"With the <b>second-pass check</b> (section 3): {pred2} boxes, precision <b>{ratio(TP2, pred2):.2f}</b>, "
               f"recall <b>{ratio(TP2, truth_n):.2f}</b>, median <b>{statistics.median(full):.1f} s</b> per image. "
               "The precision gain is partly flattering: some removed boxes are real parts that were not labelled."),
             P("<b>Rotated images</b> (section 8): on the 9 turned photos the model found far fewer labelled boxes than "
               "when they were upright. All accuracy metrics for every version are in section 7."),
             P("<b>Real-time use</b> (section 9): no tested setup, including the 4B model, reached the target of under "
               "1 second per image."),
             table([["Run", "IoU", "TP", "FP", "FN", "Precision", "Recall", "F1", "Mean IoU of hits"]] +
                   [[r["run"], r["IoU>="], r["TP"], r["FP"], r["FN"], r["precision"], r["recall"], r["f1"],
                     r["mean_IoU_of_matches"]] for r in summary]),
             Spacer(1, 6),
             P("<b>norm_prompt</b>: the prompt asks for coordinates on a 0-1000 scale. <b>baseline</b>: the prompt asks "
               "for pixels; the model then mixed pixels and 0-1000 between images, and all of them are read as pixels here."),
             P("Limits of these numbers", H3),
             P("Only box position is scored, not component type or printed text (the labels have one class). "
               "The labels cover selected parts, so a correct box on an unlabelled part counts as a false positive and "
               "precision is understated. One box around a row against one box per unit counts as a miss. "
               "The sample is small."),
             PageBreak()]

    # --- worked example ---
    im, truth, pred, _ = data[EXAMPLE]
    m = matches[EXAMPLE]
    story += [P(f"2. IoU, precision and recall, using image {EXAMPLE}.png", H2),
              P("Y boxes were labelled by hand. M boxes come from the model. Green: your box was found. "
                "Red: it was missed. Blue: model box that matched. Pink: model box with no match."),
              fit(save(draw(im, truth, pred, m, tags=True), "example.jpg"), WIDTH, 105 * mm),
              P("IoU (intersection over union)", H3),
              P("IoU = shared area of two boxes / total area they cover together. 1 is a perfect fit, 0 is no overlap. "
                f"A model box counts as a hit when IoU is at least {THRESHOLD}, and each box can be used only once.")]
    good_i, good_j, good_v = m[0]
    miss = next(i for i in range(len(truth)) if i not in {a for a, _, _ in m})
    miss_j = max(range(len(pred)), key=lambda j: iou(truth[miss], pred[j]["box"]))
    for label, i, j in (("A hit", good_i, good_j), ("A miss", miss, miss_j)):
        a, b = truth[i], pred[j]["box"]
        inter = overlap(a, b)
        union = area(a) + area(b) - inter
        story.append(P(f"<b>{label}: Y{i + 1} against M{j + 1}.</b> Your box {area(a) / 1e6:.2f} Mpx, model box "
                       f"{area(b) / 1e6:.2f} Mpx, shared {inter / 1e6:.2f} Mpx. IoU = {inter / 1e6:.2f} / "
                       f"({area(a) / 1e6:.2f} + {area(b) / 1e6:.2f} - {inter / 1e6:.2f}) = "
                       f"<b>{ratio(inter, union):.2f}</b>."))
    rows = [["Your box", "Best model box", "IoU", "Result"]]
    matched = {i: (j, v) for i, j, v in m}
    used = {j for _, j, _ in m}
    for i, t in enumerate(truth):
        if i in matched:
            j, v = matched[i]; result = "hit (TP)"
        else:
            j = max(range(len(pred)), key=lambda k: iou(t, pred[k]["box"])); v = iou(t, pred[j]["box"])
            result = "miss (FN)" + (" - that model box is already used" if j in used else "")
        rows.append([f"Y{i + 1}", f"M{j + 1}", f"{v:.2f}", result])
    tp, fp, fn = len(m), len(pred) - len(m), len(truth) - len(m)
    story += [Spacer(1, 6), table(rows, [25 * mm, 30 * mm, 18 * mm, 90 * mm]),
              P("Precision and recall", H3),
              P(f"TP (hits) = {tp}. FP (model boxes with no match) = {fp}. FN (your boxes not found) = {fn}."),
              P(f"<b>Precision</b> = TP / (TP + FP) = {tp} / {tp + fp} = <b>{ratio(tp, tp + fp):.2f}</b>: "
                "of the boxes the model drew, the share that are right."),
              P(f"<b>Recall</b> = TP / (TP + FN) = {tp} / {tp + fn} = <b>{ratio(tp, tp + fn):.2f}</b>: "
                "of the boxes you labelled, the share the model found."),
              PageBreak()]

    # --- second pass ---
    f1 = lambda hit, n: ratio(2 * hit, n + truth_n)
    story += [P("3. Second-pass check", H2),
              P("Each box from the first pass was cut out with some surroundings, outlined in red and shown to the same "
                "model, which was asked whether it really frames an electrical component. Rejected boxes were removed. "
                "The model did not see the hand-made labels. The check can only remove boxes; it cannot move or resize them."),
              table([["", "Model boxes", "Hits", "Precision", "Recall", "F1"],
                     ["First pass only", pred_n, TP, f"{precision:.3f}", f"{recall:.3f}", f"{f1(TP, pred_n):.3f}"],
                     ["With second pass", pred2, TP2, f"{ratio(TP2, pred2):.3f}", f"{ratio(TP2, truth_n):.3f}", f"{f1(TP2, pred2):.3f}"]]),
              Spacer(1, 8)]
    rows = [["Image", "Boxes before", "Boxes after", "Hits before", "Hits after", "Precision before", "Precision after", "Added time (s)"]]
    for s in stems:
        a, b, na, nb_ = len(data[s][2]), len(after[s]), len(matches[s]), len(after_m[s])
        rows.append([f"{s}.png", a, b, na, nb_, f"{ratio(na, a):.2f}", f"{ratio(nb_, b):.2f}", f"{second[s]['seconds']:.1f}"])
    story += [table(rows), P("Example: 5.png, before and after", H3),
              P("The first pass drew a regular grid of terminal blocks over the busbars.")]
    im5, truth5, pred5, _ = data["5"]
    story.append(Table([[fit(save(draw(im5, truth5, pred5, matches["5"]), "5_before.jpg"), WIDTH / 2 - 6, 70 * mm),
                         fit(save(draw(im5, truth5, after["5"], after_m["5"]), "5_after.jpg"), WIDTH / 2 - 6, 70 * mm)]],
                       colWidths=[WIDTH / 2] * 2))
    cells = []
    for s in stems:
        im_, _, pred_, _ = data[s]
        for p, k in zip(pred_, keep[s]):
            c = None if k else crop(im_, p["box"])
            if c:
                cells.append((save(c, f"{s}_removed_{p['id']}.jpg", 500), f"{s}.png {escape(p['id'])}<br/>was: {escape(p['type'])}"))
    story += [PageBreak(), P(f"All {len(cells)} removed boxes", H3),
              P("Reviewed by eye: many are correct removals (most of the grid on 5.png, the name plates on 1.png, wires). "
                "Some appear to be real parts, for example the contactors on 11.png, the relay block on 8.png and the red "
                "round part on 6.png. These losses do not show in the scores because the parts are not labelled."),
              grid(cells, 5), PageBreak()]

    # --- latency ---
    story += [P("4. Latency", H2),
              P(f"Each image was timed {info['rounds']} times ({len(runs)} runs), looping over all images so no call could "
                f"reuse the previous image from the cache. Reloading the model after unloading it took "
                f"<b>{info['cold_load_s']:.1f} s</b> (probably from the system's file cache, so a load after a reboot may be slower); "
                f"it is not included below. The second pass was timed once per image."),
              table([["Metric", "Meaning"],
                     ["Preparation", "decode, rotate, resize and encode the image, before the request"],
                     ["TTFT", "time to first token: from sending the request to the first piece of the answer"],
                     ["Input", "model processing the image and prompt (reported by Ollama)"],
                     ["Output", "model generating the answer (reported by Ollama)"],
                     ["Request", "whole call to Ollama, measured by the client"],
                     ["End-to-end", "preparation + request (first pass)"],
                     ["Full pipeline", "end-to-end + second pass"]], [35 * mm, WIDTH - 35 * mm]),
              P("Overall, first pass (seconds)", H3)]
    rows = [["Metric", "Mean", "Median", "95th percentile", "Fastest", "Slowest"]]
    for label, key in (("Preparation", "prep_s"), ("TTFT", "ttft_s"), ("Input", "input_s"), ("Output", "output_s"),
                       ("Request", "request_s"), ("End-to-end", "end_to_end_s")):
        v = [r[key] for r in runs]
        rows.append([label] + [f"{x:.2f}" for x in (statistics.mean(v), statistics.median(v), percentile(v, 0.95), min(v), max(v))])
    story += [table(rows), P("Where the time goes, per image", H3), chart(stems, lat, second), PageBreak(),
              P("Per image: time in seconds (median of the runs)", H3)]
    rows = [["Image", "Size sent", "Preparation", "TTFT", "Input", "Output", "Request", "End-to-end",
             "Fastest - slowest", "Second pass", "Full pipeline"]]
    for s in stems:
        r = lat[s]
        rows.append([f"{s}.png", r["sent"], f"{r['prep_s']:.2f}", f"{r['ttft_s']:.2f}", f"{r['input_s']:.2f}",
                     f"{r['output_s']:.2f}", f"{r['request_s']:.2f}", f"{r['end_to_end_s']:.2f}",
                     f"{r['fastest']:.2f} - {r['slowest']:.2f}", f"{second[s]['seconds']:.2f}",
                     f"{r['end_to_end_s'] + second[s]['seconds']:.2f}"])
    story += [table(rows), P("Per image: throughput and cost per box", H3)]
    rows = [["Image", "Input tokens", "Output tokens", "Input tokens/s", "Output tokens/s", "ms per output token",
             "Boxes", "Seconds per box", "Second-pass calls", "Seconds per call"]]
    for s in stems:
        r, n, calls = lat[s], len(data[s][2]), second[s]["calls"]
        rows.append([f"{s}.png", int(r["input_tokens"]), int(r["output_tokens"]), f"{ratio(r['input_tokens'], r['input_s']):.0f}",
                     f"{r['output_tok_per_s']:.1f}", f"{1000 / r['output_tok_per_s']:.1f}", n,
                     f"{ratio(r['request_s'], n):.2f}", calls, f"{ratio(second[s]['seconds'], calls):.2f}"])
    story += [table(rows), PageBreak()]
    with open(LATENCY / "latency_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "prep_s", "ttft_s", "input_s", "output_s", "request_s", "end_to_end_s", "fastest_s",
                    "slowest_s", "input_tokens", "output_tokens", "output_tok_per_s", "second_pass_s", "full_pipeline_s"])
        for s in stems:
            r = lat[s]
            w.writerow([f"{s}.png"] + [round(r[k], 3) for k in ("prep_s", "ttft_s", "input_s", "output_s", "request_s",
                        "end_to_end_s", "fastest", "slowest", "input_tokens", "output_tokens", "output_tok_per_s")] +
                       [second[s]["seconds"], round(r["end_to_end_s"] + second[s]["seconds"], 3)])

    # --- prompt (read from the notebook so it cannot drift) ---
    nb = json.load(open("qwen38_benchmark.ipynb"))
    source = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("SYSTEM_PROMPT ="))
    ns = {}
    exec(source.split("if COORDS")[0], ns)
    system = ns["SYSTEM_PROMPT"]
    if (settings.get("coords") == "norm1000"):
        system = system.replace("Coordinates: absolute pixels of the image you are given,",
                                "Coordinates: normalized to a 0-1000 scale on both axes (NOT pixels),")
    import textwrap
    wrap = lambda s: Preformatted("\n".join(textwrap.wrap(s, 108)), MONO)
    story += [P("5. Prompts used", H2), P("System prompt", H3), wrap(system),
              P("User prompt (name, width and height are filled in per image)", H3), wrap(ns["USER_TEMPLATE"]),
              P("Second-pass question (sent with each cut-out box)", H3), wrap(verify_question()),
              P("6. Per-image results", H2)]
    rows = [["Image", "Your boxes", "Model boxes", "Hits", "Precision", "Recall", "End-to-end (s)"]]
    for s in stems:
        _, t, p, record = data[s]
        n = len(matches[s])
        rows.append([f"{s}.png", len(t), len(p), n, f"{ratio(n, len(p)):.2f}", f"{ratio(n, len(t)):.2f}", f"{lat[s]['end_to_end_s']:.2f}"])
    story.append(table(rows))

    # --- per image pages with crops ---
    for s in stems:
        im, truth, pred, record = data[s]
        m = matches[s]
        n = len(m)
        story += [PageBreak(), P(f"{s}.png: {n} of {len(truth)} labelled boxes found", H2),
                  P(f"{len(pred)} model boxes. Precision {ratio(n, len(pred)):.2f}, recall {ratio(n, len(truth)):.2f}, "
                    f"End-to-end {lat[s]['end_to_end_s']:.2f} s, second pass {second[s]['seconds']:.2f} s. "
                    f"The second pass kept {len(after[s])} boxes."),
                  fit(save(draw(im, truth, pred, m, tags=True), f"{s}_overlay.jpg"), WIDTH, 120 * mm),
                  P("Cropped model outputs", H3)]
        score = {j: v for _, j, v in m}
        cells = []
        for j, p in enumerate(pred):
            c = crop(im, p["box"])
            if c is None:
                continue
            path = CROPS / s / f"M{j + 1}_{p['type'] if p['type'].replace('_', '').isalnum() else 'other'}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            c.thumbnail((600, 600)); c.save(path, quality=88)
            text = "none" if p["text"] in (None, "", "null") else p["text"]
            status = f"hit, IoU {score[j]:.2f}" if j in score else "no match"
            if not keep[s][j]:
                status += "<br/><font color='red'>removed by 2nd pass</font>"
            cells.append((path, f"<b>M{j + 1}</b> {escape(p['type'])}<br/>text: {escape(str(text))}<br/>{status}"))
        story.append(grid(cells) if cells else P("No usable boxes."))
        found = {i for i, _, _ in m}
        missed = [(i, crop(im, t)) for i, t in enumerate(truth) if i not in found]
        cells = [(save(c, f"{s}_missed_Y{i + 1}.jpg", 600), f"<b>Y{i + 1}</b> not found") for i, c in missed if c]
        if cells:
            story += [P("Your boxes that were missed", H3), grid(cells)]

    story += [PageBreak()] + metric_sections(stems, data, after, lat, second)

    story += [PageBreak()] + speed_section()

    def number(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, str(doc.page))

    out = RES / f"benchmark_report_{RUN}.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                      topMargin=14 * mm, bottomMargin=14 * mm,
                      title="qwen3.8:27b LV panel benchmark").build(story, onFirstPage=number, onLaterPages=number)
    print("written:", out, f"| TP={TP} truth={truth_n} pred={pred_n} precision={precision:.3f} recall={recall:.3f}")

if __name__ == "__main__":
    main()
