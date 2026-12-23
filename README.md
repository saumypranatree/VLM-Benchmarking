# Benchmarking qwen3.8:27b on LV panel images

## Files

| file | what it is |
|---|---|
| `qwen38_benchmark.ipynb` | the whole benchmark, explained cell by cell |
| `Dockerfile` | builds the notebook environment (Python + libraries) |
| `requirements.txt` | the exact library versions |
| `docker-compose.yml` | how the container is started |
| `.dockerignore` | keeps images and results out of the image build |
| `images_benchmarking/` | input images |
| `results/<RUN_NAME>/` | per image: `.json` (raw answer + numbers) and `_boxes.jpg`; plus `summary.csv` and `settings.json` |
| `LV_panel_benchmark.ipynb` | your older notebook (Qwen2.5-VL via llama-server); not used here |

## Run it

Ollama must be running on the host (`ollama list` should show `qwen3.8:27b`).

```bash
docker compose up -d --build
docker compose logs notebook | grep token     # copy the http://127.0.0.1:8888/lab?token=... link
docker compose down                           # when finished
```

Open the link in a browser, or in VS Code: open the notebook, **Select Kernel → Existing Jupyter Server**, and paste the link.

If your user or group ID differs from 2002/2001, start with `UID_NUM=$(id -u) GID_NUM=$(id -g) docker compose up -d`.

## How the pieces fit

```
Docker container (notebook, Python libs)          Host
  qwen38_benchmark.ipynb  --HTTP :11434-->  Ollama server --> qwen3.8:27b on the GPU
```

The model is not loaded by the notebook. Ollama loads it, and the notebook sends requests to it.

## Code walkthrough (notebook sections)

1. **Settings**: model name, image size limit and generation options.
2. **Prompts**: your system and user prompts; name, width and height are filled in per image.
3. **Loading**: `load_image` decodes by content, applies EXIF rotation and resizes; `to_base64` packs the image into the request.
4. **Ollama**: `ask_model` sends one chat request; `timings` turns nanosecond counters into seconds and tokens/s.
5. **Checks**: `parse_json`, `check` (rule violations) and `draw` (overlay).
6. **One image**: `run_one` chains all of the above.
7. **Full run**: warm-up, loop over images, save after each one.
8. **Summary** and 9. **visual review**.

## Concepts used

**VLM (vision-language model).** A language model with a vision encoder. The image is cut into small patches, each group of patches becomes a token, and the model reads image tokens and text tokens together. A bigger image means more tokens, more detail and more time.

**Quantization (Q4_K_M).** Weights are stored in about 4 bits instead of 16. This model is about 17 GB on disk. It is faster and smaller, with some possible loss of quality.

**Inference server / REST API.** Ollama keeps the model in GPU memory and answers HTTP requests carrying JSON.

**Base64.** A way to write binary data (the image) as text so it fits inside JSON.

**System vs user prompt.** System: standing role and rules. User: this particular task.

**Temperature and seed.** Temperature 0 picks the most likely token each step, which makes runs repeatable. A fixed seed controls any remaining randomness.

**Context window (`num_ctx`).** Maximum tokens for input plus output.

**Latency and throughput.** Latency is seconds per image. Throughput here is output tokens per second. Input time (reading the image) and output time (writing JSON) are reported separately.

**Warm-up.** The first request also loads the model, so it is done before measuring.

**Structured output (`FORCE_JSON`).** Ollama can constrain generation to valid JSON. It is off by default, so the benchmark measures what the model does on its own.

**Bounding box.** `[x1, y1, x2, y2]` is the top-left and bottom-right corner, in pixels or on a normalized 0-1000 scale. To get pixels from the latter: `x * width / 1000`, `y * height / 1000`.

**EXIF orientation.** A tag in camera photos saying how to rotate them for display.

**Docker.** An image is a frozen environment, a container is a running copy of it. A volume (`./:/work`) shares this folder with the container, and `network_mode: host` lets it reach Ollama on `127.0.0.1`.

## The two runs so far

| run | setting | result |
|---|---|---|
| `results/baseline` | prompt exactly as given (asks for pixels) | the model mixed scales: pixels on images 9, 11, 12, 13, 15 and 0-1000 on the rest (judged by eye). Its `_boxes.jpg` files and `bad_boxes` counts read everything as pixels, so ignore those for the other ten images. |
| `results/norm_prompt` | only the coordinate wording changed to 0-1000 (`COORDS = "norm1000"`) | one consistent scale on all 15 images |

## Scoring against labels (notebook sections 10 and 11)

Labels: `images_benchmarking/images_with_annotation/annotated_images/labels/<n>.txt`, YOLO format (`class cx cy w h`, fractions of the image), one class `object`.

Per image: convert both sets of boxes to pixels, compute IoU for every pair, match one-to-one starting with the highest IoU (threshold 0.5, also 0.3), then count TP, FP and FN. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), totalled over all images.

Outputs: `results/score_summary.csv`, `results/<run>/score_iou50.csv`, `score_iou30.csv` and `<n>_vs_truth.jpg` (green = found, red = missed, blue = matched model box, magenta = unmatched model box).

| run | IoU | precision | recall | F1 |
|---|---|---|---|---|
| norm_prompt | 0.5 | 0.263 | 0.594 | 0.364 |
| norm_prompt | 0.3 | 0.333 | 0.754 | 0.462 |
| baseline (read as pixels) | 0.5 | 0.079 | 0.174 | 0.109 |

## PDF report

`docker compose run --rm notebook python report.py` builds `results/norm_prompt/benchmark_report_norm_prompt.pdf` from the saved results (the model is not run again). Crops of every model box are saved in `results/norm_prompt/crops/<image>/`.

## Second-pass check

`docker compose run --rm notebook python verify.py` shows the model a close-up of each box from `results/norm_prompt/` and drops those it says are not a component. Output: `results/verified/` (`comparison.txt`, per-image verdicts, `_vs_truth.jpg`). Your labels are not shown to the model.

At IoU 0.5: boxes 156 to 115, precision 0.263 to 0.357, recall unchanged at 0.594. It costs 156 extra calls (320 s over 15 images). Some dropped boxes look like real but unlabelled parts (for example the contactors in `11.png`).

## Latency

`docker compose run --rm notebook python latency.py` times every image 3 times. Output: `results/latency/latency_runs.csv` (all runs) and `latency_per_image.csv` (medians, written by `report.py`). Run `verify.py` and `latency.py` before `report.py`, and run nothing else on the GPU while timing.

## Rotated images

`docker compose run --rm notebook python rotated.py` runs the model on `images_benchmarking/rotated/iloveimg-rotateed/`, turns your labels by the same angle and writes `results/rotated/comparison.csv`.

## Speed test

`docker compose run --rm notebook python speed.py` times the 4B and 27B models with smaller images and a shorter prompt. Output: `results/speed/`.

## Limits

- Only box position is scored. Component type and printed text are not, because the labels have one class and no text.
- The labels cover selected parts, so correct detections of unlabelled parts count as false positives and precision is understated.
- Grouping matters: one box around a row versus one box per unit counts as a miss.
- 15 images and 69 labelled boxes is a small sample.

`results/` is overwritten if you reuse `RUN_NAME`. Change it to compare settings.
