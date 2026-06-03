# Railway Construction Monitor
### Deoband → Roorkee · Grounding DINO v2

A dual-panel drone survey analysis system: satellite map with live construction
progress tracking on the left, drone video with AI object detection on the right.

---

## What's Included

| File | Purpose |
|------|---------|
| `server.py` | FastAPI backend — runs Grounding DINO model |
| `railway_monitor.html` | Complete frontend dashboard |
| `pipeline.py` | Batch video processing script |
| `requirements_server.txt` | Python dependencies |

---

## Quick Start

### Step 1 — Install Python dependencies
```bash
pip install -r requirements_server.txt
```

### Step 2 — Start the backend server
```bash
python server.py
```
> **First run only:** Downloads Grounding DINO model (~700 MB from HuggingFace).
> Server starts at `http://localhost:8000`

### Step 3 — Open the frontend
Open `railway_monitor.html` in Chrome or Edge.
Click **"Load Video"** and select your drone survey MP4.
Hit **Play** — detection starts automatically.

---

## Construction Phases Detected

| Phase | Name | Key Indicators |
|-------|------|---------------|
| 1 | Land Survey & Clearance | vegetation, bare soil |
| 2 | Earthworks & Formation | ground work, machinery, embankment |
| 3 | Sub-grade & Ballasting | ballast bed, embankment |
| 4 | Track Laying | sleepers, rails being placed |
| 5 | Track Completion | track + ballast + sleepers all present |

## Detection Categories

`railway track` · `ballast` · `sleepers` · `ground work` · `embankment` · `vegetation` · `machinery` · `workers`

---

## Accuracy & Metrics (shown live in frontend)

- **Avg Confidence** — mean detection score across all boxes
- **Per-category confidence bars** — how sure the model is per class
- **Confidence histogram** — distribution of all detection scores
- **Phase certainty** — how strongly the phase classification is supported
- **Inference time** — ms per frame (GPU: ~100–300ms, CPU: ~1–3s)

---

## Tuning Detection Thresholds

Use the sliders in the bottom control bar:
- **Box threshold** (default 0.30): lower = more detections, higher = fewer but more certain
- **Text threshold** (default 0.25): controls how closely labels must match the text prompt

---

## Batch Processing (no frontend)

```bash
python pipeline.py video1.mp4 video2.mp4 \
  --output-dir ./output \
  --fps 1.0 \
  --backend transformers
```

Results saved to `output/reports/railway_report_*.json` + annotated frames.

---

## Requirements

- Python 3.9+
- 4 GB RAM minimum (8 GB recommended)
- GPU optional but ~10× faster (CUDA auto-detected)
- Chrome or Edge for frontend
