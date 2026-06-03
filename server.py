"""
Railway Construction Monitoring — Grounding DINO Backend
FastAPI server that loads the model once and serves detection + phase + accuracy.

Run:
    python server.py
    
Endpoint:
    POST http://localhost:8000/detect  { "image": "<base64 JPEG>", ... }
    GET  http://localhost:8000/health
"""

import os
import io
import time
import base64
import logging
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("railway-dino")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID  = "IDEA-Research/grounding-dino-base"
HOST      = "0.0.0.0"
PORT      = 8000

# ─────────────────────────────────────────────────────────────────
# DETECTION CATEGORIES  (ordered from rarest/most specific → common)
# Grounding DINO is text-prompted, so we provide multiple phrasings
# ─────────────────────────────────────────────────────────────────
CATEGORIES: dict[str, list[str]] = {
    "railway track": [
        "railway track", "railroad track", "steel rail",
        "laid rail", "track formation",
    ],
    "ballast": [
        "ballast", "track ballast", "crushed stone",
        "gravel ballast", "ballast bed",
    ],
    "sleepers": [
        "railway sleeper", "concrete sleeper",
        "railroad tie", "sleeper", "concrete tie",
    ],
    "ground work": [
        "ground work", "earthwork", "exposed earth",
        "fresh earth", "soil preparation", "excavated ground",
    ],
    "embankment": [
        "embankment", "railway embankment", "earth bund",
        "formation level", "subgrade", "earth cutting",
    ],
    "vegetation": [
        "vegetation", "trees", "crops", "shrubs", "grass",
        "farmland", "dense forest",
    ],
    "machinery": [
        "excavator", "bulldozer", "construction vehicle",
        "dump truck", "crane", "earth mover", "tipper",
    ],
    "workers": [
        "construction workers", "workers", "labourers", "crew",
    ],
}

# Flat text prompt for Grounding DINO (period-separated)
TEXT_PROMPT: str = (
    " . ".join(ph for phrases in CATEGORIES.values() for ph in phrases) + " ."
)

# Reverse lookup: raw phrase → category key
LABEL_MAP: dict[str, str] = {
    ph.lower(): cat
    for cat, phrases in CATEGORIES.items()
    for ph in phrases
}

# Keyword fallback for fuzzy matching
KEYWORD_MAP: list[tuple[tuple[str, ...], str]] = [
    (("track","rail","railroad"),               "railway track"),
    (("ballast","gravel","crushed","aggregate"), "ballast"),
    (("sleeper","tie","crossbeam"),              "sleepers"),
    (("ground","earth","soil","excavat"),        "ground work"),
    (("embankment","bund","formation","subgrade","cutting"), "embankment"),
    (("tree","crop","vegeta","shrub","grass","field","forest"), "vegetation"),
    (("excavator","bulldozer","machine","truck","vehicle","crane"), "machinery"),
    (("worker","person","people","crew","labour","labor"), "workers"),
]

# ─────────────────────────────────────────────────────────────────
# CONSTRUCTION PHASES
# ─────────────────────────────────────────────────────────────────
PHASES: dict[int, dict] = {
    1: {"name": "Land Survey & Clearance",  "color": "#6b7280", "hex_bg": "#6b728020"},
    2: {"name": "Earthworks & Formation",   "color": "#f59e0b", "hex_bg": "#f59e0b20"},
    3: {"name": "Sub-grade & Ballasting",   "color": "#06b6d4", "hex_bg": "#06b6d420"},
    4: {"name": "Track Laying",             "color": "#3b82f6", "hex_bg": "#3b82f620"},
    5: {"name": "Track Completion",         "color": "#22c55e", "hex_bg": "#22c55e20"},
}

# Weight of each detected category toward each construction phase
# Higher = stronger indicator of that phase
PHASE_WEIGHTS: dict[str, dict[int, float]] = {
    "vegetation":    {1: 2.5, 2: 0.3, 3: 0.0, 4: 0.0, 5: 0.0},
    "ground work":   {1: 0.5, 2: 3.0, 3: 1.0, 4: 0.3, 5: 0.0},
    "machinery":     {1: 0.3, 2: 2.0, 3: 1.5, 4: 1.0, 5: 0.3},
    "workers":       {1: 0.2, 2: 1.5, 3: 1.5, 4: 2.0, 5: 1.0},
    "embankment":    {1: 0.0, 2: 2.5, 3: 3.5, 4: 1.0, 5: 0.5},
    "ballast":       {1: 0.0, 2: 0.5, 3: 3.5, 4: 2.5, 5: 1.5},
    "sleepers":      {1: 0.0, 2: 0.0, 3: 1.0, 4: 4.0, 5: 2.5},
    "railway track": {1: 0.0, 2: 0.0, 3: 0.5, 4: 3.5, 5: 4.5},
}

# Combo bonuses
def _phase_combo_bonus(cats: set[str]) -> dict[int, float]:
    bonus = {p: 0.0 for p in PHASES}
    if {"railway track", "sleepers", "ballast"} <= cats:
        bonus[5] += 4.0
    if {"sleepers", "ballast"} <= cats:
        bonus[4] += 2.0
    if {"embankment", "machinery"} <= cats:
        bonus[2] += 1.5
    return bonus

# ─────────────────────────────────────────────────────────────────
# GLOBAL MODEL STATE
# ─────────────────────────────────────────────────────────────────
g_processor = None
g_model     = None
g_startup_error: Optional[str] = None

# ─────────────────────────────────────────────────────────────────
# FastAPI APP
# ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Railway Construction Monitor API",
    version="2.0",
    description="Grounding DINO detection + construction phase classification",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def load_model():
    global g_processor, g_model, g_startup_error
    try:
        log.info(f"Loading {MODEL_ID} on {DEVICE}…")
        log.info("  (First run downloads ~700 MB — please wait)")

        from transformers import (
            AutoProcessor,
            AutoModelForZeroShotObjectDetection,
        )

        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        g_processor = AutoProcessor.from_pretrained(MODEL_ID)
        g_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL_ID, torch_dtype=dtype
        ).to(DEVICE)
        g_model.eval()

        # Warm up with a dummy forward pass
        dummy = Image.new("RGB", (320, 240), (128, 128, 128))
        inp = g_processor(images=dummy, text="test.", return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            _ = g_model(**inp)

        log.info(f"✓ Grounding DINO ready on {DEVICE}")
    except Exception as e:
        g_startup_error = str(e)
        log.error(f"✗ Model load failed: {e}")


# ─────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS
# ─────────────────────────────────────────────────────────────────
class DetectRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded JPEG image")
    box_threshold: float  = Field(0.30, ge=0.05, le=0.95)
    text_threshold: float = Field(0.25, ge=0.05, le=0.95)
    max_detections: int   = Field(12, ge=1, le=30)


# ─────────────────────────────────────────────────────────────────
# DETECT ENDPOINT
# ─────────────────────────────────────────────────────────────────
@app.post("/detect")
async def detect(req: DetectRequest):
    if g_model is None:
        msg = g_startup_error or "Model not loaded yet — try again in a moment"
        raise HTTPException(503, detail=msg)

    t_start = time.time()

    # ── Decode image ──────────────────────────────────────────
    try:
        img_bytes = base64.b64decode(req.image)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, detail=f"Bad image: {e}")

    W, H = pil_img.size

    # ── Grounding DINO inference ──────────────────────────────
    inputs = g_processor(
        images=pil_img,
        text=TEXT_PROMPT,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = g_model(**inputs)

    results = g_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=req.box_threshold,
        text_threshold=req.text_threshold,
        target_sizes=[(H, W)],
    )[0]

    inference_ms = round((time.time() - t_start) * 1000, 1)

    # ── Build detection list ──────────────────────────────────
    raw_detections = []
    for score, label, box in zip(
        results["scores"], results["labels"], results["boxes"]
    ):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        area_pct = ((x2 - x1) * (y2 - y1)) / (W * H) * 100
        if area_pct < 0.1:   # Skip tiny boxes (< 0.1% of image)
            continue
        cat = _map_label(label.lower().strip())
        raw_detections.append({
            "label":      cat,
            "raw_label":  label.lower().strip(),
            "confidence": round(float(score), 4),
            "bbox": [
                round(x1 / W * 100, 2), round(y1 / H * 100, 2),
                round(x2 / W * 100, 2), round(y2 / H * 100, 2),
            ],
            "area_pct": round(area_pct, 2),
        })

    # Sort by confidence and limit
    raw_detections.sort(key=lambda d: d["confidence"], reverse=True)
    detections = raw_detections[: req.max_detections]

    # ── Phase classification ──────────────────────────────────
    phase_id, phase_conf, phase_scores = _classify_phase(detections)

    # ── Accuracy metrics ──────────────────────────────────────
    confs = [d["confidence"] for d in detections]
    cat_confs: dict[str, list[float]] = {}
    for d in detections:
        cat_confs.setdefault(d["label"], []).append(d["confidence"])
    cat_avg = {
        cat: round(sum(vs) / len(vs), 4) for cat, vs in cat_confs.items()
    }

    # Confidence histogram (10 buckets: 0-10%, 10-20%, …, 90-100%)
    histogram = [0] * 10
    for c in confs:
        bucket = min(int(c * 10), 9)
        histogram[bucket] += 1

    metrics = {
        "avg_confidence":    round(sum(confs) / len(confs), 4) if confs else 0.0,
        "max_confidence":    round(max(confs), 4) if confs else 0.0,
        "min_confidence":    round(min(confs), 4) if confs else 0.0,
        "detection_count":   len(detections),
        "inference_ms":      inference_ms,
        "categories_found":  list(cat_confs.keys()),
        "category_confidence": cat_avg,
        "confidence_histogram": histogram,
        "device":            DEVICE,
        "model":             MODEL_ID,
        "box_threshold":     req.box_threshold,
        "text_threshold":    req.text_threshold,
    }

    return {
        "detections": detections,
        "phase": {
            "id":         phase_id,
            "name":       PHASES[phase_id]["name"],
            "color":      PHASES[phase_id]["color"],
            "confidence": round(phase_conf, 3),
            "all_scores": phase_scores,
        },
        "metrics": metrics,
    }


# ─────────────────────────────────────────────────────────────────
# HEALTH ENDPOINT
# ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status":       "ok" if g_model is not None else "loading",
        "model_loaded": g_model is not None,
        "device":       DEVICE,
        "gpu_available": torch.cuda.is_available(),
        "model":        MODEL_ID,
        "error":        g_startup_error,
    }


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def _map_label(label: str) -> str:
    """Map a raw Grounding DINO phrase to one of our 8 category keys."""
    if label in LABEL_MAP:
        return LABEL_MAP[label]
    # Keyword fuzzy match
    for keywords, cat in KEYWORD_MAP:
        if any(kw in label for kw in keywords):
            return cat
    return "ground work"  # safe default


def _classify_phase(
    detections: list[dict],
) -> tuple[int, float, dict[str, float]]:
    """
    Score each phase 1-5 using detected category confidences and the
    PHASE_WEIGHTS matrix plus combo bonuses.

    Returns:
        (best_phase_id, confidence_fraction, {phase_id: score})
    """
    # Best confidence per category
    best_conf: dict[str, float] = {}
    for d in detections:
        c = d["label"]
        if c not in best_conf or d["confidence"] > best_conf[c]:
            best_conf[c] = d["confidence"]

    scores: dict[int, float] = {p: 0.0 for p in PHASES}

    # Weighted contribution
    for cat, conf in best_conf.items():
        for phase_id, w in PHASE_WEIGHTS.get(cat, {}).items():
            scores[phase_id] += conf * w

    # Combo bonuses
    for phase_id, bonus in _phase_combo_bonus(set(best_conf.keys())).items():
        scores[phase_id] += bonus

    best_phase = max(scores, key=scores.get)
    total      = sum(scores.values()) or 1.0
    confidence = scores[best_phase] / total

    return (
        best_phase,
        confidence,
        {str(k): round(v, 3) for k, v in scores.items()},
    )


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    log.info(f"Starting Railway Monitor API on http://{HOST}:{PORT}")
    log.info(f"Device: {DEVICE}  |  GPU available: {torch.cuda.is_available()}")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
