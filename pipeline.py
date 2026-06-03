"""
Railway Construction Progress Monitoring Pipeline
Uses Grounding DINO for open-vocabulary object detection on video frames.
Detects: railway tracks, ballast, sleepers, bridges, vegetation, machinery, etc.
"""

import os
import cv2
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# DETECTION CATEGORIES — edit these text prompts
# to match what Grounding DINO should look for.
# ─────────────────────────────────────────────
RAILWAY_PROMPTS = {
    # Core track components
    "track": [
        "railway track",
        "railroad rail",
        "steel rail",
        "track alignment",
    ],
    "ballast": [
        "ballast bed",
        "crushed stone ballast",
        "track ballast",
        "gravel ballast layer",
    ],
    "sleeper": [
        "railway sleeper",
        "railroad tie",
        "concrete sleeper",
        "wooden sleeper",
    ],

    # Civil structures
    "bridge": [
        "railway bridge",
        "viaduct",
        "girder bridge",
        "bridge deck under construction",
    ],
    "culvert": [
        "culvert",
        "drainage culvert",
        "box culvert",
    ],
    "embankment": [
        "railway embankment",
        "earthwork embankment",
        "formation level",
        "earthen bank",
    ],
    "cutting": [
        "railway cutting",
        "rock cutting",
        "slope cutting",
    ],

    # Vegetation
    "vegetation_cleared": [
        "cleared vegetation",
        "cleared forest",
        "stumps cleared land",
    ],
    "vegetation_dense": [
        "dense forest",
        "thick vegetation",
        "jungle",
        "trees",
    ],
    "vegetation_light": [
        "shrubs",
        "grass",
        "light vegetation",
        "bushes",
    ],

    # Construction activity & machinery
    "excavator": [
        "excavator",
        "backhoe",
        "earth mover",
        "digging machine",
    ],
    "crane": [
        "crane",
        "tower crane",
        "construction crane",
    ],
    "truck": [
        "dump truck",
        "construction truck",
        "tipper truck",
        "lorry",
    ],
    "workers": [
        "construction workers",
        "railway workers",
        "laborers",
    ],

    # Stage indicators
    "earthwork": [
        "exposed earth",
        "earthwork",
        "subgrade preparation",
        "compacted earth",
    ],
    "track_laying": [
        "track laying",
        "rail laying",
        "laying sleepers",
        "track installation",
    ],
    "finished_track": [
        "completed railway track",
        "laid track",
        "track with ballast",
        "finished railroad",
    ],
}

# Flatten all prompts for a single Grounding DINO call
def build_text_prompt() -> str:
    """Build a combined text prompt for Grounding DINO."""
    all_labels = []
    for category, prompts in RAILWAY_PROMPTS.items():
        all_labels.extend(prompts)
    # Grounding DINO uses period-separated labels
    return " . ".join(all_labels) + " ."

# Map flat label back to category
LABEL_TO_CATEGORY: Dict[str, str] = {}
for cat, prompts in RAILWAY_PROMPTS.items():
    for p in prompts:
        LABEL_TO_CATEGORY[p.lower()] = cat


# ─────────────────────────────────────────────
# Progress stage weights
# Higher weight = stronger indicator of progress
# ─────────────────────────────────────────────
PROGRESS_WEIGHTS = {
    "earthwork":          1,
    "vegetation_cleared": 1,
    "embankment":         2,
    "cutting":            2,
    "culvert":            3,
    "ballast":            4,
    "sleeper":            4,
    "track":              5,
    "track_laying":       5,
    "finished_track":     6,
    "bridge":             4,
    # Non-progress (context only, weight 0)
    "vegetation_dense":   0,
    "vegetation_light":   0,
    "excavator":          1,
    "crane":              1,
    "truck":              1,
    "workers":            1,
}

MAX_SCORE = sum(PROGRESS_WEIGHTS.values())


@dataclass
class Detection:
    label: str
    category: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] normalized 0-1


@dataclass
class FrameResult:
    video_name: str
    frame_index: int
    timestamp_sec: float
    frame_path: str
    detections: List[Detection] = field(default_factory=list)
    progress_score: float = 0.0
    stage: str = "unknown"
    category_counts: Dict[str, int] = field(default_factory=dict)


def classify_stage(category_counts: Dict[str, int]) -> str:
    """Classify the construction stage from detected categories."""
    cats = set(category_counts.keys())
    if "finished_track" in cats or ("track" in cats and "ballast" in cats and "sleeper" in cats):
        return "Track Completed"
    if "track_laying" in cats or "sleeper" in cats or "track" in cats:
        return "Track Laying"
    if "ballast" in cats:
        return "Ballasting"
    if "embankment" in cats or "cutting" in cats:
        return "Formation / Earthworks"
    if "vegetation_cleared" in cats or "earthwork" in cats:
        return "Land Clearance"
    if "vegetation_dense" in cats and len(cats) <= 2:
        return "Pre-Construction"
    return "Survey / Initial"


def compute_progress_score(category_counts: Dict[str, int]) -> float:
    """Weighted score 0-100 from detected categories."""
    score = 0
    for cat, count in category_counts.items():
        w = PROGRESS_WEIGHTS.get(cat, 0)
        score += w * min(count, 3)  # cap contribution per category
    return round(min(score / (MAX_SCORE * 1.5) * 100, 100), 1)


# ─────────────────────────────────────────────
# Frame Extractor
# ─────────────────────────────────────────────
class FrameExtractor:
    def __init__(
        self,
        output_dir: str,
        fps: float = 1.0,
        max_frames: int = 200,
        resize: Optional[Tuple[int, int]] = (1280, 720),
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.max_frames = max_frames
        self.resize = resize

    def extract(self, video_path: str) -> List[Dict]:
        """Extract frames from video, return list of frame metadata."""
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / video_fps

        step = max(1, int(video_fps / self.fps))
        frame_indices = list(range(0, total_frames, step))
        if len(frame_indices) > self.max_frames:
            # Even sampling to max_frames
            step2 = len(frame_indices) // self.max_frames
            frame_indices = frame_indices[::step2]

        log.info(f"Video: {video_path.name} | Duration: {duration_sec:.1f}s | "
                 f"Source FPS: {video_fps:.1f} | Extracting {len(frame_indices)} frames")

        extracted = []
        video_name = video_path.stem
        frame_dir = self.output_dir / video_name
        frame_dir.mkdir(exist_ok=True)

        for idx, frame_no in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap.read()
            if not ret:
                continue

            if self.resize:
                frame = cv2.resize(frame, self.resize)

            timestamp = frame_no / video_fps
            fname = f"frame_{idx:05d}_t{timestamp:.2f}s.jpg"
            fpath = frame_dir / fname
            cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

            extracted.append({
                "video_name": video_name,
                "frame_index": idx,
                "frame_no": frame_no,
                "timestamp_sec": round(timestamp, 3),
                "frame_path": str(fpath),
            })

        cap.release()
        log.info(f"Extracted {len(extracted)} frames → {frame_dir}")
        return extracted


# ─────────────────────────────────────────────
# Grounding DINO Detector
# ─────────────────────────────────────────────
class GroundingDINODetector:
    """
    Wraps the Grounding DINO model.
    Supports two backends:
      - 'groundingdino' : official GroundingDINO package
      - 'transformers'  : HuggingFace transformers pipeline (easier install)
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        backend: str = "transformers",
    ):
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.backend = backend
        self.device = self._resolve_device(device)
        self.model = None
        self.processor = None
        self._load_model(config_path, checkpoint_path)
        self.text_prompt = build_text_prompt()
        log.info(f"Grounding DINO ready on {self.device} (backend={backend})")

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _load_model(self, config_path, checkpoint_path):
        if self.backend == "transformers":
            self._load_hf()
        elif self.backend == "groundingdino":
            self._load_official(config_path, checkpoint_path)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _load_hf(self):
        """Load via HuggingFace transformers (recommended for ease of use)."""
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        model_id = "IDEA-Research/grounding-dino-base"
        log.info(f"Loading {model_id} from HuggingFace...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)

    def _load_official(self, config_path, checkpoint_path):
        """Load via official GroundingDINO package."""
        from groundingdino.util.inference import load_model
        assert config_path and checkpoint_path, (
            "config_path and checkpoint_path required for official backend"
        )
        self.model = load_model(config_path, checkpoint_path, device=self.device)

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        """Run detection on a single BGR frame, return list of Detection objects."""
        if self.backend == "transformers":
            return self._detect_hf(image_bgr)
        return self._detect_official(image_bgr)

    def _detect_hf(self, image_bgr: np.ndarray) -> List[Detection]:
        from PIL import Image
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        h, w = image_bgr.shape[:2]

        inputs = self.processor(
            images=pil_image,
            text=self.text_prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(h, w)],
        )

        detections = []
        for score, label, box in zip(
            results[0]["scores"], results[0]["labels"], results[0]["boxes"]
        ):
            label_str = label.lower().strip()
            category = LABEL_TO_CATEGORY.get(label_str, "other")
            x1, y1, x2, y2 = box.tolist()
            detections.append(Detection(
                label=label_str,
                category=category,
                confidence=round(float(score), 4),
                bbox=[round(x1/w, 4), round(y1/h, 4), round(x2/w, 4), round(y2/h, 4)],
            ))
        return detections

    def _detect_official(self, image_bgr: np.ndarray) -> List[Detection]:
        from groundingdino.util.inference import predict
        import torchvision.transforms as T
        from PIL import Image

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        h, w = image_bgr.shape[:2]

        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        image_tensor, _ = transform(pil_image, None)

        boxes, logits, phrases = predict(
            model=self.model,
            image=image_tensor,
            caption=self.text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            device=self.device,
        )

        detections = []
        for box, logit, phrase in zip(boxes, logits, phrases):
            label_str = phrase.lower().strip()
            category = LABEL_TO_CATEGORY.get(label_str, "other")
            cx, cy, bw, bh = box.tolist()
            detections.append(Detection(
                label=label_str,
                category=category,
                confidence=round(float(logit), 4),
                bbox=[
                    round(cx - bw/2, 4), round(cy - bh/2, 4),
                    round(cx + bw/2, 4), round(cy + bh/2, 4),
                ],
            ))
        return detections


# ─────────────────────────────────────────────
# Frame Annotator
# ─────────────────────────────────────────────
CATEGORY_COLORS_BGR = {
    "track":              (0,   200, 50),
    "ballast":            (0,   180, 220),
    "sleeper":            (0,   160, 255),
    "bridge":             (255, 120, 30),
    "culvert":            (255, 180, 0),
    "embankment":         (80,  200, 180),
    "cutting":            (60,  140, 220),
    "vegetation_cleared": (0,   210, 130),
    "vegetation_dense":   (0,   150, 60),
    "vegetation_light":   (50,  200, 100),
    "excavator":          (30,  30,  220),
    "crane":              (0,   80,  200),
    "truck":              (60,  60,  200),
    "workers":            (200, 80,  200),
    "earthwork":          (80,  100, 160),
    "track_laying":       (0,   230, 120),
    "finished_track":     (0,   255, 80),
    "other":              (150, 150, 150),
}


def annotate_frame(
    image: np.ndarray,
    result: FrameResult,
    draw_bboxes: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, labels, and progress HUD onto frame."""
    h, w = image.shape[:2]
    out = image.copy()

    if draw_bboxes:
        for det in result.detections:
            color = CATEGORY_COLORS_BGR.get(det.category, (150, 150, 150))
            x1 = int(det.bbox[0] * w)
            y1 = int(det.bbox[1] * h)
            x2 = int(det.bbox[2] * w)
            y2 = int(det.bbox[3] * h)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label_text = f"{det.category} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label_text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # HUD overlay (top-left)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (420, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)

    cv2.putText(out, f"Stage: {result.stage}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"Progress: {result.progress_score:.1f}%  |  t={result.timestamp_sec:.1f}s",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 230, 255), 1)

    cats = ", ".join(sorted(result.category_counts.keys())[:6])
    cv2.putText(out, f"Detected: {cats}",
                (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 180), 1)

    # Progress bar
    bar_x1, bar_y1, bar_x2, bar_y2 = 0, h - 8, w, h
    cv2.rectangle(out, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 40, 40), -1)
    fill = int(w * result.progress_score / 100)
    cv2.rectangle(out, (bar_x1, bar_y1), (bar_x1 + fill, bar_y2), (0, 200, 100), -1)

    return out


# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────
class RailwayMonitoringPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.output_dir = Path(config["output_dir"])
        self.frames_dir = self.output_dir / "frames"
        self.annotated_dir = self.output_dir / "annotated"
        self.reports_dir = self.output_dir / "reports"
        for d in [self.frames_dir, self.annotated_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.extractor = FrameExtractor(
            output_dir=str(self.frames_dir),
            fps=config.get("extraction_fps", 1.0),
            max_frames=config.get("max_frames", 150),
            resize=tuple(config.get("resize", [1280, 720])),
        )

        self.detector = GroundingDINODetector(
            config_path=config.get("dino_config"),
            checkpoint_path=config.get("dino_checkpoint"),
            device=config.get("device", "auto"),
            box_threshold=config.get("box_threshold", 0.30),
            text_threshold=config.get("text_threshold", 0.25),
            backend=config.get("backend", "transformers"),
        )

    def run(self, video_paths: List[str]) -> Dict:
        """Run the full pipeline on a list of videos."""
        all_results: List[FrameResult] = []
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        for video_path in video_paths:
            log.info(f"\n{'='*60}\nProcessing: {video_path}\n{'='*60}")
            frames_meta = self.extractor.extract(video_path)
            results = self._process_frames(frames_meta)
            all_results.extend(results)

        report = self._generate_report(all_results, run_id)
        report_path = self.reports_dir / f"railway_report_{run_id}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"\nReport saved → {report_path}")

        # Summary timeline CSV
        csv_path = self.reports_dir / f"timeline_{run_id}.csv"
        self._save_timeline_csv(all_results, csv_path)
        log.info(f"Timeline CSV → {csv_path}")

        return report

    def _process_frames(self, frames_meta: List[Dict]) -> List[FrameResult]:
        results = []
        total = len(frames_meta)

        for i, meta in enumerate(frames_meta):
            log.info(f"  Frame {i+1}/{total} | t={meta['timestamp_sec']:.1f}s")
            image = cv2.imread(meta["frame_path"])
            if image is None:
                log.warning(f"  Cannot read {meta['frame_path']}, skipping")
                continue

            detections = self.detector.detect(image)

            category_counts: Dict[str, int] = {}
            for det in detections:
                category_counts[det.category] = category_counts.get(det.category, 0) + 1

            progress_score = compute_progress_score(category_counts)
            stage = classify_stage(category_counts)

            result = FrameResult(
                video_name=meta["video_name"],
                frame_index=meta["frame_index"],
                timestamp_sec=meta["timestamp_sec"],
                frame_path=meta["frame_path"],
                detections=detections,
                progress_score=progress_score,
                stage=stage,
                category_counts=category_counts,
            )
            results.append(result)

            # Save annotated frame
            annotated = annotate_frame(image, result)
            ann_dir = self.annotated_dir / meta["video_name"]
            ann_dir.mkdir(exist_ok=True)
            ann_path = ann_dir / f"ann_{Path(meta['frame_path']).name}"
            cv2.imwrite(str(ann_path), annotated)

        return results

    def _generate_report(self, results: List[FrameResult], run_id: str) -> Dict:
        by_video: Dict[str, List[FrameResult]] = {}
        for r in results:
            by_video.setdefault(r.video_name, []).append(r)

        videos_summary = []
        for video_name, vresults in by_video.items():
            scores = [r.progress_score for r in vresults]
            stages = [r.stage for r in vresults]
            all_cats: Dict[str, int] = {}
            for r in vresults:
                for cat, cnt in r.category_counts.items():
                    all_cats[cat] = all_cats.get(cat, 0) + cnt

            videos_summary.append({
                "video_name": video_name,
                "total_frames": len(vresults),
                "avg_progress_score": round(np.mean(scores), 2),
                "max_progress_score": round(np.max(scores), 2),
                "final_stage": stages[-1] if stages else "unknown",
                "dominant_stage": max(set(stages), key=stages.count),
                "category_totals": dict(sorted(all_cats.items(), key=lambda x: -x[1])),
                "frame_timeline": [
                    {
                        "frame_index": r.frame_index,
                        "timestamp_sec": r.timestamp_sec,
                        "stage": r.stage,
                        "progress_score": r.progress_score,
                        "categories": list(r.category_counts.keys()),
                    }
                    for r in vresults
                ],
            })

        return {
            "run_id": run_id,
            "generated_at": datetime.now().isoformat(),
            "total_videos": len(by_video),
            "total_frames_processed": len(results),
            "videos": videos_summary,
            "detection_prompts": RAILWAY_PROMPTS,
        }

    def _save_timeline_csv(self, results: List[FrameResult], path: Path):
        import csv
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "video", "frame_index", "timestamp_sec", "stage",
                "progress_score", "categories"
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "video": r.video_name,
                    "frame_index": r.frame_index,
                    "timestamp_sec": r.timestamp_sec,
                    "stage": r.stage,
                    "progress_score": r.progress_score,
                    "categories": "|".join(sorted(r.category_counts.keys())),
                })


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Railway Construction Monitoring Pipeline")
    parser.add_argument("videos", nargs="+", help="Paths to input video files")
    parser.add_argument("--output-dir", default="./railway_output", help="Output directory")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame extraction rate (per second)")
    parser.add_argument("--max-frames", type=int, default=150, help="Max frames per video")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--backend", default="transformers", choices=["transformers", "groundingdino"])
    parser.add_argument("--dino-config", help="Path to Grounding DINO config (official backend)")
    parser.add_argument("--dino-checkpoint", help="Path to checkpoint .pth (official backend)")
    args = parser.parse_args()

    config = {
        "output_dir": args.output_dir,
        "extraction_fps": args.fps,
        "max_frames": args.max_frames,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "device": args.device,
        "backend": args.backend,
        "resize": [1280, 720],
        "dino_config": args.dino_config,
        "dino_checkpoint": args.dino_checkpoint,
    }

    pipeline = RailwayMonitoringPipeline(config)
    report = pipeline.run(args.videos)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for v in report["videos"]:
        print(f"\nVideo: {v['video_name']}")
        print(f"  Frames processed : {v['total_frames']}")
        print(f"  Avg progress score: {v['avg_progress_score']}%")
        print(f"  Final stage       : {v['final_stage']}")
        print(f"  Top categories    : {list(v['category_totals'].keys())[:5]}")


if __name__ == "__main__":
    main()
