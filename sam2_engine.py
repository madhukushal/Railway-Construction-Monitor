"""
Railway Monitor — SAM2 Segmentation Engine
Pipeline: Grounding DINO detects objects → SAM2 segments them precisely
Gives pixel-level masks for accurate area measurement of railway assets
"""

import cv2
import torch
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

log = logging.getLogger("railway.sam2")

# ── Area weights for progress scoring (replaces count-based) ──────
# How much 1% of frame area covered by this category contributes to progress
AREA_PROGRESS_WEIGHTS: Dict[str, float] = {
    "finished_track":     2.0,
    "railway_track":      1.8,
    "track_laying":       1.6,
    "sleeper":            1.4,
    "ballast":            1.2,
    "bridge":             1.0,
    "culvert":            0.9,
    "embankment":         0.7,
    "cutting":            0.6,
    "earthwork":          0.4,
    "vegetation_cleared": 0.2,
    "excavator":          0.3,
    "crane":              0.3,
    "truck":              0.2,
    "workers":            0.2,
    "vegetation_dense":   0.0,
    "vegetation_light":   0.0,
}

CAT_COLORS_RGB = {
    "railway_track":      (34,  197, 94),
    "ballast":            (6,   182, 212),
    "sleeper":            (59,  130, 246),
    "bridge":             (249, 115, 22),
    "culvert":            (234, 179, 8),
    "embankment":         (20,  184, 166),
    "cutting":            (99,  102, 241),
    "vegetation_cleared": (132, 204, 22),
    "vegetation_dense":   (21,  128, 61),
    "vegetation_light":   (74,  222, 128),
    "earthwork":          (161, 161, 170),
    "excavator":          (239, 68,  68),
    "crane":              (168, 85,  247),
    "truck":              (236, 72,  153),
    "workers":            (251, 191, 36),
    "track_laying":       (16,  185, 129),
    "finished_track":     (34,  197, 94),
}


@dataclass
class SegmentResult:
    category: str
    confidence: float
    bbox: List[float]          # [x1%, y1%, x2%, y2%]
    mask: Optional[np.ndarray] # H×W bool mask
    area_px: int = 0
    area_pct: float = 0.0      # % of total frame
    area_m2: float = 0.0       # estimated real-world area
    color: Tuple[int,int,int] = (128, 128, 128)

    def __post_init__(self):
        self.color = CAT_COLORS_RGB.get(self.category, (128, 128, 128))


class SAM2Segmentor:
    """
    Wraps SAM2 for railway asset segmentation.
    Takes bounding boxes from Grounding DINO and produces pixel masks.
    Falls back to bbox-based pseudo-masks if SAM2 not installed.
    """

    def __init__(
        self,
        device: str = "auto",
        model_size: str = "tiny",   # tiny | small | base_plus | large
        checkpoint_dir: str = "models/sam2",
    ):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device == "auto" else device
        self.model_size = model_size
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model = None
        self.predictor = None
        self.available = False
        self._load()

    def _load(self):
        try:
            self._load_sam2()
        except ImportError:
            log.warning("SAM2 not installed. Using bbox pseudo-masks. "
                        "Install: pip install sam2")
            self.available = False
        except Exception as e:
            log.warning(f"SAM2 load failed ({e}). Using bbox pseudo-masks.")
            self.available = False

    def _load_sam2(self):
        """Try loading SAM2 via the official sam2 package."""
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        size_map = {
            "tiny":      ("sam2_hiera_tiny.pt",      "sam2_hiera_t.yaml"),
            "small":     ("sam2_hiera_small.pt",     "sam2_hiera_s.yaml"),
            "base_plus": ("sam2_hiera_base_plus.pt", "sam2_hiera_b+.yaml"),
            "large":     ("sam2_hiera_large.pt",     "sam2_hiera_l.yaml"),
        }
        ckpt_name, cfg_name = size_map.get(self.model_size, size_map["tiny"])
        ckpt_path = self.checkpoint_dir / ckpt_name

        if not ckpt_path.exists():
            log.info(f"SAM2 checkpoint not found at {ckpt_path}. Downloading...")
            self._download_checkpoint(ckpt_name)

        self.model = build_sam2(cfg_name, str(ckpt_path), device=self.device)
        self.predictor = SAM2ImagePredictor(self.model)
        self.available = True
        log.info(f"✓ SAM2 ({self.model_size}) ready on {self.device}")

    def _download_checkpoint(self, ckpt_name: str):
        """Download SAM2 checkpoint from Meta's servers."""
        import urllib.request
        base_url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        url = base_url + ckpt_name
        dest = self.checkpoint_dir / ckpt_name
        log.info(f"Downloading SAM2 checkpoint from {url}...")
        urllib.request.urlretrieve(url, dest)
        log.info(f"✓ Downloaded {ckpt_name}")

    def segment(
        self,
        image_bgr: np.ndarray,
        detections: List,           # List of Detection from detector.py
        drone_altitude_m: float = 60.0,
        drone_fov_deg: float = 84.0,
    ) -> List[SegmentResult]:
        """
        Takes Grounding DINO detections and produces SAM2 segmentation masks.
        Falls back to bbox ellipse masks if SAM2 not available.
        """
        if not detections:
            return []

        H, W = image_bgr.shape[:2]
        results = []

        if self.available:
            results = self._segment_sam2(image_bgr, detections, H, W)
        else:
            results = self._segment_bbox_fallback(detections, H, W)

        # Calculate real-world area estimates
        gsd = self._ground_sample_distance(drone_altitude_m, drone_fov_deg, W)
        for r in results:
            r.area_m2 = round(r.area_px * (gsd ** 2), 2)

        return results

    def _segment_sam2(self, image_bgr, detections, H, W) -> List[SegmentResult]:
        """Use real SAM2 for segmentation."""
        import torch
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)

        results = []
        # Batch all boxes
        boxes = []
        for det in detections:
            x1 = det.bbox[0] / 100 * W
            y1 = det.bbox[1] / 100 * H
            x2 = det.bbox[2] / 100 * W
            y2 = det.bbox[3] / 100 * H
            boxes.append([x1, y1, x2, y2])

        if not boxes:
            return []

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            masks, scores, _ = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes_tensor,
                multimask_output=False,
            )

        for i, (det, mask, score) in enumerate(zip(detections, masks, scores)):
            if mask.ndim == 3:
                mask = mask[0]
            mask_bool = mask.astype(bool)
            area_px = int(mask_bool.sum())
            area_pct = round(area_px / (H * W) * 100, 3)

            results.append(SegmentResult(
                category=det.category,
                confidence=float(score),
                bbox=det.bbox,
                mask=mask_bool,
                area_px=area_px,
                area_pct=area_pct,
            ))

        return results

    def _segment_bbox_fallback(self, detections, H, W) -> List[SegmentResult]:
        """
        Fallback when SAM2 not installed.
        Creates ellipse masks from bounding boxes — good enough for area estimation.
        """
        results = []
        for det in detections:
            x1 = int(det.bbox[0] / 100 * W)
            y1 = int(det.bbox[1] / 100 * H)
            x2 = int(det.bbox[2] / 100 * W)
            y2 = int(det.bbox[3] / 100 * H)

            mask = np.zeros((H, W), dtype=bool)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rx, ry = max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)

            # Ellipse mask (better approximation than rectangle)
            Y, X = np.ogrid[:H, :W]
            ellipse = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
            mask[ellipse] = True

            area_px = int(mask.sum())
            area_pct = round(area_px / (H * W) * 100, 3)

            results.append(SegmentResult(
                category=det.category,
                confidence=det.confidence,
                bbox=det.bbox,
                mask=mask,
                area_px=area_px,
                area_pct=area_pct,
            ))

        return results

    @staticmethod
    def _ground_sample_distance(altitude_m: float, fov_deg: float, img_width_px: int) -> float:
        """Estimate GSD (meters per pixel) from drone altitude and FOV."""
        import math
        fov_rad = math.radians(fov_deg)
        ground_width_m = 2 * altitude_m * math.tan(fov_rad / 2)
        return ground_width_m / img_width_px


def compute_area_progress_score(segments: List[SegmentResult]) -> float:
    """
    Compute progress score based on actual segmented area coverage.
    More accurate than count-based scoring.
    """
    score = 0.0
    for seg in segments:
        w = AREA_PROGRESS_WEIGHTS.get(seg.category, 0)
        score += w * seg.area_pct
    return round(min(score, 100.0), 1)


def draw_masks(
    image: np.ndarray,
    segments: List[SegmentResult],
    alpha: float = 0.45,
    draw_contours: bool = True,
    show_area: bool = True,
) -> np.ndarray:
    """
    Overlay SAM2 segmentation masks on image with category colors.
    Returns annotated image.
    """
    out = image.copy()
    H, W = out.shape[:2]
    overlay = out.copy()

    for seg in segments:
        if seg.mask is None:
            continue
        color_bgr = seg.color[::-1]  # RGB → BGR

        # Fill mask
        overlay[seg.mask] = color_bgr

        if draw_contours:
            mask_u8 = seg.mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color_bgr, 2)

        if show_area and seg.area_pct > 0.5:
            # Label at centroid
            ys, xs = np.where(seg.mask)
            if len(xs):
                cx, cy = int(xs.mean()), int(ys.mean())
                label = f"{seg.category.replace('_',' ')} {seg.area_pct:.1f}%"
                if seg.area_m2 > 0:
                    label += f" ({seg.area_m2:.0f}m²)"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(out, (cx-2, cy-th-4), (cx+tw+2, cy+2),
                              (0, 0, 0), -1)
                cv2.putText(out, label, (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            tuple(int(c) for c in color_bgr), 1, cv2.LINE_AA)

    # Blend overlay
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    return out


def build_segment_summary(segments: List[SegmentResult]) -> Dict:
    """Build per-category area summary from segment results."""
    summary = {}
    for seg in segments:
        if seg.category not in summary:
            summary[seg.category] = {
                "count": 0,
                "total_area_pct": 0.0,
                "total_area_m2": 0.0,
                "max_confidence": 0.0,
            }
        s = summary[seg.category]
        s["count"] += 1
        s["total_area_pct"] = round(s["total_area_pct"] + seg.area_pct, 3)
        s["total_area_m2"] = round(s["total_area_m2"] + seg.area_m2, 2)
        s["max_confidence"] = max(s["max_confidence"], seg.confidence)
    return summary
