"""
Railway Monitor — Main Processing Pipeline
Handles: frame extraction · chainage interpolation · detection · section aggregation
"""

import cv2
import json
import time
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from src.detector import (
    GroundingDINODetector, FrameResult, annotate_frame,
    classify_phase, compute_progress_score, PHASES,
)
from src.sam2_engine import (
    SAM2Segmentor, draw_masks, build_segment_summary,
    compute_area_progress_score,
)
from src import database as db

log = logging.getLogger("railway.pipeline")

SECTION_SIZE_KM = 0.5   # 500m sections


# ── Frame Extractor ───────────────────────────────────────────────

class FrameExtractor:
    def __init__(
        self,
        output_dir: str,
        fps: float = 1.0,
        max_frames: int = 200,
        resize: Tuple[int, int] = (1280, 720),
    ):
        self.output_dir = Path(output_dir)
        self.fps = fps
        self.max_frames = max_frames
        self.resize = resize

    def extract(self, video_path: str, video_id: int,
                chainage_start: float, chainage_end: float) -> List[Dict]:
        vp = Path(video_path)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise IOError(f"Cannot open: {vp}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / src_fps

        step = max(1, int(src_fps / self.fps))
        indices = list(range(0, total_frames, step))
        if len(indices) > self.max_frames:
            step2 = len(indices) // self.max_frames
            indices = indices[::step2]

        log.info(f"Video: {vp.name} | {duration:.1f}s | extracting {len(indices)} frames "
                 f"| chainage {chainage_start:.1f}–{chainage_end:.1f} km")

        # Update video meta in DB
        db.update_video_meta(video_id, duration, total_frames, src_fps)

        out_dir = self.output_dir / vp.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        extracted = []
        for idx, fno in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
            ret, frame = cap.read()
            if not ret:
                continue
            if self.resize:
                frame = cv2.resize(frame, self.resize)

            ts = fno / src_fps
            # Interpolate chainage linearly along the video
            ratio = ts / duration if duration > 0 else 0
            chainage_km = chainage_start + ratio * (chainage_end - chainage_start)

            fname = f"frame_{idx:05d}_km{chainage_km:.3f}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

            extracted.append({
                "video_id": video_id,
                "video_name": vp.stem,
                "frame_index": idx,
                "frame_no": fno,
                "timestamp_sec": round(ts, 3),
                "chainage_km": round(chainage_km, 4),
                "frame_path": str(fpath),
            })

        cap.release()
        log.info(f"Extracted {len(extracted)} frames → {out_dir}")
        return extracted


# ── Section Aggregator ────────────────────────────────────────────

def aggregate_sections(
    results: List[FrameResult],
    video_meta: Dict,
    section_size_km: float = SECTION_SIZE_KM,
) -> List[Dict]:
    """Group frame results into chainage sections and compute per-section progress."""
    if not results:
        return []

    # Group by section
    sections: Dict[str, List[FrameResult]] = {}
    for r in results:
        # Section ID e.g. "km_042.0_042.5"
        sec_start = int(r.chainage_km / section_size_km) * section_size_km
        sec_end = sec_start + section_size_km
        sec_id = f"km_{sec_start:06.2f}_{sec_end:06.2f}"
        sections.setdefault(sec_id, []).append(r)

    aggregated = []
    for sec_id, frames in sections.items():
        # Pool all detections
        cat_counts: Dict[str, int] = {}
        cat_confs: Dict[str, List[float]] = {}
        all_confs = []

        for fr in frames:
            for cat, cnt in fr.category_counts.items():
                cat_counts[cat] = cat_counts.get(cat, 0) + cnt
            for cat, conf in fr.category_confidences.items():
                cat_confs.setdefault(cat, []).append(conf)
            for det in fr.detections:
                all_confs.append(det.confidence)

        # Best confidence per category for phase classification
        best_conf = {cat: max(vals) for cat, vals in cat_confs.items()}
        phase_id, phase_conf, _ = classify_phase(best_conf)
        progress_score = compute_progress_score(cat_counts)

        # Centroid chainage
        centroid = sum(f.chainage_km for f in frames) / len(frames)

        # GPS interpolation
        total_dist = video_meta["chainage_end_km"] - video_meta["chainage_start_km"]
        if total_dist > 0:
            ratio = (centroid - video_meta["chainage_start_km"]) / total_dist
        else:
            ratio = 0.5
        gps_lat = gps_lon = None
        if (video_meta.get("gps_lat_start") and video_meta.get("gps_lat_end")):
            gps_lat = video_meta["gps_lat_start"] + ratio * (
                video_meta["gps_lat_end"] - video_meta["gps_lat_start"])
            gps_lon = video_meta["gps_lon_start"] + ratio * (
                video_meta["gps_lon_end"] - video_meta["gps_lon_start"])

        aggregated.append({
            "section_id": sec_id,
            "chainage_km": round(centroid, 3),
            "survey_date": video_meta["survey_date"],
            "video_id": video_meta["id"],
            "phase_id": phase_id,
            "phase_name": PHASES[phase_id]["name"],
            "progress_score": progress_score,
            "dominant_categories": json.dumps(
                sorted(cat_counts, key=cat_counts.get, reverse=True)[:5]
            ),
            "frame_count": len(frames),
            "avg_confidence": round(
                sum(all_confs) / len(all_confs) if all_confs else 0, 4
            ),
            "gps_lat": round(gps_lat, 6) if gps_lat else None,
            "gps_lon": round(gps_lon, 6) if gps_lon else None,
        })

    return sorted(aggregated, key=lambda x: x["chainage_km"])


# ── Main Pipeline ─────────────────────────────────────────────────

class RailwayPipeline:
    def __init__(self, config: Dict):
        self.config = config
        self.output_dir = Path(config.get("output_dir", "output"))
        self.frames_dir = self.output_dir / "frames"
        self.annotated_dir = self.output_dir / "annotated"
        self.reports_dir = self.output_dir / "reports"
        for d in [self.frames_dir, self.annotated_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

        db.init_db()

        self.extractor = FrameExtractor(
            output_dir=str(self.frames_dir),
            fps=config.get("extraction_fps", 1.0),
            max_frames=config.get("max_frames", 200),
            resize=tuple(config.get("resize", [1280, 720])),
        )
        self.detector = GroundingDINODetector(
            device=config.get("device", "auto"),
            box_threshold=config.get("box_threshold", 0.28),
            text_threshold=config.get("text_threshold", 0.23),
            backend=config.get("backend", "transformers"),
            config_path=config.get("dino_config"),
            checkpoint_path=config.get("dino_checkpoint"),
        )
        # SAM2 segmentation (auto-fallback to bbox masks if not installed)
        self.use_sam2 = config.get("use_sam2", True)
        self.segmentor = SAM2Segmentor(
            device=config.get("device", "auto"),
            model_size=config.get("sam2_model_size", "tiny"),
            checkpoint_dir=config.get("sam2_checkpoint_dir", "models/sam2"),
        ) if self.use_sam2 else None
        self.drone_altitude_m = config.get("drone_altitude_m", 60.0)
        log.info(f"SAM2: {'enabled (' + (self.segmentor.model_size if self.segmentor and self.segmentor.available else 'bbox-fallback') + ')' if self.use_sam2 else 'disabled'}")

    def process_video(
        self,
        video_path: str,
        survey_date: str,
        chainage_start_km: float,
        chainage_end_km: float,
        zone: str = "Unknown",
        gps_start: Optional[Tuple[float, float]] = None,
        gps_end: Optional[Tuple[float, float]] = None,
        notes: str = "",
    ) -> Dict:
        """Process one video end-to-end. Returns section summary."""
        log.info(f"\n{'='*60}\n{video_path}\n{'='*60}")

        # Register in DB
        video_id = db.register_video(
            video_path, survey_date, chainage_start_km, chainage_end_km,
            zone, gps_start, gps_end, notes,
        )

        # Extract frames
        frames_meta = self.extractor.extract(
            video_path, video_id, chainage_start_km, chainage_end_km
        )

        # Detect
        results = self._process_frames(frames_meta)

        # Persist detections
        det_rows = []
        for r in results:
            for det in r.detections:
                det_rows.append({
                    "video_id": r.video_id,
                    "frame_index": r.frame_index,
                    "timestamp_sec": r.timestamp_sec,
                    "chainage_km": r.chainage_km,
                    "category": det.category,
                    "raw_label": det.label,
                    "confidence": det.confidence,
                    "bbox_x1": det.bbox[0], "bbox_y1": det.bbox[1],
                    "bbox_x2": det.bbox[2], "bbox_y2": det.bbox[3],
                    "area_pct": det.area_pct,
                })
        if det_rows:
            db.insert_detections_bulk(det_rows)

        # Aggregate sections
        video_meta = db.get_video_by_id(video_id)
        sections = aggregate_sections(results, video_meta,
                                      self.config.get("section_size_km", SECTION_SIZE_KM))
        for sec in sections:
            db.upsert_section_progress(sec)

        # Update temporal comparisons
        db.compute_and_store_temporal()

        # Save JSON report
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "run_id": run_id,
            "video": video_path,
            "survey_date": survey_date,
            "chainage_start_km": chainage_start_km,
            "chainage_end_km": chainage_end_km,
            "frames_processed": len(results),
            "sections": sections,
            "avg_progress": round(
                sum(s["progress_score"] for s in sections) / len(sections)
                if sections else 0, 1
            ),
        }
        rp = self.reports_dir / f"report_{Path(video_path).stem}_{run_id}.json"
        with open(rp, "w") as f:
            json.dump(report, f, indent=2)
        log.info(f"Report → {rp}")

        return report

    def _process_frames(self, frames_meta: List[Dict]) -> List[FrameResult]:
        results = []
        total = len(frames_meta)
        sam2_available = self.segmentor is not None

        for i, meta in enumerate(frames_meta):
            log.info(f"  Frame {i+1}/{total} | km={meta['chainage_km']:.2f} | t={meta['timestamp_sec']:.1f}s")
            image = cv2.imread(meta["frame_path"])
            if image is None:
                continue

            # Stage 1: Grounding DINO detection
            t0 = time.time()
            detections = self.detector.detect(image)
            dino_ms = round((time.time() - t0) * 1000, 1)

            # Stage 2: SAM2 segmentation
            segments = []
            segment_summary = {}
            sam2_ms = 0.0
            if sam2_available and detections:
                t1 = time.time()
                segments = self.segmentor.segment(
                    image, detections,
                    drone_altitude_m=self.drone_altitude_m,
                )
                sam2_ms = round((time.time() - t1) * 1000, 1)
                segment_summary = build_segment_summary(segments)

            inf_ms = dino_ms + sam2_ms

            cat_counts: Dict[str, int] = {}
            cat_confs: Dict[str, float] = {}
            for det in detections:
                cat_counts[det.category] = cat_counts.get(det.category, 0) + 1
                if det.confidence > cat_confs.get(det.category, 0):
                    cat_confs[det.category] = det.confidence

            phase_id, phase_conf, _ = classify_phase(cat_confs)

            # Use area-based progress if SAM2 available, else count-based
            if segments:
                progress = compute_area_progress_score(segments)
            else:
                progress = compute_progress_score(cat_counts)

            result = FrameResult(
                video_id=meta["video_id"],
                video_name=meta["video_name"],
                frame_index=meta["frame_index"],
                timestamp_sec=meta["timestamp_sec"],
                chainage_km=meta["chainage_km"],
                frame_path=meta["frame_path"],
                detections=detections,
                progress_score=progress,
                phase_id=phase_id,
                phase_name=PHASES[phase_id]["name"],
                phase_confidence=phase_conf,
                category_counts=cat_counts,
                category_confidences=cat_confs,
                inference_ms=inf_ms,
            )
            results.append(result)

            # Annotated frame with SAM2 masks
            ann_dir = self.annotated_dir / meta["video_name"]
            ann_dir.mkdir(exist_ok=True)
            if segments:
                ann = draw_masks(image, segments, alpha=0.40)
                ann = annotate_frame(ann, result)
            else:
                ann = annotate_frame(image, result)
            cv2.imwrite(str(ann_dir / f"ann_{Path(meta['frame_path']).name}"), ann)

            log.info(f"    DINO={len(detections)} dets/{dino_ms:.0f}ms | SAM2={'on' if segments else 'off'} | progress={progress}%")

        return results

    def generate_report_excel(self, output_path: str = None) -> str:
        """Export project-wide progress to Excel."""
        try:
            import openpyxl
            from openpyxl.styles import PatternFill, Font, Alignment
            from openpyxl.utils import get_column_letter
        except ImportError:
            log.error("openpyxl not installed. Run: pip install openpyxl")
            return ""

        wb = openpyxl.Workbook()

        # Sheet 1 — Section Progress
        ws = wb.active
        ws.title = "Section Progress"
        headers = ["Section ID", "Chainage (km)", "Survey Date",
                   "Phase", "Progress (%)", "Dominant Categories",
                   "Frame Count", "Avg Confidence", "GPS Lat", "GPS Lon"]
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="1F3864")
            cell.font = Font(bold=True, color="FFFFFF")

        color_map = {1:"6B7280", 2:"F59E0B", 3:"06B6D4", 4:"3B82F6", 5:"22C55E"}
        for row in db.get_section_progress_all():
            cats = json.loads(row["dominant_categories"]) if row["dominant_categories"] else []
            ws.append([
                row["section_id"], row["chainage_km"], row["survey_date"],
                f"Phase {row['phase_id']}: {row['phase_name']}",
                row["progress_score"], ", ".join(cats),
                row["frame_count"], row["avg_confidence"],
                row.get("gps_lat", ""), row.get("gps_lon", ""),
            ])
            # Color by phase
            fill_color = color_map.get(row["phase_id"], "EEEEEE")
            for c in ws[ws.max_row]:
                c.fill = PatternFill("solid", fgColor=fill_color + "40")

        for i, _ in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(i)].width = 18

        # Sheet 2 — Temporal Comparison
        ws2 = wb.create_sheet("Temporal Comparison")
        ws2.append(["Section", "Chainage", "Date From", "Date To",
                    "Score From", "Score To", "Progress Delta", "Stalled?"])
        for cell in ws2[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F3864")
        dates = db.get_survey_dates()
        for i in range(len(dates) - 1):
            for row in db.get_temporal_comparison(dates[i], dates[i+1]):
                ws2.append([
                    row["section_id"], row["chainage_km"],
                    row["date_from"], row["date_to"],
                    row["score_from"], row["score_to"],
                    round(row["progress_delta"], 2),
                    "YES" if row["stalled"] else "No",
                ])
                if row["stalled"]:
                    for c in ws2[ws2.max_row]:
                        c.fill = PatternFill("solid", fgColor="FFCCCC")

        for i in range(1, 9):
            ws2.column_dimensions[get_column_letter(i)].width = 16

        # Sheet 3 — Summary
        ws3 = wb.create_sheet("Summary")
        summary = db.get_project_summary()
        for k, v in summary.items():
            ws3.append([k.replace("_", " ").title(), v])

        path = output_path or str(self.reports_dir / f"railway_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        wb.save(path)
        log.info(f"Excel report → {path}")
        return path
