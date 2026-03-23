"""
flagging.py — Alert logic, logging, and frame saving on detection events.

Flags each unique object exactly ONCE using its ByteTrack track ID.
If the tracker loses an object and reassigns a new ID on reappearance,
that counts as a new sighting — which is the correct behaviour for a
surveillance system (object left and came back).

For detections where the tracker hasn't assigned an ID yet (track_id=None),
falls back to a per-class cooldown so those frames aren't silently dropped.

Saved output structure:
    detections/
    ├── frames/
    │   └── 0042_track01_person_0.82_t4.27s.jpg
    └── crops/
        └── 0042_track01_person_0.82_t4.27s_crop.jpg
"""

import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from config import FLAG_COOLDOWN_SECONDS, FLAG_LOG_PATH


# ─── Output directories ───────────────────────────────────────────────────────
OUTPUT_DIR = Path("detections")
FRAMES_DIR = OUTPUT_DIR / "frames"
CROPS_DIR  = OUTPUT_DIR / "crops"

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Toggle saving ────────────────────────────────────────────────────────────
SAVE_DETECTIONS = True  # Write flag events to detections.jsonl
SAVE_FRAMES     = True  # Save full annotated frame on each flag event
SAVE_CROPS      = True  # Save tight crop of the detected object on each flag event

# Padding added around the bounding box for crop saves (pixels)
CROP_PADDING = 20

# JPEG save quality (0–100)
SAVE_QUALITY = 92


class FlagManager:
    def __init__(self):
        # Track IDs we have already flagged — core deduplication
        self._flagged_ids: set[int] = set()

        # Fallback cooldown for untracked detections (track_id=None)
        self._class_cooldown: dict[str, float] = {}

        self._log_file    = open(FLAG_LOG_PATH, "a") if SAVE_DETECTIONS else None
        self._event_count = 0

        print(f"[Flagging] Mode:            track-ID deduplication")
        print(f"[Flagging] Logging to:      {FLAG_LOG_PATH}")
        print(f"[Flagging] Full frames  →   {FRAMES_DIR}")
        print(f"[Flagging] Cropped frames → {CROPS_DIR}")

    def process(
        self,
        detections: list,
        frame,           # Original BGR numpy frame (clean, for crops)
        annotated_frame, # Frame with bounding boxes already drawn
        frame_index: int,
        fps: float,
    ):
        timestamp  = datetime.utcnow().isoformat()
        video_time = frame_index / fps if fps > 0 else 0

        for det in detections:
            track_id = det.get("track_id")
            cls      = det["class_name"]

            if track_id is not None:
                # ── Primary path: track ID seen before → skip ────────────────
                if track_id in self._flagged_ids:
                    continue
                self._flagged_ids.add(track_id)
            else:
                # ── Fallback: no track ID yet — use per-class cooldown ────────
                now  = time.time()
                last = self._class_cooldown.get(cls, 0)
                if now - last < FLAG_COOLDOWN_SECONDS:
                    continue
                self._class_cooldown[cls] = now

            self._event_count += 1

            # Filename stem — includes track ID when available
            tid_str = f"track{track_id:03d}" if track_id is not None else "untracked"
            stem = (
                f"{frame_index:06d}"
                f"_{tid_str}"
                f"_{cls}"
                f"_{det['confidence']:.2f}"
                f"_t{video_time:.2f}s"
            )

            frame_path = self._save_full_frame(annotated_frame, stem) if SAVE_FRAMES else None
            crop_path  = self._save_crop(frame, det["bbox"], stem)     if SAVE_CROPS  else None

            event = {
                "event_id":       self._event_count,
                "timestamp":      timestamp,
                "video_time_sec": round(video_time, 2),
                "frame":          frame_index,
                "track_id":       track_id,
                "class":          cls,
                "confidence":     round(det["confidence"], 3),
                "bbox":           det["bbox"],
                "saved_frame":    str(frame_path) if frame_path else None,
                "saved_crop":     str(crop_path)  if crop_path  else None,
                "gps":            {"lat": None, "lon": None, "alt_m": None},
            }

            self._log_flag(event)
            self._send_to_server(event)

    # ─── Frame saving ─────────────────────────────────────────────────────────

    def _save_full_frame(self, annotated_frame, stem: str) -> Path:
        path = FRAMES_DIR / f"{stem}.jpg"
        cv2.imwrite(str(path), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
        return path

    def _save_crop(self, frame, bbox: list[int], stem: str) -> Path:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1c = max(0, x1 - CROP_PADDING)
        y1c = max(0, y1 - CROP_PADDING)
        x2c = min(w, x2 + CROP_PADDING)
        y2c = min(h, y2 + CROP_PADDING)
        crop = frame[y1c:y2c, x1c:x2c]
        path = CROPS_DIR / f"{stem}_crop.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
        return path

    # ─── Logging & relay ─────────────────────────────────────────────────────

    def _log_flag(self, event: dict):
        if SAVE_DETECTIONS and self._log_file:
            self._log_file.write(json.dumps(event) + "\n")
            self._log_file.flush()
        tid = f"track={event['track_id']}" if event["track_id"] is not None else "untracked"
        print(
            f"[FLAG #{event['event_id']}] "
            f"{event['class'].upper()} {event['confidence']:.0%} | "
            f"{tid} | "
            f"t={event['video_time_sec']}s | "
            f"frame={event['frame']}"
        )

    def _send_to_server(self, event: dict):
        """
        Stubbed — replace with real HTTP POST when server is ready.

        import requests
        requests.post("https://your-server.com/api/flag", json=event, timeout=3)
        """
        pass

    def close(self):
        if self._log_file:
            self._log_file.close()
        print(f"\n[Flagging] Done. {self._event_count} unique objects flagged.")
        print(f"[Flagging] Total track IDs seen: {len(self._flagged_ids)}")