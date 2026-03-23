"""
detector_sahi.py — Drop-in replacement for detector.py using SAHI sliced inference.

SAHI (Slicing Aided Hyper Inference) splits each frame into overlapping tiles
and runs YOLOv8 on each tile independently before merging results. This makes
it significantly better at detecting:
  - Partially occluded objects (cars behind trees, people behind walls)
  - Small objects at altitude (vehicles at 100–150m AGL)

Usage: in main.py swap:
    from detector import ObjectDetector
  for:
    from detector_sahi import ObjectDetector
"""

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from config import MODEL_SIZE, TARGET_CLASSES, CONFIDENCE_THRESHOLD


# ─── Slicing parameters ───────────────────────────────────────────────────────
# These are tuned for 1080p/4K footage shot at 50–150m AGL.
# Increase SLICE_SIZE if your video resolution is lower than 1080p.
# Increase OVERLAP if objects are very frequently cut across tile edges.

SLICE_SIZE       = 512   # width and height of each tile in pixels
OVERLAP_RATIO    = 0.3   # 30% overlap between adjacent tiles (horizontal & vertical)
FULL_FRAME_PRED  = True  # also run inference on the full unsliced frame


class ObjectDetector:
    def __init__(self):
        print("[Detector] Initialising SAHI + YOLOv8 ...")

        self.model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=MODEL_SIZE,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device="cuda",
        )

        self.target_classes = set(TARGET_CLASSES)

        print(f"[Detector] SAHI ready")
        print(f"[Detector] Tile size:  {SLICE_SIZE}×{SLICE_SIZE}px  |  overlap: {OVERLAP_RATIO:.0%}")
        print(f"[Detector] Watching:   {TARGET_CLASSES}")

    def detect(self, frame) -> list[dict]:
        """
        Run sliced inference on a single BGR numpy frame.

        Returns list of dicts:
            {
                'class_id':   int,
                'class_name': str,
                'confidence': float,
                'bbox':       [x1, y1, x2, y2]   # absolute pixel coords
            }
        """
        # SAHI expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = get_sliced_prediction(
            rgb,
            self.model,
            slice_height=SLICE_SIZE,
            slice_width=SLICE_SIZE,
            overlap_height_ratio=OVERLAP_RATIO,
            overlap_width_ratio=OVERLAP_RATIO,
            perform_standard_pred=FULL_FRAME_PRED,
            # NMM (Non-Maximum Merging) handles duplicate boxes across tile edges
            # better than standard NMS for partially visible objects
            postprocess_type="NMM",
            postprocess_match_threshold=0.5,
            verbose=0,
        )

        detections = []
        for obj in result.object_prediction_list:
            cls = obj.category.name
            if cls not in self.target_classes:
                continue

            x1, y1, x2, y2 = obj.bbox.to_xyxy()
            detections.append({
                "class_id":   obj.category.id,
                "class_name": cls,
                "confidence": round(obj.score.value, 3),
                "bbox":       [int(x1), int(y1), int(x2), int(y2)],
            })

        return detections