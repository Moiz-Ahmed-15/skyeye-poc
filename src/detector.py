"""
detector.py — YOLOv8 + ByteTrack inference wrapper.

Uses model.track() instead of model.predict() so every detected object
gets a persistent track ID across frames. The track ID is what the
FlagManager uses to fire each flag exactly once per unique object.
"""

import torch
from ultralytics import YOLO
from config import MODEL_SIZE, TARGET_CLASSES, CONFIDENCE_THRESHOLD, IOU_THRESHOLD


class ObjectDetector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Detector] Using device: {self.device}")

        self.model = YOLO(MODEL_SIZE)
        self.model.to(self.device)

        self.class_names = self.model.names  # {id: name}
        self.target_ids  = {
            cls_id for cls_id, name in self.class_names.items()
            if name in TARGET_CLASSES
        }

        print(f"[Detector] Watching for: {TARGET_CLASSES}")
        print(f"[Detector] Mapped class IDs: {self.target_ids}")

    def detect(self, frame) -> list[dict]:
        """
        Run tracked inference on a single BGR frame.

        Returns list of dicts:
            {
                'track_id':   int   — persistent ID across frames (None if tracking lost)
                'class_id':   int,
                'class_name': str,
                'confidence': float,
                'bbox':       [x1, y1, x2, y2]
            }
        """
        results = self.model.track(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            tracker="bytetrack.yaml",   # built into Ultralytics
            persist=True,               # keep tracklet state between frames
            verbose=False,
            device=self.device,
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in self.target_ids:
                continue

            # box.id is None if the tracker hasn't assigned an ID yet
            track_id = int(box.id[0]) if box.id is not None else None

            detections.append({
                "track_id":   track_id,
                "class_id":   cls_id,
                "class_name": self.class_names[cls_id],
                "confidence": float(box.conf[0]),
                "bbox":       [int(v) for v in box.xyxy[0].tolist()],
            })

        return detections