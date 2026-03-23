# config.py — tweak everything from here

VIDEO_PATH = "../sample_video2.mp4"   # Path to your test video

# YOLO model size: n=nano, s=small, m=medium, l=large
# Start with 'yolov8s.pt' — good balance of speed and accuracy
MODEL_SIZE = "../models/pretrained_vis-drone-best.pt"  # ← after training
# MODEL_SIZE = "yolov8s.pt"

# Objects to watch for — must match COCO class names
# Full list: https://docs.ultralytics.com/datasets/detect/coco/
TARGET_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
    "house"
]

CONFIDENCE_THRESHOLD = 0.60     # Min confidence to count as detection
IOU_THRESHOLD = 0.45            # NMS overlap threshold

# Flagging config
FLAG_COOLDOWN_SECONDS = 3.0     # Min time between flags for same class
FLAG_LOG_PATH = "detections.jsonl"  # Local log file (one JSON per line)

# Display
SHOW_WINDOW = True              # Set False for headless/benchmark mode
WINDOW_WIDTH = 1280