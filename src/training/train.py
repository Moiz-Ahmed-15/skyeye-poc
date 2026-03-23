"""
train.py — Fine-tune YOLOv8 on VisDrone dataset.

Run after prepare_visdrone.py has finished.

Usage:
    python train.py

Trained weights will be saved to:
    runs/detect/visdrone/weights/best.pt   ← use this in config.py
    runs/detect/visdrone/weights/last.pt   ← use this to resume
"""

from pathlib import Path
from ultralytics import YOLO


# ─── Training config ──────────────────────────────────────────────────────────

# Starting checkpoint — yolov8s.pt gives best speed/accuracy tradeoff for UAV
# Options: yolov8n.pt (fastest) → yolov8s.pt → yolov8m.pt (most accurate)
BASE_MODEL   = "yolov8s.pt"

DATASET_YAML = "VisDrone.yaml"   # Ultralytics built-in — auto-downloads dataset

TRAIN_CONFIG = {
    "data":        DATASET_YAML,
    "epochs":      100,
    "imgsz":       1280,       # VisDrone images are high-res; larger imgsz = better small object detection
    "batch":       -1,          # Lower if you hit VRAM limit on RTX 3060 (6GB) — try 4
    "workers":     16,
    "device":      "0",        # GPU 0
    "project":     "runs/detect",
    "name":        "visdrone",
    "exist_ok":    True,       # Resume-friendly: won't error if folder exists
    "pretrained":  True,

    # ── Augmentation — important for aerial/occluded object generalisation ──
    "degrees":     15.0,       # Random rotation (UAV banking)
    "translate":   0.1,
    "scale":       0.5,
    "flipud":      0.1,        # Vertical flip — unusual ground perspective
    "fliplr":      0.5,
    "mosaic":      1.0,        # Mosaic augmentation — critical for small objects
    "mixup":       0.1,
    "copy_paste":  0.3,        # Simulates occlusion by pasting objects over backgrounds

    # ── Optimiser ───────────────────────────────────────────────────────────
    "optimizer":   "AdamW",
    "lr0":         0.001,
    "lrf":         0.01,       # Final LR = lr0 * lrf
    "warmup_epochs": 3,
    "cos_lr":      True,

    # ── Regularisation ──────────────────────────────────────────────────────
    "dropout":     0.0,
    "weight_decay": 0.0005,

    # ── Loss weights — upweight box loss for small object precision ─────────
    "box":         7.5,
    "cls":         0.5,
    "dfl":         1.5,

    # ── Logging ─────────────────────────────────────────────────────────────
    "plots":       True,       # Save training curves and confusion matrix
    "save":        True,
    "save_period": 10,         # Save checkpoint every 10 epochs
    "val":         True,
}


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    yaml_path = Path(DATASET_YAML)
    if not yaml_path.exists():
        print(f"[ERROR] Dataset YAML not found: {yaml_path}")
        print("        Run prepare_visdrone.py first.")
        return

    print("\n" + "="*55)
    print("  YOLOv8 Fine-tuning on VisDrone")
    print("="*55)
    print(f"  Base model : {BASE_MODEL}")
    print(f"  Dataset    : {DATASET_YAML}")
    print(f"  Image size : {TRAIN_CONFIG['imgsz']}")
    print(f"  Epochs     : {TRAIN_CONFIG['epochs']}")
    print(f"  Batch size : {TRAIN_CONFIG['batch']}")
    print("="*55 + "\n")

    model = YOLO(BASE_MODEL)
    results = model.train(**TRAIN_CONFIG)

    best_weights = Path("runs/detect/visdrone/weights/best.pt")
    print("\n" + "="*55)
    print("  Training complete.")
    print(f"  Best weights: {best_weights.resolve()}")
    print("\n  Update config.py:")
    print(f'    MODEL_SIZE = "{best_weights}"')
    print("="*55 + "\n")

    # Quick validation pass on the val split
    print("Running validation on val split ...")
    model.val(data=DATASET_YAML, imgsz=TRAIN_CONFIG["imgsz"])


if __name__ == "__main__":
    main()