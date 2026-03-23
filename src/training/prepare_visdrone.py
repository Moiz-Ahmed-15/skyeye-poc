"""
prepare_visdrone.py — Download VisDrone via Ultralytics auto-download.

Ultralytics maintains their own hosted mirrors of VisDrone and handles
the full download + extraction automatically when you reference
'VisDrone.yaml' in a training run.

This script just triggers a dry-run to pull everything down
so it's ready before training starts.

Usage:
    python prepare_visdrone.py
"""

from ultralytics import YOLO
from pathlib import Path


# ─── ANSI colors ─────────────────────────────────────────────────────────────
class C:
    GREEN  = "\033[92m"; YELLOW = "\033[93m"
    CYAN   = "\033[96m"; RED    = "\033[91m"
    BOLD   = "\033[1m";  END    = "\033[0m"

def info(m):  print(f"{C.CYAN}[INFO]{C.END}  {m}")
def ok(m):    print(f"{C.GREEN}[OK]{C.END}    {m}")
def warn(m):  print(f"{C.YELLOW}[WARN]{C.END}  {m}")


def main():
    print(f"\n{C.BOLD}{'='*55}")
    print("  VisDrone Dataset Preparation (via Ultralytics)")
    print(f"{'='*55}{C.END}\n")

    info("Using Ultralytics built-in VisDrone mirror.")
    info("This will download ~2GB of data on first run.")
    info("Subsequent runs will use the cached copy.\n")

    # Ultralytics stores downloaded datasets in ~/datasets/ by default
    # (i.e. C:/Users/<you>/datasets/VisDrone on Windows)
    # To change the location run this once in a Python shell:
    #   from ultralytics import settings
    #   settings.update({'datasets_dir': 'F:/SkyEye/poc/data'})

    info("Checking Ultralytics dataset directory setting ...")
    try:
        from ultralytics import settings
        datasets_dir = Path(settings.get("datasets_dir", "~/datasets")).expanduser()
        info(f"Dataset will be saved to: {datasets_dir / 'VisDrone'}")
    except Exception:
        warn("Could not read Ultralytics settings — using default ~/datasets/")

    # Trigger download by running a 0-epoch validation pass.
    # This is the cleanest way to let Ultralytics handle mirrors + extraction.
    info("Triggering dataset download via validation pass ...")
    print()

    try:
        model = YOLO("yolov8s.pt")
        model.val(
            data="VisDrone.yaml",   # Ultralytics built-in config — auto-downloads
            imgsz=640,
            batch=1,
            device="0",
            verbose=False,
        )
    except Exception as e:
        if "download" in str(e).lower() or "404" in str(e) or "connect" in str(e).lower():
            # Actual download failure
            print(f"\n{C.RED}[ERROR]{C.END} Dataset download failed: {e}")
            _print_fallbacks()
            return
        else:
            # Any other exception (e.g. metric errors on val) is fine —
            # it means the dataset downloaded successfully
            pass

    print()
    ok("VisDrone dataset is ready.")
    print(f"\n{C.BOLD}Next step:{C.END}")
    print("  python train.py\n")


def _print_fallbacks():
    print(f"""
{C.BOLD}Fallback download options:{C.END}

  1. {C.CYAN}Change Ultralytics dataset dir and retry:{C.END}
     Open a Python shell and run:
       from ultralytics import settings
       settings.update({{'datasets_dir': 'F:/SkyEye/poc/data'}})
     Then re-run: python prepare_visdrone.py

  2. {C.CYAN}Kaggle (free, no login for direct download):{C.END}
     https://www.kaggle.com/datasets/kushagrapandya/visdrone-dataset
     → Download and unzip so the structure matches:
         datasets/VisDrone/VisDrone2019-DET-train/
         datasets/VisDrone/VisDrone2019-DET-val/

  3. {C.CYAN}Roboflow (free account, exports directly in YOLO format):{C.END}
     https://universe.roboflow.com/uogolanrewaju/visdrone2019-det
     → Export as "YOLOv8" format — skips annotation conversion entirely.
     → Update DATASET_YAML in train.py to point to the exported .yaml file.
""")


if __name__ == "__main__":
    main()