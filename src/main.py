"""
main.py — Main detection loop for UAV Detection PoC
"""

import cv2
import time
from config import VIDEO_PATH, SHOW_WINDOW, WINDOW_WIDTH
from detector import ObjectDetector
from flagging import FlagManager

# ─── Color palette (BGR) ──────────────────────────────────────────────────────
COLORS = {
    "person":     (0, 255, 120),
    "car":        (0, 180, 255),
    "truck":      (0, 100, 255),
    "bus":        (255, 180, 0),
    "motorcycle": (255, 60, 180),
    "bicycle":    (200, 255, 0),
    "airplane":   (255, 255, 0),
    "boat":       (0, 255, 255),
}
DEFAULT_COLOR = (200, 200, 200)


def draw_detections(frame, detections):
    """Draw bounding boxes + labels onto frame. Returns a new annotated copy."""
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls   = det["class_name"]
        conf  = det["confidence"]
        color = COLORS.get(cls, DEFAULT_COLOR)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        tid        = det.get("track_id")
        label      = f"#{tid} {cls} {conf:.0%}" if tid is not None else f"{cls} {conf:.0%}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out,
                      (x1, y1 - label_size[1] - 8),
                      (x1 + label_size[0] + 4, y1),
                      color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def draw_hud(frame, fps, frame_idx, total_frames, det_count):
    h, w = frame.shape[:2]
    progress = frame_idx / total_frames if total_frames else 0

    cv2.putText(frame,
                f"FPS: {fps:.1f}  |  Detections: {det_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Progress bar at bottom
    bar_w = int(w * progress)
    cv2.rectangle(frame, (0, h - 6), (w, h), (60, 60, 60), -1)
    cv2.rectangle(frame, (0, h - 6), (bar_w, h), (0, 200, 100), -1)
    return frame


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[Error] Cannot open video: {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[Video] {total_frames} frames @ {src_fps:.1f} FPS  |  source: {VIDEO_PATH}")

    detector = ObjectDetector()
    flagger  = FlagManager()

    frame_idx   = 0
    fps_display = 0.0
    t_prev      = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Info] End of video.")
            break

        # ── Inference ────────────────────────────────────────────────────────
        detections = detector.detect(frame)

        # ── Annotate a copy of the raw frame ─────────────────────────────────
        annotated = draw_detections(frame, detections)

        # ── Flagging — pass BOTH raw (for clean crops) and annotated (for saves)
        flagger.process(
            detections    = detections,
            frame         = frame,          # clean, no annotations
            annotated_frame = annotated,    # with boxes drawn
            frame_index   = frame_idx,
            fps           = src_fps,
        )

        # ── FPS meter ─────────────────────────────────────────────────────────
        t_now       = time.perf_counter()
        fps_display = 0.9 * fps_display + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
        t_prev      = t_now

        # ── Display ───────────────────────────────────────────────────────────
        if SHOW_WINDOW:
            display = draw_hud(annotated, fps_display, frame_idx, total_frames, len(detections))
            scale   = WINDOW_WIDTH / display.shape[1]
            display = cv2.resize(display, (WINDOW_WIDTH, int(display.shape[0] * scale)))
            cv2.imshow("UAV Detection PoC", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[Info] Quit by user.")
                break
            elif key == ord(' '):
                cv2.waitKey(0)          # Spacebar = pause/resume

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    flagger.close()
    print(f"[Done] Processed {frame_idx} frames.")


if __name__ == "__main__":
    main()