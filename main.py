"""
NVR Live Camera Behavior Monitoring System
==========================================
Entry point. Reads an RTSP stream, detects objects, tracks people,
analyzes behavior, and outputs structured JSON results.

Usage:
    python main.py --rtsp "rtsp://user:pass@192.168.1.100:554/stream"
    python main.py --rtsp "rtsp://..." --show          # display live window
    python main.py --rtsp "rtsp://..." --output-json   # write per-frame JSON logs
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone

import cv2

from camera_stream import CameraStream
from detector import Detector
from tracker import Tracker
from behavior_analysis import BehaviorAnalyzer

# ── Logging setup ──────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "output", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOG_DIR, "monitor.log")),
    ],
)
logger = logging.getLogger("main")


# ── Drawing helpers ─────────────────────────────────────────────────────────────
COLOR_PERSON  = (0, 255, 0)
COLOR_BAG     = (0, 165, 255)
COLOR_PHONE   = (255, 0, 0)
COLOR_LAPTOP  = (255, 255, 0)
COLOR_HAT     = (0, 255, 255)
COLOR_LEFT    = (0, 0, 255)


def draw_detections(frame, detections, tracked_persons, analysis):
    """Overlay bounding boxes and behavior labels onto the frame."""
    # Draw non-person detections
    for det in detections:
        if det.class_name == "person":
            continue
        color = (
            COLOR_BAG    if det.class_id in {24, 26, 28} else
            COLOR_PHONE  if det.class_name == "cell phone" else
            COLOR_LAPTOP if det.class_name == "laptop" else
            COLOR_HAT    if det.class_name == "hat" else
            (200, 200, 200)
        )
        x1, y1, x2, y2 = map(int, det.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{det.class_name} {det.confidence:.2f}",
                    (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Draw tracked persons with behavior labels
    behavior_map = {pb.track_id: pb for pb in analysis.people}
    for person in tracked_persons:
        x1, y1, x2, y2 = map(int, person.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_PERSON, 2)

        pb = behavior_map.get(person.track_id)
        label = f"ID:{person.track_id}"
        if pb:
            if pb.using_mobile:
                label += " [PHONE]"
            if pb.using_laptop:
                label += " [LAPTOP]"
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_PERSON, 2)

    # HUD overlay
    hud_lines = [
        f"People: {analysis.people_count}",
        f"Bags:   {analysis.bag_count}",
        f"Hats:   {analysis.hat_count}",
        f"Left:   {len(analysis.left_area)}",
    ]
    for i, line in enumerate(hud_lines):
        cv2.putText(frame, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return frame


# ── Main loop ───────────────────────────────────────────────────────────────────

def run(args):
    stream   = CameraStream(args.rtsp)
    detector = Detector(
        model_path=args.model,
        hat_model_path=args.hat_model or None,
        conf_threshold=args.conf,
    )
    tracker  = Tracker(
        model_path=args.model,
        conf_threshold=args.conf,
        max_missing_frames=args.missing_frames,
    )
    analyzer = BehaviorAnalyzer()

    output_path = os.path.join(
        os.path.dirname(__file__), "output",
        f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info("Monitoring started. Press 'q' to quit.")

    frame_idx   = 0
    fps_timer   = time.time()
    fps_display = 0.0

    try:
        while True:
            ok, frame = stream.read_frame()
            if not ok:
                continue

            timestamp = datetime.now(timezone.utc).isoformat()
            now       = time.time()

            # Detection (all object classes)
            detections = detector.detect(frame)

            # Tracking (persons only, with persistent IDs)
            tracked_persons = tracker.update(frame, now)
            left_persons    = tracker.get_left_persons()

            # Behavior analysis
            analysis = analyzer.analyze(detections, tracked_persons, left_persons)
            result   = analysis.to_dict(timestamp)

            # Console output every 30 frames
            if frame_idx % 30 == 0:
                logger.info(json.dumps(result))

            # JSON log file
            if args.output_json:
                with open(output_path, "a") as f:
                    f.write(json.dumps(result) + "\n")

            # FPS counter
            frame_idx += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_display = frame_idx / elapsed
                frame_idx  = 0
                fps_timer  = time.time()
                # Purge stale tracks once per second
                tracker.purge_old_tracks()

            # Live display
            if args.show:
                draw_detections(frame, detections, tracked_persons, analysis)
                cv2.putText(frame, f"FPS: {fps_display:.1f}",
                            (frame.shape[1] - 110, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.imshow("NVR Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit signal received.")
                    break

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        stream.release()
        cv2.destroyAllWindows()
        logger.info("Monitoring stopped.")


def parse_args():
    p = argparse.ArgumentParser(
        description="NVR Live Camera Behavior Monitoring System"
    )
    p.add_argument(
        "--rtsp", required=True,
        help='RTSP URL, e.g. rtsp://user:pass@192.168.1.100:554/stream'
    )
    p.add_argument(
        "--model", default="yolov8n.pt",
        help="YOLOv8/v9 model weights (default: yolov8n.pt, auto-downloaded)"
    )
    p.add_argument(
        "--hat-model", default=None,
        help="Optional path to a custom hat-detection YOLO model"
    )
    p.add_argument(
        "--conf", type=float, default=0.4,
        help="Detection confidence threshold (default: 0.4)"
    )
    p.add_argument(
        "--missing-frames", type=int, default=30,
        help="Frames before a person is marked as left (default: 30)"
    )
    p.add_argument(
        "--show", action="store_true",
        help="Display live annotated video window"
    )
    p.add_argument(
        "--output-json", action="store_true",
        help="Write per-frame JSON results to output/ directory"
    )
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
