import numpy as np
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

# COCO class IDs relevant to this project
COCO_CLASSES = {
    "person": 0,
    "backpack": 24,
    "handbag": 26,
    "suitcase": 28,
    "laptop": 63,
    "cell phone": 67,
}

BAG_CLASS_IDS = {24, 26, 28}  # backpack, handbag, suitcase
DEVICE_CLASS_IDS = {63, 67}    # laptop, cell phone

# Hat is not in COCO; requires a custom model.
# Set HAT_MODEL_PATH in config to enable hat detection.
HAT_CLASS_ID = None


class Detection:
    """Represents a single detection result."""

    __slots__ = ("class_id", "class_name", "confidence", "bbox", "track_id")

    def __init__(self, class_id: int, class_name: str, confidence: float,
                 bbox: tuple, track_id: int | None = None):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox          # (x1, y1, x2, y2)
        self.track_id = track_id  # assigned by tracker

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    def iou(self, other: "Detection") -> float:
        ax1, ay1, ax2, ay2 = self.bbox
        bx1, by1, bx2, by2 = other.bbox
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class Detector:
    """YOLOv8/v9 object detector for NVR monitoring."""

    def __init__(self, model_path: str = "yolov8n.pt",
                 hat_model_path: str | None = None,
                 conf_threshold: float = 0.4,
                 device: str = "auto"):
        self.conf_threshold = conf_threshold

        if device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Loading YOLO model: {model_path} on {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # Optional dedicated hat model
        self.hat_model = None
        if hat_model_path:
            logger.info(f"Loading hat model: {hat_model_path}")
            self.hat_model = YOLO(hat_model_path)
            self.hat_model.to(self.device)

        # Filter to only the classes we care about
        self.target_classes = list(COCO_CLASSES.values())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a frame. Returns list of Detection objects."""
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            classes=self.target_classes,
            verbose=False,
            device=self.device,
        )

        detections = self._parse_results(results)

        # Append hat detections if dedicated model is available
        if self.hat_model:
            hat_results = self.hat_model.predict(
                frame, conf=self.conf_threshold, verbose=False, device=self.device
            )
            for r in hat_results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    detections.append(Detection(
                        class_id=-1,
                        class_name="hat",
                        confidence=float(box.conf[0]),
                        bbox=(x1, y1, x2, y2),
                    ))

        return detections

    def _parse_results(self, results) -> list[Detection]:
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                ))
        return detections
