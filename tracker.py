import numpy as np
from ultralytics import YOLO
from detector import Detection, COCO_CLASSES
import logging

logger = logging.getLogger(__name__)


class TrackedPerson:
    """State for a single tracked person."""

    def __init__(self, track_id: int, bbox: tuple):
        self.track_id = track_id
        self.bbox = bbox
        self.frames_missing = 0
        self.first_seen: float = 0.0
        self.last_seen: float = 0.0
        self.left_area: bool = False

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class Tracker:
    """
    Wraps Ultralytics built-in ByteTrack for person tracking.
    Assigns persistent IDs to people and detects when they leave.
    """

    def __init__(self, model_path: str = "yolov8n.pt",
                 conf_threshold: float = 0.4,
                 device: str = "auto",
                 max_missing_frames: int = 30):
        if device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.conf_threshold = conf_threshold
        self.max_missing_frames = max_missing_frames

        logger.info(f"Loading tracker model on {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)

        self.tracked_people: dict[int, TrackedPerson] = {}
        self._frame_time: float = 0.0

    def update(self, frame: np.ndarray, timestamp: float) -> list[TrackedPerson]:
        """
        Run tracking on frame. Returns list of currently active TrackedPerson objects.
        People that disappear for max_missing_frames are marked as left.
        """
        self._frame_time = timestamp

        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf_threshold,
            classes=[COCO_CLASSES["person"]],
            verbose=False,
            device=self.device,
            tracker="bytetrack.yaml",
        )

        active_ids: set[int] = set()

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if box.id is None:
                    continue
                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                active_ids.add(track_id)

                if track_id not in self.tracked_people:
                    person = TrackedPerson(track_id, (x1, y1, x2, y2))
                    person.first_seen = timestamp
                    self.tracked_people[track_id] = person
                    logger.debug(f"New person detected: ID {track_id}")
                else:
                    self.tracked_people[track_id].bbox = (x1, y1, x2, y2)
                    self.tracked_people[track_id].frames_missing = 0

                self.tracked_people[track_id].last_seen = timestamp

        # Increment missing counter for IDs not seen this frame
        for track_id, person in self.tracked_people.items():
            if track_id not in active_ids:
                person.frames_missing += 1
                if (person.frames_missing >= self.max_missing_frames
                        and not person.left_area):
                    person.left_area = True
                    logger.info(f"Person ID {track_id} has left the area.")

        # Return only currently visible people
        return [p for p in self.tracked_people.values()
                if p.track_id in active_ids]

    def get_left_persons(self) -> list[TrackedPerson]:
        """Returns persons that have left the monitored area."""
        return [p for p in self.tracked_people.values() if p.left_area]

    def purge_old_tracks(self, max_age_frames: int = 300):
        """Remove very old disappeared tracks to free memory."""
        to_remove = [
            tid for tid, p in self.tracked_people.items()
            if p.frames_missing > max_age_frames
        ]
        for tid in to_remove:
            del self.tracked_people[tid]
