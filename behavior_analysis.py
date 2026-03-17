import numpy as np
from detector import Detection, BAG_CLASS_IDS, DEVICE_CLASS_IDS
from tracker import TrackedPerson
import logging

logger = logging.getLogger(__name__)

# Proximity thresholds (fraction of person bounding-box height)
PHONE_PROXIMITY_RATIO = 0.6   # phone must be within 60% of person height
LAPTOP_PROXIMITY_RATIO = 1.2  # laptop can be further (on desk in front)


def _bbox_distance(a_bbox: tuple, b_bbox: tuple) -> float:
    """Euclidean distance between bounding-box centers."""
    ax = (a_bbox[0] + a_bbox[2]) / 2
    ay = (a_bbox[1] + a_bbox[3]) / 2
    bx = (b_bbox[0] + b_bbox[2]) / 2
    by = (b_bbox[1] + b_bbox[3]) / 2
    return float(np.hypot(ax - bx, ay - by))


def _person_height(bbox: tuple) -> float:
    return bbox[3] - bbox[1]


def _is_near(person_bbox: tuple, obj_bbox: tuple, ratio: float) -> bool:
    dist = _bbox_distance(person_bbox, obj_bbox)
    threshold = _person_height(person_bbox) * ratio
    return dist < threshold


class PersonBehavior:
    """Behavioral state for a single tracked person in one frame."""

    def __init__(self, track_id: int, bbox: tuple):
        self.track_id = track_id
        self.bbox = bbox
        self.using_mobile: bool = False
        self.using_laptop: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.track_id,
            "using_mobile": self.using_mobile,
            "using_laptop": self.using_laptop,
        }


class FrameAnalysis:
    """Complete analysis result for one frame."""

    def __init__(self):
        self.people_count: int = 0
        self.bag_count: int = 0
        self.hat_count: int = 0
        self.people: list[PersonBehavior] = []
        self.left_area: list[int] = []   # track_ids that left

    def to_dict(self, timestamp: str) -> dict:
        return {
            "timestamp": timestamp,
            "people_count": self.people_count,
            "bag_count": self.bag_count,
            "hat_count": self.hat_count,
            "people": [p.to_dict() for p in self.people],
            "left_area": self.left_area,
        }


class BehaviorAnalyzer:
    """
    Combines object detections with tracked persons to produce
    per-frame behavioral analytics.
    """

    def analyze(
        self,
        detections: list[Detection],
        tracked_persons: list[TrackedPerson],
        left_persons: list[TrackedPerson],
    ) -> FrameAnalysis:
        result = FrameAnalysis()

        # Separate detections by category
        phones = [d for d in detections if d.class_name == "cell phone"]
        laptops = [d for d in detections if d.class_name == "laptop"]
        bags = [d for d in detections if d.class_id in BAG_CLASS_IDS]
        hats = [d for d in detections if d.class_name == "hat"]

        result.people_count = len(tracked_persons)
        result.bag_count = len(bags)
        result.hat_count = len(hats)
        result.left_area = [p.track_id for p in left_persons]

        for person in tracked_persons:
            pb = PersonBehavior(person.track_id, person.bbox)

            # Mobile phone usage: phone detected near the person
            for phone in phones:
                if _is_near(person.bbox, phone.bbox, PHONE_PROXIMITY_RATIO):
                    pb.using_mobile = True
                    break

            # Laptop usage: laptop detected near the person
            for laptop in laptops:
                if _is_near(person.bbox, laptop.bbox, LAPTOP_PROXIMITY_RATIO):
                    pb.using_laptop = True
                    break

            result.people.append(pb)

        return result
