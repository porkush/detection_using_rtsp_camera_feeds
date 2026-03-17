import cv2
import time
import logging

logger = logging.getLogger(__name__)


class CameraStream:
    """Handles RTSP stream capture with automatic reconnection."""

    def __init__(self, rtsp_url: str, reconnect_delay: float = 5.0):
        self.rtsp_url = rtsp_url
        self.reconnect_delay = reconnect_delay
        self.cap = None
        self._connect()

    def _connect(self):
        if self.cap:
            self.cap.release()
        logger.info(f"Connecting to stream: {self.rtsp_url}")
        self.cap = cv2.VideoCapture(self.rtsp_url)
        # Reduce buffer size for lower latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            logger.error("Failed to open stream.")

    def read_frame(self):
        """Read a single frame. Returns (success, frame)."""
        if not self.cap or not self.cap.isOpened():
            self._connect()
            time.sleep(self.reconnect_delay)
            return False, None

        ret, frame = self.cap.read()
        if not ret:
            logger.warning("Frame read failed. Reconnecting...")
            self._connect()
            time.sleep(self.reconnect_delay)
            return False, None

        return True, frame

    def get_fps(self) -> float:
        if self.cap:
            return self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        return 25.0

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None
