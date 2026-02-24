"""camera.py – Threaded camera capture for smooth, non-blocking frame reads."""

import cv2
import threading
import queue


class Camera:
    """Captures frames from a webcam in a background thread to prevent blocking."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW faster on Windows
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency

        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._queue = queue.Queue(maxsize=2)
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read(self):
        """Return (success, flipped_BGR_frame) – never blocks for more than 1 frame."""
        try:
            frame = self._queue.get(timeout=0.1)
            return True, frame
        except queue.Empty:
            return False, None

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _capture_loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)          # Mirror so it feels natural
            if not self._queue.full():
                self._queue.put(frame)
