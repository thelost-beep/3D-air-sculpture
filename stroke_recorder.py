"""stroke_recorder.py – Smoothed 3-D stroke recorder (normalised coords)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from one_euro_filter import OneEuroFilterVec

MIN_DIST  = 0.008    # min movement in normalised units before accepting a point
MAX_PTS   = 400      # hard cap per stroke

PALETTE = [
    (0.0, 0.7, 1.0),   # cyan
    (1.0, 0.4, 0.0),   # orange
    (0.2, 1.0, 0.4),   # green
    (1.0, 0.9, 0.0),   # yellow
    (0.9, 0.1, 0.9),   # purple
    (1.0, 0.5, 0.5),   # pink
    (1.0, 1.0, 1.0),   # white
]


@dataclass
class Stroke:
    points:    np.ndarray
    color:     Tuple[float,float,float] = (0.0, 0.7, 1.0)
    thickness: float  = 0.022
    vao_id:    int    = -1
    vbo_id:    int    = -1
    ebo_id:    int    = -1
    idx_count: int    = 0

    def __eq__(self, other):
        # Comparison for list removal (identity check is safer than array comparison)
        return self is other


class StrokeRecorder:
    def __init__(self):
        self._active    = False
        self._live:  List[np.ndarray] = []
        # Use One Euro filter for the active stroke point too
        self._filter    = OneEuroFilterVec(3, freq=30.0, min_cutoff=1.8, beta=0.2)
        self.strokes:   List[Stroke] = []
        self._color_idx = 0
        self.current_color = PALETTE[0]
        self._thickness    = 0.022

    @property
    def is_drawing(self) -> bool:
        return self._active

    @property
    def live_points(self) -> List[np.ndarray]:
        return self._live

    def start(self, pinch_dist_3d: float):
        if not self._active:
            self._active    = True
            self._live      = []
            self._filter    = OneEuroFilterVec(3, freq=30.0, min_cutoff=1.8, beta=0.2)
            # Thicker tube when pinch is wider
            self._thickness = max(0.010, min(pinch_dist_3d * 0.12, 0.040))

    def add_point(self, p3d: np.ndarray):
        if not self._active:
            return
        sm = np.array(self._filter(p3d[:3].tolist()), dtype=np.float32)
        if self._live and np.linalg.norm(sm - self._live[-1]) < MIN_DIST:
            return
        self._live.append(sm)
        if len(self._live) >= MAX_PTS:
            self.stop()

    def stop(self) -> Optional[Stroke]:
        self._active = False
        if len(self._live) < 5:
            self._live = []
            return None
        s = Stroke(
            points    = np.array(self._live, dtype=np.float32),
            color     = self.current_color,
            thickness = self._thickness,
        )
        self.strokes.append(s)
        self._live = []
        return s

    def undo(self):
        if self.strokes:
            self.strokes.pop()

    def clear(self):
        self.strokes.clear()

    def next_color(self):
        self._color_idx    = (self._color_idx + 1) % len(PALETTE)
        self.current_color = PALETTE[self._color_idx]
