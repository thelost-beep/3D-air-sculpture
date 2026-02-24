"""gesture_engine.py – Reliable gesture recognition with 3D pinch + velocity smoothing."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
import numpy as np
from one_euro_filter import OneEuroFilter
from hand_tracker import HandData


class GestureMode(Enum):
    IDLE   = auto()   # hand present, no gesture
    DRAW   = auto()   # pinch → sculpt stroke
    ERASE  = auto()   # fist → undo
    SCALE  = auto()   # open palm (move hand) → scale scene
    ROTATE = auto()   # peace ✌ → rotate scene
    DUSTER = auto()   # open palm (flat) → duster erase


# ── Thresholds ─────────────────────────────────────────────────────────
# Using 3D normalised distance (much more reliable than pixels)
PINCH_ON_3D   = 0.22   # more lenient start
PINCH_OFF_3D  = 0.30   # more hysteresis
HYSTERESIS    = 3      # faster reaction


@dataclass
class GestureState:
    mode:          GestureMode = GestureMode.IDLE
    pinch_dist_3d: float       = 0.0
    pinch_dist_px: float       = 0.0
    # Smoothed deltas (safe to use directly for smooth rotation/scale)
    d_yaw:         float       = 0.0
    d_pitch:       float       = 0.0
    d_scale:       float       = 0.0


class GestureEngine:
    def __init__(self):
        self._state     = GestureState()
        self._candidate = GestureMode.IDLE
        self._count     = 0

        # Smooth the wrist angle so rotation doesn't stutter
        self._yaw_filter   = OneEuroFilter(freq=30, min_cutoff=0.8, beta=0.1)
        self._pitch_filter  = OneEuroFilter(freq=30, min_cutoff=0.8, beta=0.1)
        self._scale_filter  = OneEuroFilter(freq=30, min_cutoff=0.4, beta=0.08)

        self._prev_yaw    = None
        self._prev_pitch  = None
        self._prev_depth  = None

    def update(self, hand: Optional[HandData]) -> GestureState:
        if hand is None:
            self._state      = GestureState()
            self._candidate  = GestureMode.IDLE
            self._count      = 0
            return self._state

        # ── 1. Classify raw gesture ──────────────────────────────────
        candidate = self._classify(hand)

        # ── 2. Hysteresis debounce ───────────────────────────────────
        if candidate == self._candidate:
            self._count = min(self._count + 1, HYSTERESIS)
        else:
            self._candidate = candidate
            self._count     = 1
        if self._count >= HYSTERESIS:
            self._state.mode = candidate

        # ── 3. Update metrics ────────────────────────────────────────
        self._state.pinch_dist_3d = hand.pinch_dist_3d
        self._state.pinch_dist_px = hand.pinch_dist_px

        # Yaw: angle of the vector index_MCP → pinky_MCP in X-Z plane
        v   = hand.pinky_mcp[:2] - hand.index_mcp[:2]
        raw_yaw = float(np.degrees(np.arctan2(v[0], v[1])))  # X component for rotation
        yaw     = self._yaw_filter(raw_yaw)
        if self._prev_yaw is not None:
            dy = yaw - self._prev_yaw
            if dy >  180: dy -= 360
            if dy < -180: dy += 360
            self._state.d_yaw = float(dy)
        else:
            self._state.d_yaw = 0.0
        self._prev_yaw = yaw

        # Pitch: wrist y movement
        raw_pitch = float(hand.wrist[1]) * 40.0
        pitch     = self._pitch_filter(raw_pitch)
        if self._prev_pitch is not None:
            self._state.d_pitch = float(pitch - self._prev_pitch) * 0.4
        else:
            self._state.d_pitch = 0.0
        self._prev_pitch = pitch

        # Scale: wrist Z depth
        raw_depth = float(hand.wrist[2])
        depth     = self._scale_filter(raw_depth)
        if self._prev_depth is not None:
            self._state.d_scale = float(depth - self._prev_depth) * 5.0
        else:
            self._state.d_scale = 0.0
        self._prev_depth = depth

        return self._state

    def _classify(self, hand: HandData) -> GestureMode:
        fu = hand.fingers_up    # [thumb, index, middle, ring, pinky]
        d3 = hand.pinch_dist_3d

        # Pinch (draw): 3D distance below threshold
        if d3 < PINCH_ON_3D:
            return GestureMode.DRAW
        # Hysteresis: stay in DRAW until hand opens enough
        if self._state.mode == GestureMode.DRAW and d3 < PINCH_OFF_3D:
            return GestureMode.DRAW

        # Fist: based on fist_score (3D volume compression)
        if hand.fist_score > 0.65:
            return GestureMode.ERASE

        # Open palm / Duster: 4+ fingers extended
        if sum(fu) >= 4:
            return GestureMode.DUSTER

        # Peace sign: only index + middle
        if fu[1] and fu[2] and not fu[3] and not fu[4]:
            return GestureMode.ROTATE

        return GestureMode.IDLE

