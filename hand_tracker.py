"""hand_tracker.py – MediaPipe Hands + One Euro Filter per landmark for butter-smooth tracking."""

from dataclasses import dataclass
from typing import Optional, List
import cv2
import mediapipe as mp
import numpy as np
from one_euro_filter import OneEuroFilterVec


# Joint indices
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
FINGER_COLORS_BGR = [
    (0,200,255),(0,255,120),(255,200,0),(80,80,255),(200,80,255)
]


@dataclass
class HandData:
    lm3d:           np.ndarray   # (21,3) normalised: x,y in [-1,1], z depth
    lm_px:          np.ndarray   # (21,2) pixel coords for drawing
    index_tip:      np.ndarray   # (3,) normalised 3D
    thumb_tip:      np.ndarray   # (3,) normalised 3D
    pinch_center:   np.ndarray   # (3,) midpoint of index and thumb tips
    index_mcp:      np.ndarray   # (3,)
    pinky_mcp:      np.ndarray   # (3,)
    wrist:          np.ndarray   # (3,)
    pinch_dist_3d:  float        # 3D distance thumb↔index in normalised space
    pinch_dist_px:  float        # pixel distance (for display bar)
    fingers_up:     List[bool]   # [thumb, index, middle, ring, pinky]
    fist_score:     float        # 0 to 1, how much the hand resembles a fist
    palm_center:    np.ndarray   # (3,) stable center of palm
    palm_normal:    np.ndarray   # (3,) outward normal of palm (for gesture sense)


class HandTracker:
    """
    MediaPipe Hands with per-landmark One Euro Filter smoothing.
    Runs at ≥30 fps and produces ultra-smooth, low-latency 3-D coords.
    """

    def __init__(self, max_hands=1, det_conf=0.65, track_conf=0.55):
        self._mp_hands = mp.solutions.hands
        self._hands    = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,           # higher precision tracking
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        # 21 landmarks × 3-D One Euro Filter
        # min_cutoff smaller (1.0) -> smoother at rest; beta (0.15) -> responsive
        self._filters = [
            OneEuroFilterVec(3, freq=30.0, min_cutoff=1.0, beta=0.15)
            for _ in range(21)
        ]
        self._frame_count = 0

    def process(self, bgr: np.ndarray, fps: float = 30.0) -> Optional[HandData]:
        h, w = bgr.shape[:2]
        rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res  = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None

        lm_list = res.multi_hand_landmarks[0].landmark
        lm3d    = np.zeros((21, 3), dtype=np.float32)
        lm_px   = np.zeros((21, 2), dtype=np.float32)

        for i, lm in enumerate(lm_list):
            # Mirror fix: Since frame is already flipped, lm.x * 2.0 - 1.0 is correct.
            # No negation here. Physical right hand on right of frame = positive X.
            raw = [ (lm.x * 2.0 - 1.0) * 3.0,
                    -(lm.y * 2.0 - 1.0) * 3.0,
                     lm.z ]                 
            # Apply One Euro filter per landmark
            smoothed = self._filters[i](raw, freq=fps)
            lm3d[i]  = smoothed
            lm_px[i] = [lm.x * w, lm.y * h]

        # ── Pinch distances ──────────────────────────────────────────
        p3d  = float(np.linalg.norm(lm3d[THUMB_TIP] - lm3d[INDEX_TIP]))
        p_px = float(np.linalg.norm(lm_px[THUMB_TIP] - lm_px[INDEX_TIP]))

        # ── Finger extension ─────────────────────────────────────────
        tip_pip = [(THUMB_TIP,3),(INDEX_TIP,INDEX_PIP),
                   (MIDDLE_TIP,MIDDLE_PIP),(RING_TIP,RING_PIP),(PINKY_TIP,PINKY_PIP)]
        fingers_up = []
        for ti, pi in tip_pip:
            if ti == THUMB_TIP:
                fingers_up.append(abs(lm_px[ti][0] - lm_px[INDEX_MCP][0]) > 22)
            else:
                fingers_up.append(lm_px[ti][1] < lm_px[pi][1])

        # ── Palm normal (cross product of two palm vectors) ──────────
        v1 = lm3d[INDEX_MCP] - lm3d[WRIST]
        v2 = lm3d[PINKY_MCP] - lm3d[WRIST]
        pn = np.cross(v1, v2)
        nl = np.linalg.norm(pn)
        palm_normal = pn / (nl + 1e-9)

        # ── Fist Score (avg distance of tips to wrist, normalised by palm size) ──
        tips = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        palm_size = np.linalg.norm(lm3d[INDEX_MCP] - lm3d[WRIST]) + 1e-7
        dists = [np.linalg.norm(lm3d[t] - lm3d[WRIST]) for t in tips]
        # Smaller distance means more of a fist. Normalise: if dist < 1.2*palm_size, it's curled.
        avg_dist = sum(dists) / len(dists)
        fist_score = np.clip(1.2 - (avg_dist / palm_size), 0, 1)

        # ── Palm Center (stable average for duster collision) ────────
        # More stable to use several points on the palm
        palm_center = (lm3d[WRIST] + lm3d[INDEX_MCP] + lm3d[PINKY_MCP] + lm3d[MIDDLE_MCP]) / 4.0

        return HandData(
            lm3d          = lm3d,
            lm_px         = lm_px,
            index_tip     = lm3d[INDEX_TIP].copy(),
            thumb_tip     = lm3d[THUMB_TIP].copy(),
            pinch_center  = (lm3d[INDEX_TIP] + lm3d[THUMB_TIP]) / 2.0,
            index_mcp     = lm3d[INDEX_MCP].copy(),
            pinky_mcp     = lm3d[PINKY_MCP].copy(),
            wrist         = lm3d[WRIST].copy(),
            pinch_dist_3d = p3d,
            pinch_dist_px = p_px,
            fingers_up    = fingers_up,
            fist_score    = float(fist_score),
            palm_center   = palm_center,
            palm_normal   = palm_normal,
        )

    def draw_skeleton(self, frame: np.ndarray, hand: HandData):
        pts = hand.lm_px.astype(int)
        for i, (a, b) in enumerate(HAND_CONNECTIONS):
            color = FINGER_COLORS_BGR[min(i // 4, 4)]
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for i, pt in enumerate(pts):
            r = 6 if i == 0 else 4
            cv2.circle(frame, tuple(pt), r, (255,255,255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pt), r, (0,0,0), 1, cv2.LINE_AA)

        # Draw pinch indicator circle between thumb and index
        mid = ((pts[THUMB_TIP] + pts[INDEX_TIP]) // 2)
        d   = int(hand.pinch_dist_px / 2)
        color = (0,80,255) if hand.pinch_dist_3d < 0.22 else (0,255,200)
        cv2.circle(frame, tuple(mid), max(d, 4), color, 2, cv2.LINE_AA)

    def close(self):
        self._hands.close()
