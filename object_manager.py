"""object_manager.py – Manages placed 3-D primitive shapes in the scene."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from shapes import SHAPE_BUILDERS, SHAPE_NAMES
from one_euro_filter import OneEuroFilterVec


@dataclass
class SceneObject:
    shape_name: str
    position:   np.ndarray           # (3,) centre in normalised world space
    color:      Tuple[float,float,float] = (1.0, 0.5, 0.1)
    scale:      float = 1.0
    yaw:        float = 0.0           # rotation angle degrees
    # GPU handles
    vao_id:     int = -1
    vbo_id:     int = -1
    ebo_id:     int = -1
    idx_count:  int = 0

    def __eq__(self, other):
        return self is other

SHAPE_COLORS = [
    (1.0, 0.3, 0.1),   # orange
    (0.3, 0.9, 1.0),   # cyan
    (0.3, 1.0, 0.3),   # green
    (1.0, 0.9, 0.1),   # yellow
    (0.9, 0.2, 0.9),   # purple
]


class ObjectManager:
    """Tracks placed primitive shapes."""

    def __init__(self):
        self.objects: List[SceneObject] = []
        self._color_idx = 0

    def place(self, shape_name: str, position: np.ndarray) -> SceneObject:
        """Place a new primitive at the given world position."""
        color = SHAPE_COLORS[self._color_idx % len(SHAPE_COLORS)]
        self._color_idx += 1
        obj = SceneObject(
            shape_name = shape_name,
            position   = position.copy(),
            color      = color,
        )
        self.objects.append(obj)
        print(f"[Shapes] Placed {shape_name} at ({position[0]:.2f},{position[1]:.2f},{position[2]:.2f})")
        return obj

    def undo(self):
        if self.objects:
            self.objects.pop()

    def clear(self):
        self.objects.clear()
