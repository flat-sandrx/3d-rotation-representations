"""Scene coordinate-system conventions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

UpAxis = Literal["Z-up", "Y-up"]
Handedness = Literal["Right-handed", "Left-handed"]

UP_AXES: tuple[UpAxis, ...] = ("Z-up", "Y-up")
HANDEDNESS_OPTIONS: tuple[Handedness, ...] = ("Right-handed", "Left-handed")
AXIS_COLOR = {
    "x": [1.0, 0.0, 0.0, 1.0],
    "y": [0.0, 1.0, 0.0, 1.0],
    "z": [0.0, 0.0, 1.0, 1.0],
}

_UP_VECTORS: dict[UpAxis, tuple[float, float, float]] = {
    "Z-up": (0.0, 0.0, 1.0),
    "Y-up": (0.0, 1.0, 0.0),
}


@dataclass(frozen=True, slots=True)
class CoordinateSystem:
    """Up-axis and handedness convention for the viewer."""

    up_axis: UpAxis = "Z-up"
    handedness: Handedness = "Right-handed"

    @property
    def label(self) -> str:
        return f"{self.up_axis}, {self.handedness}"

    @property
    def right_handed(self) -> bool:
        return self.handedness == "Right-handed"

    @property
    def up_vector(self) -> np.ndarray:
        return np.asarray(_UP_VECTORS[self.up_axis], dtype=np.float64)

    def with_up_axis(self, up_axis: UpAxis) -> CoordinateSystem:
        return replace(self, up_axis=up_axis)

    def with_handedness(self, handedness: Handedness) -> CoordinateSystem:
        return replace(self, handedness=handedness)

    def ground_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Orthonormal axes spanning the ground plane.
        """
        up = self.up_vector
        helper = np.array([0.0, 1.0, 0.0]) if abs(up[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(up, helper)
        u /= np.linalg.norm(u)
        v = np.cross(up, u)
        if not self.right_handed:
            v = -v
        return u, v

    def axes_scale(self) -> np.ndarray:
        """
        Diagonal scale applied to the RGB coordinate frame.

        Left-handed mode mirrors X so the displayed triad matches the hand rule.
        """
        if self.right_handed:
            return np.array([1.0, 1.0, 1.0], dtype=np.float64)
        return np.array([-1.0, 1.0, 1.0], dtype=np.float64)


Z_UP = CoordinateSystem(up_axis="Z-up", handedness="Right-handed")
Y_UP = CoordinateSystem(up_axis="Y-up", handedness="Right-handed")
