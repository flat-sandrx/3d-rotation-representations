from __future__ import annotations

from typing import Sequence

import numpy as np

AXIS = {"x": 0, "y": 1, "z": 2}


def rotation_matrix_nd(angle: float, axis: int, dim: int = 3) -> np.ndarray:
    """
    Generate a rotation matrix around a coordinate axis in n-dimensional space.

    axis is the fixed axis (0 = x, 1 = y, 2 = z, ...).
    """
    if dim < 2:
        raise ValueError("dim must be at least 2")
    if not 0 <= axis < dim:
        raise ValueError(f"axis must be in [0, {dim})")

    c = np.cos(angle)
    s = np.sin(angle)

    R = np.eye(dim)
    i = (axis + 1) % dim
    j = (axis + 2) % dim
    R[i, i] = c
    R[i, j] = -s
    R[j, i] = s
    R[j, j] = c
    return R


class EulerAngle:
    """Euler angles as (x, y, z); order defines matrix multiply sequence."""

    def __init__(
        self,
        angles: Sequence[float],
        order: str = "zyx",
        degrees: bool = False,
    ) -> None:
        order = order.lower()
        if len(order) != 3 or any(c not in AXIS for c in order):
            raise ValueError("order must be a 3-character string of 'x', 'y', 'z'")

        angles_arr = np.asarray(angles, dtype=float)
        if angles_arr.shape != (3,):
            raise ValueError("angles must be [x, y, z]")
        if degrees:
            angles_arr = np.radians(angles_arr)

        self.angles = angles_arr
        self.order = order

    def to_matrix(self) -> np.ndarray:
        """Return the 3x3 rotation matrix using order as the apply sequence."""
        R = np.eye(3)
        for axis_char in self.order:
            axis = AXIS[axis_char]
            R = rotation_matrix_nd(self.angles[axis], axis) @ R
        return R

    def __repr__(self) -> str:
        x, y, z = self.angles
        return f"EulerAngle([{x}, {y}, {z}], order={self.order!r})"
