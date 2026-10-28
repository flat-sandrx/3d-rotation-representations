from __future__ import annotations

from typing import Sequence

import numpy as np

AXIS = {"x": 0, "y": 1, "z": 2}


def rotation_matrix_nd(
    angle: float,
    axis: int,
    dim: int = 3,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """
    Generate a rotation matrix around a coordinate axis in n-dimensional space.

    axis is the fixed axis (0 = x, 1 = y, 2 = z, ...).
    """
    if dim < 2:
        raise ValueError("dim must be at least 2")
    if not 0 <= axis < dim:
        raise ValueError(f"axis must be in [0, {dim})")

    c = np.cos(angle, dtype=dtype)
    s = np.sin(angle, dtype=dtype)

    R = np.eye(dim, dtype=dtype)
    i = (axis + 1) % dim
    j = (axis + 2) % dim
    R[i, i] = c
    R[i, j] = -s
    R[j, i] = s
    R[j, j] = c
    return R


class EulerAngle:
    """Euler angles representation of a rotation."""

    def __init__(
        self,
        angles: Sequence[float],
        order: str = "zyx",
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> None:
        """
        Parameters
        ----------
        angles :
            Rotation angles as [x, y, z] (radians, or degrees if
            degrees=True).
        order :
            Axis apply sequence for the matrix product (e.g. "zyx").
            Does not change how angles are indexed.
        degrees :
            If True, interpret angles as degrees.
        dtype :
            Data type for the angles array.
        """
        order = order.lower()
        if len(order) != 3 or any(c not in AXIS for c in order):
            raise ValueError("order must be a 3-character string of 'x', 'y', 'z'")

        angles_arr = np.asarray(angles, dtype=dtype)
        if angles_arr.shape != (3,):
            raise ValueError("angles must be [x, y, z]")
        if degrees:
            angles_arr = np.radians(angles_arr)

        self.angles = angles_arr
        self.order = order

    def to_matrix(self) -> np.ndarray:
        """Return the 3x3 rotation matrix using order as the apply sequence."""
        dtype = self.angles.dtype
        R = np.eye(3, dtype=dtype)
        for axis_char in self.order:
            axis = AXIS[axis_char]
            R = rotation_matrix_nd(self.angles[axis], axis, dtype=dtype) @ R
        return R

    def __repr__(self) -> str:
        x, y, z = self.angles
        return f"EulerAngle([{x}, {y}, {z}], order={self.order!r})"


class AxisAngle:
    """Axis-angle representation of a rotation."""

    def __init__(
        self,
        axis: Sequence[float],
        angle: float,
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> None:
        """
        Parameters
        ----------
        axis :
            Rotation axis as a 3-vector (normalized on construction).
        angle :
            Rotation angle (radians, or degrees if degrees=True).
        degrees :
            If True, interpret angle as degrees.
        dtype :
            Data type for the axis array.
        """
        axis_arr = np.asarray(axis, dtype=dtype)
        if axis_arr.shape != (3,):
            raise ValueError("axis must be a 3-vector")

        norm = np.linalg.norm(axis_arr)
        if norm == 0:
            raise ValueError("axis must be non-zero")

        self.axis = axis_arr / norm
        self.angle = np.asarray(
            np.radians(angle) if degrees else angle,
            dtype=dtype,
        )

    def to_matrix(self) -> np.ndarray:
        """Return the 3x3 rotation matrix (Rodrigues' formula)."""
        kx, ky, kz = self.axis
        K = np.array([
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ], dtype=self.axis.dtype)

        c = np.cos(self.angle)
        s = np.sin(self.angle)
        return np.eye(3, dtype=self.axis.dtype) + s * K + (1.0 - c) * (K @ K)

    def __repr__(self) -> str:
        return f"AxisAngle(axis={self.axis.tolist()}, angle={self.angle})"
