from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

AXIS = {"x": 0, "y": 1, "z": 2}
EulerOrder = Literal["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"]
RotationKind = Literal["euler", "axis-angle", "quaternion"]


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
        order: EulerOrder = "zyx",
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
        if len(order) != 3 or any(c not in AXIS for c in order) or len(set(order)) != 3:
            raise ValueError("order must be a permutation of 'x', 'y', 'z'")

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

    def to_quaternion(self) -> Quaternion:
        """Convert to a quaternion by composing axis rotations in order."""
        dtype = self.angles.dtype
        q = Quaternion([1.0, 0.0, 0.0, 0.0], dtype=dtype)
        for axis_char in self.order:
            axis = np.zeros(3, dtype=dtype)
            axis[AXIS[axis_char]] = 1.0
            q = Quaternion.from_axis_angle(axis, float(self.angles[AXIS[axis_char]]), dtype=dtype) * q
        return q

    def to_axis_angle(self) -> AxisAngle:
        """Convert to axis-angle via quaternion."""
        return self.to_quaternion().to_axis_angle()

    @classmethod
    def from_quaternion(
        cls,
        quaternion: Quaternion,
        order: EulerOrder = "zyx",
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> EulerAngle:
        """
        Convert from a quaternion.

        Parameters
        ----------
        quaternion :
            Source rotation.
        order :
            Apply sequence matching to_matrix (e.g. "xyz" -> R = Rz @ Ry @ Rx).
        degrees :
            If True, store angles in degrees.
        dtype :
            Data type for the angles array.
        """
        if len(order) != 3 or any(c not in AXIS for c in order) or len(set(order)) != 3:
            raise ValueError("order must be a permutation of 'x', 'y', 'z'")

        R = quaternion.to_matrix().astype(dtype, copy=False)
        # Odd perms of xyz -> even via R.T, reversed axes, negated angles.
        if order in ("xyz", "yzx", "zxy"):
            i, j, k = (AXIS[c] for c in order)
            s = 1.0
        else:
            R = R.T
            i, j, k = (AXIS[c] for c in order[::-1])
            s = -1.0

        cy = np.hypot(R[i, i], R[j, i])
        a0 = np.arctan2(R[k, j], R[k, k]) if cy > 1e-6 else np.arctan2(-R[j, k], R[j, j])
        a1 = np.arctan2(-R[k, i], cy)
        a2 = np.arctan2(R[j, i], R[i, i]) if cy > 1e-6 else 0.0

        angles = np.zeros(3, dtype=dtype)
        angles[[i, j, k]] = s * np.array([a0, a1, a2], dtype=dtype)
        if degrees:
            angles = np.degrees(angles)
        return cls(angles, order=order, degrees=degrees, dtype=dtype)

    @classmethod
    def from_axis_angle(
        cls,
        axis_angle: AxisAngle,
        order: EulerOrder = "zyx",
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> EulerAngle:
        """Convert from axis-angle via quaternion."""
        return cls.from_quaternion(
            axis_angle.to_quaternion(), order=order, degrees=degrees, dtype=dtype
        )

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

    def to_quaternion(self) -> Quaternion:
        """Convert to a unit quaternion."""
        return Quaternion.from_axis_angle(
            self.axis, float(self.angle), degrees=False, dtype=self.axis.dtype
        )

    def to_euler(self, order: EulerOrder = "zyx", degrees: bool = False) -> EulerAngle:
        """Convert to Euler angles via quaternion."""
        return EulerAngle.from_quaternion(
            self.to_quaternion(), order=order, degrees=degrees, dtype=self.axis.dtype
        )

    @classmethod
    def from_quaternion(
        cls,
        quaternion: Quaternion,
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> AxisAngle:
        """Convert from a unit quaternion."""
        w, x, y, z = Quaternion(quaternion.q, dtype=dtype).q
        half = np.arccos(np.clip(w, -1.0, 1.0))
        angle = 2.0 * half
        s = np.sin(half)
        if s < 1e-12:
            axis = np.array([0.0, 0.0, 1.0], dtype=dtype)
            angle = 0.0
        else:
            axis = np.array([x, y, z], dtype=dtype) / s
        if degrees:
            return cls(axis, float(np.degrees(angle)), degrees=True, dtype=dtype)
        return cls(axis, float(angle), degrees=False, dtype=dtype)

    @classmethod
    def from_euler(
        cls,
        euler: EulerAngle,
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> AxisAngle:
        """Convert from Euler angles via quaternion."""
        return cls.from_quaternion(euler.to_quaternion(), degrees=degrees, dtype=dtype)

    def __repr__(self) -> str:
        return f"AxisAngle(axis={self.axis.tolist()}, angle={self.angle})"


class Quaternion:
    """Unit quaternion representation of a rotation (w, x, y, z)."""

    def __init__(
        self,
        components: Sequence[float],
        dtype: np.dtype = np.float64,
        normalize: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        components :
            Quaternion as [w, x, y, z].
        dtype :
            Data type for the quaternion array.
        normalize :
            If True (default), scale to unit length. Use False for pure
            vector quaternions in the sandwich product.
        """
        q = np.asarray(components, dtype=dtype)
        if q.shape != (4,):
            raise ValueError("components must be [w, x, y, z]")

        if normalize:
            norm = np.linalg.norm(q)
            if norm == 0:
                raise ValueError("quaternion must be non-zero")
            q = q / norm

        self.q = q

    def to_matrix(self) -> np.ndarray:
        """Return the 3x3 rotation matrix."""
        w, x, y, z = self.q
        dtype = self.q.dtype

        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        return np.array(
            [
                [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
                [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
                [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
            ],
            dtype=dtype,
        )

    def to_axis_angle(self, degrees: bool = False) -> AxisAngle:
        """Convert to axis-angle."""
        return AxisAngle.from_quaternion(self, degrees=degrees, dtype=self.q.dtype)

    def to_euler(self, order: EulerOrder = "zyx", degrees: bool = False) -> EulerAngle:
        """Convert to Euler angles."""
        return EulerAngle.from_quaternion(self, order=order, degrees=degrees, dtype=self.q.dtype)

    def conjugate(self) -> Quaternion:
        """Return the conjugate (w, -x, -y, -z)."""
        w, x, y, z = self.q
        return Quaternion([w, -x, -y, -z], dtype=self.q.dtype, normalize=False)

    def inverse(self) -> Quaternion:
        """Return the inverse q* / |q|^2 (equals conjugate for unit quaternions)."""
        w, x, y, z = self.q
        n2 = w * w + x * x + y * y + z * z
        return Quaternion(
            [w / n2, -x / n2, -y / n2, -z / n2],
            dtype=self.q.dtype,
            normalize=False,
        )

    def __mul__(self, other: Quaternion) -> Quaternion:
        """Hamilton product; applies other first, then self."""
        if not isinstance(other, Quaternion):
            return NotImplemented
        w1, x1, y1, z1 = self.q
        w2, x2, y2, z2 = other.q
        return Quaternion(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=self.q.dtype,
            normalize=False,
        )

    @classmethod
    def from_axis_angle(
        cls,
        axis: Sequence[float],
        angle: float,
        degrees: bool = False,
        dtype: np.dtype = np.float64,
    ) -> Quaternion:
        """Build a quaternion from an axis-angle rotation."""
        aa = AxisAngle(axis, angle, degrees=degrees, dtype=dtype)
        half = aa.angle / 2
        w = np.cos(half)
        xyz = np.sin(half) * aa.axis
        return cls(np.concatenate(([w], xyz)), dtype=dtype)

    @classmethod
    def from_euler(cls, euler: EulerAngle, dtype: np.dtype = np.float64) -> Quaternion:
        """Convert from Euler angles by composing axis rotations."""
        q = euler.to_quaternion()
        return cls(q.q, dtype=dtype)

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        dtype: np.dtype = np.float64,
    ) -> Quaternion:
        """
        Convert a rotation matrix to a unit quaternion (Shepperd's method).

        Parameters
        ----------
        matrix :
            3x3 rotation matrix.
        dtype :
            Data type for the quaternion array.
        """
        R = np.asarray(matrix, dtype=dtype)
        if R.shape != (3, 3):
            raise ValueError("matrix must be 3x3")

        r00, r01, r02 = R[0]
        r10, r11, r12 = R[1]
        r20, r21, r22 = R[2]
        trace = float(r00 + r11 + r22)

        if trace > 0.0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (r21 - r12) * s
            y = (r02 - r20) * s
            z = (r10 - r01) * s
        elif r00 > r11 and r00 > r22:
            s = 2.0 * np.sqrt(max(1.0 + r00 - r11 - r22, 0.0))
            w = (r21 - r12) / s
            x = 0.25 * s
            y = (r01 + r10) / s
            z = (r02 + r20) / s
        elif r11 > r22:
            s = 2.0 * np.sqrt(max(1.0 + r11 - r00 - r22, 0.0))
            w = (r02 - r20) / s
            x = (r01 + r10) / s
            y = 0.25 * s
            z = (r12 + r21) / s
        else:
            s = 2.0 * np.sqrt(max(1.0 + r22 - r00 - r11, 0.0))
            w = (r10 - r01) / s
            x = (r02 + r20) / s
            y = (r12 + r21) / s
            z = 0.25 * s

        return cls([w, x, y, z], dtype=dtype)

    def __repr__(self) -> str:
        w, x, y, z = self.q
        return f"Quaternion([{w}, {x}, {y}, {z}])"
