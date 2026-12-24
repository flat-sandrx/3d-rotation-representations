"""Interpolation between orientations and rotation-only playback."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

from core.rotations import AxisAngle, EulerAngle, EulerOrder, Quaternion

InterpolationMethod = Literal["euler", "axis-angle", "slerp"]
RotationLike = EulerAngle | AxisAngle | Quaternion

OMEGA_DEG_PER_SEC = 90.0
MIN_DURATION = 0.5
MAX_DURATION = 8.0
_PARALLEL_DOT = 0.9995
_AXIS_ANGLE_EPS = 1e-12


def as_quaternion(rotation: RotationLike) -> Quaternion:
    """
    Return a unit quaternion for any supported rotation type.

    Parameters
    ----------
    rotation :
        Euler, axis-angle, or quaternion orientation.
    """
    if isinstance(rotation, Quaternion):
        return Quaternion(rotation.q, dtype=rotation.q.dtype)
    return rotation.to_quaternion()


def geodesic_angle(start: RotationLike, end: RotationLike) -> float:
    """
    Rotation distance between two orientations, in radians.

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    """
    q0 = as_quaternion(start).q
    q1 = as_quaternion(end).q
    dot = float(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def default_duration(start: RotationLike, end: RotationLike) -> float:
    """
    Playback duration from the geodesic angle at OMEGA_DEG_PER_SEC.

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    """
    angle_deg = float(np.degrees(geodesic_angle(start, end)))
    duration = angle_deg / OMEGA_DEG_PER_SEC
    return float(np.clip(duration, MIN_DURATION, MAX_DURATION))


def slerp(start: RotationLike, end: RotationLike, t: float) -> Quaternion:
    """
    Shortest-path spherical interpolation of two orientations.

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    t :
        Blend in [0, 1].
    """
    q0 = as_quaternion(start).q
    q1 = as_quaternion(end).q.copy()
    t = float(np.clip(t, 0.0, 1.0))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > _PARALLEL_DOT:
        return Quaternion(q0 + t * (q1 - q0))
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin_theta = float(np.sin(theta))
    w0 = float(np.sin((1.0 - t) * theta) / sin_theta)
    w1 = float(np.sin(t * theta) / sin_theta)
    return Quaternion(w0 * q0 + w1 * q1)


def lerp_euler(
    start: RotationLike,
    end: RotationLike,
    t: float,
    order: EulerOrder,
) -> Quaternion:
    """
    Linear interpolation of Euler angles in the given apply-order.

    Angles are taken from the extracted Euler representation and are
    not unwrapped, so a wrap such as 350 deg to 10 deg stays visible.

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    t :
        Blend in [0, 1].
    order :
        Euler apply-order used for extraction and reconstruction.
    """
    t = float(np.clip(t, 0.0, 1.0))
    e0 = as_quaternion(start).to_euler(order).angles
    e1 = as_quaternion(end).to_euler(order).angles
    angles = (1.0 - t) * e0 + t * e1
    return EulerAngle(angles, order=order).to_quaternion()


def lerp_axis_angle(start: RotationLike, end: RotationLike, t: float) -> Quaternion:
    """
    Linear interpolation of axis-angle rotation vectors.

    Endpoints are extracted as canonical axis-angle in [0, π] and interpolated
    as ω = θ n. Near-zero results use the identity orientation.

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    t :
        Blend in [0, 1].
    """
    t = float(np.clip(t, 0.0, 1.0))
    q0 = as_quaternion(start)
    q1 = as_quaternion(end)
    if float(q0.q[0]) < 0.0:
        q0 = Quaternion(-q0.q, dtype=q0.q.dtype, normalize=False)
    if float(q1.q[0]) < 0.0:
        q1 = Quaternion(-q1.q, dtype=q1.q.dtype, normalize=False)
    aa0 = q0.to_axis_angle()
    aa1 = q1.to_axis_angle()
    omega0 = np.asarray(aa0.axis, dtype=np.float64) * float(aa0.angle)
    omega1 = np.asarray(aa1.axis, dtype=np.float64) * float(aa1.angle)
    omega = (1.0 - t) * omega0 + t * omega1
    angle = float(np.linalg.norm(omega))
    if angle < _AXIS_ANGLE_EPS:
        return Quaternion([1.0, 0.0, 0.0, 0.0])
    return AxisAngle(omega / angle, angle).to_quaternion()


class RotationPlayer:
    """Play an orientation clip from a captured start pose to an end pose."""

    def __init__(self, euler_order: EulerOrder = "xyz") -> None:
        """
        Parameters
        ----------
        euler_order :
            Initial apply-order used when method is Euler lerp.
        """
        self.start: Quaternion | None = None
        self.end: Quaternion | None = None
        self.t = 0.0
        self.duration = MIN_DURATION
        self.playing = False
        self.method: InterpolationMethod = "euler"
        self.euler_order = euler_order
        self._play_started_at: float | None = None
        self._t_at_play_start = 0.0

    @property
    def ready(self) -> bool:
        """True when both endpoints have been captured."""
        return self.start is not None and self.end is not None

    def capture_start(self, rotation: RotationLike) -> None:
        """
        Parameters
        ----------
        rotation :
            Orientation stored as the clip start.
        """
        self.start = as_quaternion(rotation)
        self._after_capture()

    def capture_end(self, rotation: RotationLike) -> None:
        """
        Parameters
        ----------
        rotation :
            Orientation stored as the clip end.
        """
        self.end = as_quaternion(rotation)
        self._after_capture()

    def set_method(self, method: InterpolationMethod) -> None:
        """
        Parameters
        ----------
        method :
            "euler", "axis-angle", or "slerp".
        """
        self.method = method

    def set_euler_order(self, order: EulerOrder) -> None:
        """
        Parameters
        ----------
        order :
            Apply-order used by Euler lerp.
        """
        self.euler_order = order

    def set_duration(self, duration: float) -> None:
        """
        Parameters
        ----------
        duration :
            Seconds for t to travel from 0 to 1. Must be positive.
        """
        duration = float(duration)
        if duration <= 0.0:
            raise ValueError("duration must be positive")
        if self.playing:
            self.advance()
        self.duration = duration
        if self.playing:
            self._anchor_clock()

    def set_t(self, t: float) -> None:
        """
        Parameters
        ----------
        t :
            Clip time in [0, 1].
        """
        self.t = float(np.clip(t, 0.0, 1.0))
        if self.playing:
            self._anchor_clock()

    def play(self) -> bool:
        """
        Start or resume playback.

        Returns
        -------
        bool
            False if either endpoint is missing.
        """
        if not self.ready:
            return False
        if self.t >= 1.0:
            self.t = 0.0
        self.playing = True
        self._anchor_clock()
        return True

    def pause(self) -> None:
        """Stop advancing t; keep the current sample."""
        if self.playing:
            self.advance()
        self.playing = False
        self._play_started_at = None

    def advance(self, now: float | None = None) -> Quaternion | None:
        """
        Update t from the monotonic clock and return the current orientation.

        Parameters
        ----------
        now :
            Optional monotonic timestamp; defaults to time.monotonic().

        Returns
        -------
        Quaternion or None
            Sample at t, or None if the clip is not ready.
        """
        if not self.ready:
            return None
        if self.playing and self._play_started_at is not None:
            stamp = time.monotonic() if now is None else now
            elapsed = stamp - self._play_started_at
            self.t = min(1.0, self._t_at_play_start + elapsed / self.duration)
            if self.t >= 1.0:
                self.t = 1.0
                self.playing = False
                self._play_started_at = None
        return self.orientation_at(self.t)

    def orientation_at(self, t: float) -> Quaternion:
        """
        Parameters
        ----------
        t :
            Clip time in [0, 1].

        Returns
        -------
        Quaternion
            Interpolated orientation for the current method.
        """
        if self.start is None or self.end is None:
            raise RuntimeError("start and end must be captured")
        if self.method == "euler":
            return lerp_euler(self.start, self.end, t, self.euler_order)
        if self.method == "axis-angle":
            return lerp_axis_angle(self.start, self.end, t)
        return slerp(self.start, self.end, t)

    def sample_orientations(self, count: int = 97) -> list[Quaternion]:
        """
        Sample the clip at equally spaced times in [0, 1].

        Parameters
        ----------
        count :
            Number of samples, including both endpoints. Must be at least 2.

        Returns
        -------
        list of Quaternion
            Orientations along the current interpolation method.
        """
        if not self.ready:
            raise RuntimeError("start and end must be captured")
        count = int(count)
        if count < 2:
            raise ValueError("count must be at least 2")
        return [self.orientation_at(i / (count - 1)) for i in range(count)]

    def _after_capture(self) -> None:
        self.pause()
        self.t = 0.0
        if self.ready:
            self.duration = default_duration(self.start, self.end)

    def _anchor_clock(self) -> None:
        self._play_started_at = time.monotonic()
        self._t_at_play_start = self.t
