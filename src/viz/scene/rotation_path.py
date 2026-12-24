"""Polyline traces of a rotation interpolation clip."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

from core.interpolation import InterpolationMethod
from core.rotations import AXIS, EulerOrder, Quaternion, rotation_matrix_nd
from viz.coordinates import AXIS_COLOR

PATH_NAME = "rotation_path"
AXIS_ORDER = ("x", "y", "z")
PATH_SAMPLE_COUNT = 97


def axis_tip_path_lineset(
    orientations: Sequence[Quaternion],
    translation: np.ndarray,
    radius: float,
) -> o3d.geometry.LineSet:
    """
    Build RGB polylines of the local axis tips for sampled orientations.

    Parameters
    ----------
    orientations :
        Clip samples from start to end, inclusive.
    translation :
        Shared model translation applied to every sample.
    radius :
        Distance from the model origin to each axis tip.

    Returns
    -------
    open3d.geometry.LineSet
        Three polylines, one per local axis, in world space.
    """
    translation = np.asarray(translation, dtype=np.float64)
    n = len(orientations)
    stage_points: list[list[np.ndarray]] = [[], [], []]
    colors_for_stage = [AXIS_COLOR[axis][:3] for axis in AXIS_ORDER]

    for orientation in orientations:
        rotation = orientation.to_matrix()
        for axis_index in range(3):
            local = np.zeros(3, dtype=np.float64)
            local[axis_index] = radius
            stage_points[axis_index].append(translation + rotation @ local)

    return lineset_from_stages(stage_points, colors_for_stage, n)


def nested_euler_path_lineset(
    start: Quaternion,
    end: Quaternion,
    order: EulerOrder,
    translation: np.ndarray,
    radii: Sequence[float],
    count: int = PATH_SAMPLE_COUNT,
) -> o3d.geometry.LineSet:
    """
    Trace nested gimbal-stage markers for Euler-angle lerp.

    Markers follow the interpolation apply-order, matching the gimbal:
    outer after the first axis, then middle, then inner. Each marker is a
    point on that stage's ring, so the path of a stage includes its own
    Euler angle and every parent angle.

    Parameters
    ----------
    start, end :
        Clip endpoint orientations.
    order :
        Euler apply-order used by the interpolation lerp.
    translation :
        Shared model translation applied to every sample.
    radii :
        Outer, middle, and inner marker radii.
    count :
        Number of samples, including both endpoints.

    Returns
    -------
    open3d.geometry.LineSet
        Three polylines, one per gimbal stage, in world space.
    """
    translation = np.asarray(translation, dtype=np.float64)
    count = max(2, int(count))
    e0 = start.to_euler(order).angles
    e1 = end.to_euler(order).angles
    stage_points: list[list[np.ndarray]] = [[], [], []]
    colors_for_stage = [AXIS_COLOR[axis][:3] for axis in order]
    markers = [ring_marker(axis, float(radius)) for axis, radius in zip(order, radii)]

    for i in range(count):
        t = i / (count - 1)
        angles = (1.0 - t) * e0 + t * e1
        rotation = np.eye(3, dtype=np.float64)
        for stage, axis_char in enumerate(order):
            rotation = (
                rotation_matrix_nd(float(angles[AXIS[axis_char]]), AXIS[axis_char])
                @ rotation
            )
            stage_points[stage].append(translation + rotation @ markers[stage])

    return lineset_from_stages(stage_points, colors_for_stage, count)


def ring_marker(axis_char: str, radius: float) -> np.ndarray:
    """
    Point on a gimbal ring at 45 degrees in the ring plane.

    The offset sits off every coordinate axis so parent and stage rotations
    both move the marker.
    """
    marker = np.full(3, radius / np.sqrt(2.0), dtype=np.float64)
    marker[AXIS[axis_char]] = 0.0
    return marker


def rotation_path_lineset(
    *,
    method: InterpolationMethod,
    orientations: Sequence[Quaternion],
    start: Quaternion,
    end: Quaternion,
    euler_order: EulerOrder,
    translation: np.ndarray,
    axis_radius: float,
    gimbal_radii: Sequence[float],
) -> o3d.geometry.LineSet:
    """
    Build the clip path for the active interpolation method.

    Quaternion slerp traces the model-local axis tips. Euler lerp traces
    nested gimbal stages in euler_order.
    """
    if method == "euler":
        return nested_euler_path_lineset(
            start, end, euler_order, translation, gimbal_radii
        )
    return axis_tip_path_lineset(orientations, translation, axis_radius)


def lineset_from_stages(
    stage_points: Sequence[Sequence[np.ndarray]],
    colors_for_stage: Sequence[Sequence[float]],
    count: int,
) -> o3d.geometry.LineSet:
    """Pack per-stage point lists into a colored LineSet."""
    points: list[list[float]] = []
    lines: list[list[int]] = []
    colors: list[list[float]] = []
    for stage, samples in enumerate(stage_points):
        start = len(points)
        points.extend(np.asarray(point, dtype=np.float64).tolist() for point in samples)
        color = list(colors_for_stage[stage])
        for i in range(count - 1):
            lines.append([start + i, start + i + 1])
            colors.append(color)

    path = o3d.geometry.LineSet()
    path.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    path.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    path.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return path


def path_material() -> rendering.MaterialRecord:
    """Unlit line material for the rotation-path polylines."""
    material = rendering.MaterialRecord()
    material.shader = "unlitLine"
    material.line_width = 2.5
    return material
