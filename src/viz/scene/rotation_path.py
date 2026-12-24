"""Polyline traces of a rotation interpolation clip."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

from core.rotations import Quaternion
from viz.coordinates import AXIS_COLOR

PATH_NAME = "rotation_path"
AXIS_ORDER = ("x", "y", "z")


def rotation_path_lineset(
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
    count = len(orientations)
    axis_points: list[list[np.ndarray]] = [[], [], []]
    colors_for_axis = [AXIS_COLOR[axis][:3] for axis in AXIS_ORDER]

    for orientation in orientations:
        rotation = orientation.to_matrix()
        for axis_index in range(3):
            local = np.zeros(3, dtype=np.float64)
            local[axis_index] = radius
            axis_points[axis_index].append(translation + rotation @ local)

    points: list[list[float]] = []
    lines: list[list[int]] = []
    colors: list[list[float]] = []
    for axis_index, samples in enumerate(axis_points):
        start = len(points)
        points.extend(np.asarray(point, dtype=np.float64).tolist() for point in samples)
        color = list(colors_for_axis[axis_index])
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
