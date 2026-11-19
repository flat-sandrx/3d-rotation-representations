"""Scene widget and grid geometry for the Open3D viewer."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from viz.camera_controls import CameraControls

GRID_NAME = "grid"


def fading_xy_grid(
    half_extent: float = 24.0,
    step: float = 1.0,
    fade_start: float = 0.65,
) -> o3d.geometry.LineSet:
    """
    Build an XY line grid with edge falloff.

    Parameters
    ----------
    half_extent :
        Half-width of the grid in world units.
    step :
        Spacing between adjacent grid lines.
    fade_start :
        Fraction of half_extent where intensity begins to fall off.

    Returns
    -------
    open3d.geometry.LineSet
        Grid in the XY plane (Z up).
    """
    points: list[list[float]] = []
    lines: list[list[int]] = []
    colors: list[list[float]] = []

    n = int(round(2.0 * half_extent / step))
    for i in range(n + 1):
        t = -half_extent + i * step
        r = min(abs(t) / half_extent, 1.0)
        if r <= fade_start:
            fade = 1.0
        else:
            u = (r - fade_start) / (1.0 - fade_start)
            fade = (1.0 - u) ** 2
        intensity = 0.35 * fade

        idx = len(points)
        points.extend([[-half_extent, t, 0.0], [half_extent, t, 0.0]])
        lines.append([idx, idx + 1])
        colors.append([intensity, intensity, intensity])

        idx = len(points)
        points.extend([[t, -half_extent, 0.0], [t, half_extent, 0.0]])
        lines.append([idx, idx + 1])
        colors.append([intensity, intensity, intensity])

    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    grid.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    grid.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return grid


class SceneView:
    """Open3D scene containing a coordinate frame and optional ground grid."""

    def __init__(self, renderer: rendering.Renderer, axis_size: float = 1.0) -> None:
        """
        Parameters
        ----------
        renderer :
            Window renderer used to create the scene.
        axis_size :
            Length of the coordinate-frame axes.
        """
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(renderer)
        self.widget.scene.set_background([0.12, 0.12, 0.14, 1.0])
        self.grid_visible = False

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)
        axes_material = rendering.MaterialRecord()
        axes_material.shader = "defaultUnlit"
        self.widget.scene.add_geometry("axes", axes, axes_material)

        grid = fading_xy_grid(half_extent=24.0, step=1.0)
        grid_material = rendering.MaterialRecord()
        grid_material.shader = "unlitLine"
        grid_material.line_width = 1.0
        self.widget.scene.add_geometry(GRID_NAME, grid, grid_material)
        self.widget.scene.show_geometry(GRID_NAME, False)

        bounds = axes.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        self.widget.setup_camera(60.0, bounds, center)
        self.widget.look_at(center, center + [1.5, 1.2, 1.5], [0.0, 0.0, 1.0])
        self.widget.center_of_rotation = center
        self.camera_controls = CameraControls(self.widget)

    @property
    def scene(self) -> rendering.Open3DScene:
        """Underlying Open3D scene."""
        return self.widget.scene

    def set_grid_visible(self, visible: bool) -> None:
        """
        Parameters
        ----------
        visible :
            If True, show the ground grid; otherwise hide it.
        """
        self.grid_visible = visible
        self.scene.show_geometry(GRID_NAME, visible)
