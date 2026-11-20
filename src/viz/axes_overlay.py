"""Bottom-left global axes overlay."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from viz.coordinates import AXIS_COLOR, CoordinateSystem

AXES_NAME = "overlay_axes"
SIZE = 160
MARGIN = 12
DISTANCE = 2.6
LABEL_OFFSET = 1.15


class AxesOverlay:
    """Screen-fixed global axes matching the main camera orientation."""

    def __init__(self, renderer: rendering.Renderer) -> None:
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(renderer)
        self.widget.scene.set_background([0.0, 0.0, 0.0, 0.0])
        self.widget.set_on_mouse(lambda _e: gui.Widget.EventCallbackResult.IGNORED)

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        self.widget.scene.add_geometry(AXES_NAME, axes, material)

        self.labels = {
            "x": self.widget.add_3d_label([LABEL_OFFSET, 0.0, 0.0], "X"),
            "y": self.widget.add_3d_label([0.0, LABEL_OFFSET, 0.0], "Y"),
            "z": self.widget.add_3d_label([0.0, 0.0, LABEL_OFFSET], "Z"),
        }
        for axis, label in self.labels.items():
            label.color = gui.Color(*AXIS_COLOR[axis][:3])

        bounds = axes.get_axis_aligned_bounding_box()
        self.widget.setup_camera(45.0, bounds, [0.0, 0.0, 0.0])

    def apply_scale(self, coordinate_system: CoordinateSystem) -> None:
        scale = coordinate_system.axes_scale()
        transform = np.diag([scale[0], scale[1], scale[2], 1.0])
        self.widget.scene.set_geometry_transform(AXES_NAME, transform)
        self.labels["x"].position = [LABEL_OFFSET * scale[0], 0.0, 0.0]
        self.labels["y"].position = [0.0, LABEL_OFFSET * scale[1], 0.0]
        self.labels["z"].position = [0.0, 0.0, LABEL_OFFSET * scale[2]]

    def sync_camera(self, eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> None:
        offset = np.asarray(eye, dtype=np.float64) - np.asarray(center, dtype=np.float64)
        norm = np.linalg.norm(offset)
        if norm < 1e-8:
            return
        direction = offset / norm
        self.widget.look_at(np.zeros(3), direction * DISTANCE, np.asarray(up, dtype=np.float64))

    def layout(self, content: gui.Rect) -> None:
        x = content.x + MARGIN
        y = content.get_bottom() - SIZE - MARGIN
        self.widget.frame = gui.Rect(x, y, SIZE + 1, SIZE)
        self.widget.frame = gui.Rect(x, y, SIZE, SIZE)
