"""Application entry window for the Open3D viewer."""

from __future__ import annotations

import numpy as np
import open3d.visualization.gui as gui

from core.rotations import EulerOrder, RotationKind
from viz.coordinates import Z_UP, CoordinateSystem
from ui.panel import ControlPanel
from viz.scene.scene_view import SceneView


class App:
    """Main application window hosting the scene and control panel."""

    def __init__(self, axis_size: float = 1.0, width: int = 1024, height: int = 768) -> None:
        """
        Parameters
        ----------
        axis_size :
            Length of the coordinate-frame axes.
        width, height :
            Initial window size in pixels.
        """
        self.window = gui.Application.instance.create_window(
            "3D Rotation Representations",
            width,
            height,
        )

        self.show_grid = True
        self.show_gimbal = True
        self.coordinate_system = Z_UP
        self.scene_view = SceneView(
            self.window.renderer,
            axis_size=axis_size,
            coordinate_system=self.coordinate_system,
        )
        self.scene_view.set_grid_visible(self.show_grid)
        self.scene_view.set_gimbal_visible(self.show_gimbal)
        self.panel = ControlPanel(
            self.window,
            show_grid=self.show_grid,
            show_gimbal=self.show_gimbal,
            coordinate_system=self.coordinate_system,
            on_show_grid=self.on_show_grid,
            on_show_gimbal=self.on_show_gimbal,
            on_coordinate_system=self.on_coordinate_system,
            on_translation=self.on_translation,
            on_rotation=self.on_rotation,
            on_rotation_mode=self.on_rotation_mode,
            on_needs_layout=self.request_layout,
        )

        self.window.add_child(self.scene_view.widget)
        self.window.add_child(self.scene_view.axes_overlay.widget)
        self.window.add_child(self.panel.widget)
        self.window.set_on_layout(self.on_layout)
        self._content_size = None
        self.window.set_on_tick_event(self.on_tick)

    def request_layout(self) -> None:
        """Ask the window to relayout after panel content changes."""
        self.window.set_needs_layout()

    def on_tick(self) -> bool:
        """Sync axes overlay and relayout on resize; never force redraws."""
        self.scene_view.update_axes_overlay()
        content = self.window.content_rect
        size = (int(content.width), int(content.height))
        if size != self._content_size:
            self._content_size = size
            self.window.set_needs_layout()
        return False

    def on_layout(self, context: gui.LayoutContext) -> None:
        """Assign frames for the scene, axes overlay, and panel."""
        content = self.window.content_rect
        self.scene_view.widget.frame = content
        self.scene_view.layout_axes_overlay(content)
        self.panel.layout(content, context)

    def on_show_grid(self, checked: bool) -> None:
        """Update grid visibility from the control panel."""
        self.show_grid = checked
        self.scene_view.set_grid_visible(checked)

    def on_show_gimbal(self, checked: bool) -> None:
        """Update Euler gimbal visibility from the control panel."""
        self.show_gimbal = checked
        self.scene_view.set_gimbal_visible(checked)

    def on_coordinate_system(self, coordinate_system: CoordinateSystem) -> None:
        """Update up-axis and handedness from the control panel."""
        self.coordinate_system = coordinate_system
        self.scene_view.set_coordinate_system(coordinate_system)
        self.request_layout()

    def on_translation(self, translation: np.ndarray) -> None:
        """Update model translation from the control panel."""
        self.scene_view.set_translation(translation)

    def on_rotation(
        self,
        kind: RotationKind,
        values: np.ndarray,
        order: EulerOrder,
    ) -> None:
        """Update model rotation from the selected representation."""
        self.scene_view.set_rotation(kind, values, order)

    def on_rotation_mode(self, kind: RotationKind, order: EulerOrder) -> np.ndarray:
        """Convert the current orientation into the newly selected mode."""
        return self.scene_view.convert_rotation(kind, order)
