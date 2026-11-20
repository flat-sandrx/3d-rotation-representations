"""Application entry window for the Open3D viewer."""

from __future__ import annotations

import open3d.visualization.gui as gui

from viz.coordinates import Z_UP, CoordinateSystem
from viz.panel import ControlPanel
from viz.scene_view import SceneView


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
        self.coordinate_system = Z_UP
        self.scene_view = SceneView(
            self.window.renderer,
            axis_size=axis_size,
            coordinate_system=self.coordinate_system,
        )
        self.scene_view.set_grid_visible(self.show_grid)
        self.panel = ControlPanel(
            self.window,
            show_grid=self.show_grid,
            coordinate_system=self.coordinate_system,
            on_show_grid=self.on_show_grid,
            on_coordinate_system=self.on_coordinate_system,
        )

        self.window.add_child(self.scene_view.widget)
        self.window.add_child(self.panel.widget)
        self.window.set_on_layout(self.on_layout)

    def on_show_grid(self, checked: bool) -> None:
        """Update grid visibility from the control panel."""
        self.show_grid = checked
        self.scene_view.set_grid_visible(checked)

    def on_coordinate_system(self, coordinate_system: CoordinateSystem) -> None:
        """Update up-axis and handedness from the control panel."""
        self.coordinate_system = coordinate_system
        self.scene_view.set_coordinate_system(coordinate_system)
        self.window.set_needs_layout()

    def on_layout(self, context: gui.LayoutContext) -> None:
        """Assign frames for the scene and panel."""
        content = self.window.content_rect
        self.scene_view.widget.frame = content
        self.panel.layout(content, context)
