"""Application entry window for the Open3D viewer."""

from __future__ import annotations

import numpy as np
import open3d.visualization.gui as gui

from core.interpolation import InterpolationMethod, RotationPlayer
from core.rotations import EulerOrder, Quaternion, RotationKind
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
        self.show_local_axes = True
        self.show_rotation_path = True
        self.coordinate_system = Z_UP
        self.scene_view = SceneView(
            self.window.renderer,
            axis_size=axis_size,
            coordinate_system=self.coordinate_system,
        )
        self.scene_view.set_grid_visible(self.show_grid)
        self.scene_view.set_gimbal_visible(self.show_gimbal)
        self.scene_view.set_local_axes_visible(self.show_local_axes)
        self.scene_view.set_rotation_path_visible(self.show_rotation_path)
        self.player = RotationPlayer()
        self.panel = ControlPanel(
            self.window,
            show_grid=self.show_grid,
            show_gimbal=self.show_gimbal,
            show_local_axes=self.show_local_axes,
            show_rotation_path=self.show_rotation_path,
            coordinate_system=self.coordinate_system,
            on_show_grid=self.on_show_grid,
            on_show_gimbal=self.on_show_gimbal,
            on_show_local_axes=self.on_show_local_axes,
            on_show_rotation_path=self.on_show_rotation_path,
            on_coordinate_system=self.on_coordinate_system,
            on_translation=self.on_translation,
            on_rotation=self.on_rotation,
            on_rotation_mode=self.on_rotation_mode,
            on_needs_layout=self.request_layout,
            on_capture_start=self.on_capture_start,
            on_capture_end=self.on_capture_end,
            on_interp_method=self.on_interp_method,
            on_interp_order=self.on_interp_order,
            on_play_toggle=self.on_play_toggle,
            on_interp_t=self.on_interp_t,
            on_interp_duration=self.on_interp_duration,
        )
        self.player.set_euler_order(self.panel.interpolation_order())
        self.player.set_method(self.panel.interpolation_method())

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
        """Advance rotation playback, sync axes overlay, and relayout on resize."""
        playing = self.player.playing
        if playing:
            sample = self.player.advance()
            if sample is not None:
                self.apply_orientation(sample)
            if not self.player.playing:
                self.panel.set_playing(False)
                self.panel.set_interp_t(self.player.t)
        self.scene_view.update_axes_overlay()
        content = self.window.content_rect
        size = (int(content.width), int(content.height))
        if size != self._content_size:
            self._content_size = size
            self.window.set_needs_layout()
        return playing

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

    def on_show_local_axes(self, checked: bool) -> None:
        """Update model-local axes visibility from the control panel."""
        self.show_local_axes = checked
        self.scene_view.set_local_axes_visible(checked)

    def on_show_rotation_path(self, checked: bool) -> None:
        """Update interpolation path visibility from the control panel."""
        self.show_rotation_path = checked
        self.scene_view.set_rotation_path_visible(checked)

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
        self.pause_playback()
        self.scene_view.set_rotation(kind, values, order)

    def on_rotation_mode(self, kind: RotationKind, order: EulerOrder) -> np.ndarray:
        """Convert the current orientation into the newly selected mode."""
        self.pause_playback()
        return self.scene_view.convert_rotation(kind, order)

    def current_quaternion(self) -> Quaternion:
        """Current scene orientation as a quaternion."""
        current = self.scene_view.current_rotation()
        if isinstance(current, Quaternion):
            return current
        return current.to_quaternion()

    def apply_orientation(self, orientation: Quaternion) -> None:
        """Show orientation in the active representation without changing translation."""
        kind, order = self.panel.selected_rotation()
        if kind == "euler":
            values = np.degrees(orientation.to_euler(order).angles)
        elif kind == "axis-angle":
            axis_angle = orientation.to_axis_angle()
            values = np.array(
                [*axis_angle.axis, float(np.degrees(axis_angle.angle))],
                dtype=np.float64,
            )
        else:
            values = np.asarray(orientation.q, dtype=np.float64)
        self.scene_view.set_rotation(kind, values, order)
        self.panel.set_rotation_values(kind, values)

    def pause_playback(self) -> None:
        """Stop playback and restore the Play label."""
        if self.player.playing:
            self.player.pause()
        self.panel.set_playing(False)
        if self.player.ready:
            self.panel.set_interp_t(self.player.t)

    def refresh_rotation_path(self) -> None:
        """Rebuild clip traces from the current interpolation method and order."""
        if self.player.ready:
            self.scene_view.set_rotation_path(
                self.player.sample_orientations(),
                method=self.player.method,
                euler_order=self.player.euler_order,
                start=self.player.start,
                end=self.player.end,
            )
        else:
            self.scene_view.set_rotation_path(None)

    def resample_clip(self) -> None:
        """Apply the orientation at the current clip time if both ends exist."""
        self.refresh_rotation_path()
        if not self.player.ready:
            return
        self.apply_orientation(self.player.orientation_at(self.player.t))
        self.panel.set_interp_t(self.player.t)

    def on_capture_start(self) -> None:
        """Store the current orientation as the interpolation start."""
        self.player.capture_start(self.current_quaternion())
        self.panel.set_playing(False)
        self.panel.set_interp_t(self.player.t)
        if self.player.ready:
            self.panel.set_interp_duration(self.player.duration)
            self.resample_clip()
        else:
            self.refresh_rotation_path()

    def on_capture_end(self) -> None:
        """Store the current orientation as the interpolation end."""
        self.player.capture_end(self.current_quaternion())
        self.panel.set_playing(False)
        self.panel.set_interp_t(self.player.t)
        if self.player.ready:
            self.panel.set_interp_duration(self.player.duration)
            self.resample_clip()
        else:
            self.refresh_rotation_path()

    def on_interp_method(self, method: InterpolationMethod) -> None:
        """Switch Euler lerp / quaternion slerp and re-sample the clip."""
        self.player.set_method(method)
        self.resample_clip()

    def on_interp_order(self, order: EulerOrder) -> None:
        """Update the Euler lerp order and re-sample the clip."""
        self.player.set_euler_order(order)
        self.resample_clip()

    def on_play_toggle(self) -> None:
        """Play or pause interpolation of the captured orientations."""
        if self.player.playing:
            self.pause_playback()
            return
        if not self.player.play():
            self.panel.set_playing(False)
            return
        self.panel.set_playing(True)
        self.resample_clip()

    def on_interp_t(self, t: float) -> None:
        """Scrub the interpolation timeline."""
        if self.player.playing:
            self.player.pause()
        self.panel.set_playing(False)
        self.player.set_t(t)
        self.resample_clip()

    def on_interp_duration(self, duration: float) -> None:
        """Override the geodesic default playback duration."""
        self.player.set_duration(duration)
