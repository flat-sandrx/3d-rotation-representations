"""Camera orbit controls for SceneWidget."""

from __future__ import annotations

import numpy as np
import open3d.visualization.gui as gui

from viz.coordinates import Z_UP, CoordinateSystem

_ORBIT_SENS = 0.005
_MAX_ELEV = np.radians(89.0)


class CameraControls:
    """Camera controls for orbiting around a scene center."""

    def __init__(
        self,
        scene_widget: gui.SceneWidget,
        coordinate_system: CoordinateSystem = Z_UP,
    ) -> None:
        self.widget = scene_widget
        self.coordinate_system = coordinate_system
        self.orbiting = False
        self.last_x = 0.0
        self.last_y = 0.0
        self.widget.set_on_mouse(self.on_mouse)

    def set_coordinate_system(self, coordinate_system: CoordinateSystem) -> None:
        self.coordinate_system = coordinate_system
        center = np.asarray(self.widget.center_of_rotation, dtype=np.float64)
        eye = self.camera_eye()
        self.widget.look_at(center, eye, self.coordinate_system.up_vector)

    def on_mouse(self, event: gui.MouseEvent) -> gui.Widget.EventCallbackResult:
        left = event.is_button_down(gui.MouseButton.LEFT)
        plain = event.modifiers == 0

        if event.type == gui.MouseEvent.Type.BUTTON_DOWN and left and plain:
            self.orbiting = True
            self.last_x = float(event.x)
            self.last_y = float(event.y)
            return gui.Widget.EventCallbackResult.CONSUMED

        if event.type == gui.MouseEvent.Type.DRAG and self.orbiting:
            dx = float(event.x) - self.last_x
            dy = float(event.y) - self.last_y
            self.last_x = float(event.x)
            self.last_y = float(event.y)
            self.orbit(dx, dy)
            return gui.Widget.EventCallbackResult.CONSUMED

        if event.type == gui.MouseEvent.Type.BUTTON_UP and self.orbiting:
            self.orbiting = False
            return gui.Widget.EventCallbackResult.CONSUMED

        return gui.Widget.EventCallbackResult.IGNORED

    def camera_eye(self) -> np.ndarray:
        model = np.asarray(self.widget.scene.camera.get_model_matrix(), dtype=np.float64)
        return model[:3, 3].copy()

    def orbit(self, dx: float, dy: float) -> None:
        center = np.asarray(self.widget.center_of_rotation, dtype=np.float64)
        eye = self.camera_eye()
        offset = eye - center
        radius = np.linalg.norm(offset)
        if radius < 1e-8:
            return

        up = self.coordinate_system.up_vector
        e_az, e_el = self.coordinate_system.ground_axes()

        height = float(np.dot(offset, up))
        planar = offset - height * up
        # Match orbit sense to the hand rule (left-handed flips azimuth drag).
        az_sign = 1.0 if self.coordinate_system.right_handed else -1.0
        azimuth = (
            np.arctan2(np.dot(planar, e_el), np.dot(planar, e_az))
            - az_sign * dx * _ORBIT_SENS
        )
        elevation = np.arcsin(np.clip(height / radius, -1.0, 1.0)) + dy * _ORBIT_SENS
        elevation = float(np.clip(elevation, -_MAX_ELEV, _MAX_ELEV))

        cos_el = np.cos(elevation)
        offset = radius * (
            np.sin(elevation) * up
            + cos_el * (np.cos(azimuth) * e_az + np.sin(azimuth) * e_el)
        )
        self.widget.look_at(center, center + offset, up)
