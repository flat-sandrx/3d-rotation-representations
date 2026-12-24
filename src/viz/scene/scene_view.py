"""Scene widget and grid geometry for the Open3D viewer."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from core.rotations import AxisAngle, EulerAngle, EulerOrder, Quaternion, RotationKind
from viz.assets.model import default_model
from viz.coordinates import Z_UP, CoordinateSystem
from viz.scene.axes_overlay import AxesOverlay
from viz.scene.camera_controls import CameraControls
from viz.scene.gimbal import (
    RotationGimbal,
    gimbal_inner_radius_for_aabb,
    gimbal_tube_radius,
)
from viz.scene.rotation_path import PATH_NAME, path_material, rotation_path_lineset

GRID_NAME = "grid"
MODEL_NAME = "model"
LOCAL_AXES_NAME = "local_axes"
PATH_SAMPLES_RADIUS_SCALE = 1.25


def fading_ground_grid(
    coordinate_system: CoordinateSystem,
    half_extent: float = 24.0,
    step: float = 1.0,
    fade_start: float = 0.65,
) -> o3d.geometry.LineSet:
    """
    Build a ground-plane line grid with edge falloff.

    Parameters
    ----------
    coordinate_system :
        Up-axis convention; the grid lies in the plane orthogonal to up.
    half_extent :
        Half-width of the grid in world units.
    step :
        Spacing between adjacent grid lines.
    fade_start :
        Fraction of half_extent where intensity begins to fall off.

    Returns
    -------
    open3d.geometry.LineSet
        Grid in the ground plane of coordinate_system.
    """
    u, v = coordinate_system.ground_axes()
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
            frac = (r - fade_start) / (1.0 - fade_start)
            fade = (1.0 - frac) ** 2
        intensity = 0.35 * fade

        idx = len(points)
        p0 = (-half_extent * u + t * v).tolist()
        p1 = (half_extent * u + t * v).tolist()
        points.extend([p0, p1])
        lines.append([idx, idx + 1])
        colors.append([intensity, intensity, intensity])

        idx = len(points)
        p0 = (t * u - half_extent * v).tolist()
        p1 = (t * u + half_extent * v).tolist()
        points.extend([p0, p1])
        lines.append([idx, idx + 1])
        colors.append([intensity, intensity, intensity])

    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    grid.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    grid.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return grid


class SceneView:
    """Open3D scene with a model,coordinate frame, and optional ground grid."""

    def __init__(
        self,
        renderer: rendering.Renderer,
        axis_size: float = 1.0,
        coordinate_system: CoordinateSystem = Z_UP,
    ) -> None:
        """
        Parameters
        ----------
        renderer :
            Window renderer used to create the scene.
        axis_size :
            Length of the coordinate-frame axes.
        coordinate_system :
            Initial up-axis convention.
        """
        self._axes_overlay_key: tuple | None = None
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(renderer)
        self.widget.scene.set_background([0.12, 0.12, 0.14, 1.0])
        self.grid_visible = False
        self.local_axes_visible = True
        self.rotation_path_visible = True
        self._path_orientations: list[Quaternion] | None = None
        self.coordinate_system = coordinate_system
        self.axis_size = axis_size
        self.translation = np.zeros(3, dtype=np.float64)
        self.rotation_kind: RotationKind = "euler"
        self.euler_order: EulerOrder = "xyz"
        self.rotation_values = np.zeros(3, dtype=np.float64)

        model = default_model()
        model_material = rendering.MaterialRecord()
        model_material.shader = "defaultLit"
        model_material.base_color = [0.75, 0.75, 0.78, 1.0]
        self.widget.scene.add_geometry(MODEL_NAME, model, model_material)

        local_axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.25 * axis_size)
        local_axes_material = rendering.MaterialRecord()
        local_axes_material.shader = "defaultUnlit"
        self.widget.scene.add_geometry(LOCAL_AXES_NAME, local_axes, local_axes_material)

        bounds = model.get_axis_aligned_bounding_box()
        inner_radius = gimbal_inner_radius_for_aabb(bounds)
        self.gimbal = RotationGimbal(
            radius=inner_radius,
            tube=gimbal_tube_radius(inner_radius),
        )
        self.gimbal.add_to_scene(self.widget.scene)
        self.gimbal.set_kind(self.widget.scene, self.rotation_kind)
        self.apply_model_transform()

        self.grid_material = rendering.MaterialRecord()
        self.grid_material.shader = "unlitLine"
        self.grid_material.line_width = 1.0
        self.add_grid()
        self.path_material = path_material()

        self.axes_overlay = AxesOverlay(renderer)
        self.axes_overlay.apply_scale(self.coordinate_system)

        center = bounds.get_center()
        self.widget.setup_camera(60.0, bounds, center)
        extent = bounds.get_extent()
        distance = float(np.linalg.norm(extent)) * 1.2
        eye = self.default_eye(center, distance)
        self.widget.look_at(center, eye, self.coordinate_system.up_vector)
        self.widget.center_of_rotation = center
        self.camera_controls = CameraControls(self.widget, self.coordinate_system)

    @property
    def scene(self) -> rendering.Open3DScene:
        """Underlying Open3D scene."""
        return self.widget.scene

    def default_eye(self, center: np.ndarray, distance: float) -> np.ndarray:
        u, v = self.coordinate_system.ground_axes()
        up = self.coordinate_system.up_vector
        return center + distance * (0.85 * u + 0.55 * v + 0.45 * up)

    def add_grid(self) -> None:
        grid = fading_ground_grid(self.coordinate_system)
        if self.scene.has_geometry(GRID_NAME):
            self.scene.remove_geometry(GRID_NAME)
        self.scene.add_geometry(GRID_NAME, grid, self.grid_material)
        self.scene.show_geometry(GRID_NAME, self.grid_visible)

    def set_grid_visible(self, visible: bool) -> None:
        """
        Parameters
        ----------
        visible :
            If True, show the ground grid; otherwise hide it.
        """
        self.grid_visible = visible
        self.scene.show_geometry(GRID_NAME, visible)

    def set_local_axes_visible(self, visible: bool) -> None:
        """
        Parameters
        ----------
        visible :
            If True, show the model-local coordinate frame; otherwise hide it.
        """
        self.local_axes_visible = visible
        self.scene.show_geometry(LOCAL_AXES_NAME, visible)

    def set_rotation_path_visible(self, visible: bool) -> None:
        """
        Parameters
        ----------
        visible :
            If True, show the interpolation axis-tip traces; otherwise hide them.
        """
        self.rotation_path_visible = visible
        if self.scene.has_geometry(PATH_NAME):
            self.scene.show_geometry(PATH_NAME, visible)

    def set_rotation_path(self, orientations: list[Quaternion] | None) -> None:
        """
        Rebuild the interpolation path from clip samples.

        Parameters
        ----------
        orientations :
            Samples from start to end, or None to clear the path.
        """
        self._path_orientations = None if orientations is None else list(orientations)
        self.rebuild_rotation_path()

    def rebuild_rotation_path(self) -> None:
        """Refresh path geometry at the current translation."""
        if self.scene.has_geometry(PATH_NAME):
            self.scene.remove_geometry(PATH_NAME)
        if self._path_orientations is None or len(self._path_orientations) < 2:
            return
        path = rotation_path_lineset(
            self._path_orientations,
            self.translation,
            PATH_SAMPLES_RADIUS_SCALE * self.axis_size,
        )
        self.scene.add_geometry(PATH_NAME, path, self.path_material)
        self.scene.show_geometry(PATH_NAME, self.rotation_path_visible)

    def update_axes_overlay(self) -> None:
        """Match the overlay to the main camera if the view changed."""
        eye = self.camera_controls.camera_eye()
        center = np.asarray(self.widget.center_of_rotation, dtype=np.float64)
        up = self.coordinate_system.up_vector
        key = (tuple(eye.tolist()), tuple(center.tolist()), tuple(up.tolist()))
        if key == self._axes_overlay_key:
            return
        self._axes_overlay_key = key
        self.axes_overlay.sync_camera(eye, center, up)

    def layout_axes_overlay(self, content: gui.Rect) -> None:
        """Place the global axes overlay and sync its camera."""
        self.axes_overlay.layout(content)
        self._axes_overlay_key = None
        self.update_axes_overlay()

    def safe_rotation_values(self, kind: RotationKind, values: np.ndarray) -> np.ndarray:
        """
        Return a finite parameter vector that the rotation constructors accept.

        Degenerate axis-angle axes fall back to +Z. A zero or non-finite
        quaternion falls back to identity.
        """
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if kind == "euler":
            if values.shape != (3,) or not np.isfinite(values).all():
                return np.zeros(3, dtype=np.float64)
            return values
        if kind == "axis-angle":
            if values.shape != (4,) or not np.isfinite(values).all():
                return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
            safe = values.copy()
            if float(np.linalg.norm(safe[:3])) < 1e-12:
                safe[:3] = (0.0, 0.0, 1.0)
            return safe
        if values.shape != (4,) or not np.isfinite(values).all():
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if float(np.linalg.norm(values)) < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return values

    def current_rotation(self) -> EulerAngle | AxisAngle | Quaternion:
        """Return the active rotation as a Rotations object."""
        values = self.safe_rotation_values(self.rotation_kind, self.rotation_values)
        if self.rotation_kind == "euler":
            return EulerAngle(values, order=self.euler_order, degrees=True)
        if self.rotation_kind == "axis-angle":
            return AxisAngle(values[:3], float(values[3]), degrees=True)
        return Quaternion(values)

    def rotation_matrix(self) -> np.ndarray:
        """3x3 rotation from the active representation in core.rotations."""
        return self.current_rotation().to_matrix()

    def model_transform(self) -> np.ndarray:
        """4x4 model matrix from translation and the active rotation."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation_matrix()
        transform[:3, 3] = self.translation
        return transform

    def apply_model_transform(self) -> None:
        """Apply the current translation/rotation to the model, local axes, and gimbal."""
        transform = self.model_transform()
        self.scene.set_geometry_transform(MODEL_NAME, transform)
        self.scene.set_geometry_transform(LOCAL_AXES_NAME, transform)
        self.apply_gimbal_transform()

    def euler_angles_radians(self) -> np.ndarray:
        """Euler angles for the active euler_order (radians)."""
        if self.rotation_kind == "euler":
            return np.radians(self.rotation_values)
        current = self.current_rotation()
        q = current if isinstance(current, Quaternion) else current.to_quaternion()
        return q.to_euler(self.euler_order).angles

    def gimbal_axis(self) -> np.ndarray:
        """
        Axis used by the axis-angle / quaternion gimbal.

        Axis-Angle mode uses the edited axis so the ring follows Ax/Ay/Az
        even at 0 degrees. Quaternion mode uses the equivalent axis-angle
        axis, with +Z as the identity fallback.
        """
        if self.rotation_kind == "axis-angle":
            axis = self.safe_rotation_values("axis-angle", self.rotation_values)[:3]
            return axis
        current = self.current_rotation()
        quaternion = current if isinstance(current, Quaternion) else current.to_quaternion()
        return np.asarray(quaternion.to_axis_angle().axis, dtype=np.float64)

    def apply_gimbal_transform(self) -> None:
        """Pose the gimbal that matches the active rotation mode."""
        self.gimbal.set_kind(self.scene, self.rotation_kind)
        if not self.gimbal.visible:
            return
        if self.rotation_kind == "euler":
            self.gimbal.update_euler(
                self.scene,
                self.euler_angles_radians(),
                self.euler_order,
                self.translation,
            )
            return
        self.gimbal.update_axis(self.scene, self.gimbal_axis(), self.translation)

    def set_gimbal_visible(self, visible: bool) -> None:
        """
        Parameters
        ----------
        visible :
            If True, show the gimbal for the active rotation mode; otherwise hide it.
        """
        self.gimbal.set_visible(self.scene, visible)
        if visible:
            self.apply_gimbal_transform()

    def set_translation(self, translation: np.ndarray) -> None:
        """
        Parameters
        ----------
        translation :
            Model translation [x, y, z].
        """
        self.translation = np.asarray(translation, dtype=np.float64)
        self.apply_model_transform()
        self.rebuild_rotation_path()

    def set_rotation(
        self,
        kind: RotationKind,
        values: np.ndarray,
        order: EulerOrder,
    ) -> None:
        """
        Parameters
        ----------
        kind :
            "euler", "axis-angle", or "quaternion".
        values :
            Parameter vector for that kind (degrees for Euler / axis-angle).
        order :
            Euler apply-order (used when kind is "euler").
        """
        self.rotation_kind = kind
        self.euler_order = order
        self.rotation_values = self.safe_rotation_values(kind, values)
        self.gimbal.set_kind(self.scene, kind)
        self.apply_model_transform()

    def convert_rotation(self, kind: RotationKind, order: EulerOrder) -> np.ndarray:
        """
        Switch representation while preserving the current orientation.

        Parameters
        ----------
        kind :
            Target representation kind.
        order :
            Euler apply-order (used when kind is "euler").

        Returns
        -------
        numpy.ndarray
            Parameter vector for the target kind.
        """
        current = self.current_rotation()
        q = current if isinstance(current, Quaternion) else current.to_quaternion()
        if kind == "euler":
            values = np.degrees(q.to_euler(order).angles)
        elif kind == "axis-angle":
            aa = q.to_axis_angle()
            values = np.array([*aa.axis, float(np.degrees(aa.angle))], dtype=np.float64)
        else:
            values = np.asarray(q.q, dtype=np.float64)
        self.set_rotation(kind, values, order)
        return values

    def set_coordinate_system(self, coordinate_system: CoordinateSystem) -> None:
        """
        Parameters
        ----------
        coordinate_system :
            Up-axis and handedness to apply to grid, axes, and camera orbit.
        """
        self.coordinate_system = coordinate_system
        self.add_grid()
        self.axes_overlay.apply_scale(coordinate_system)
        self.camera_controls.set_coordinate_system(coordinate_system)
        self._axes_overlay_key = None
        self.update_axes_overlay()
