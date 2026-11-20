"""Scene widget and grid geometry for the Open3D viewer."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from core.rotations import AxisAngle, EulerAngle, EulerOrder, Quaternion, RotationKind
from viz.camera_controls import CameraControls
from viz.coordinates import Z_UP, CoordinateSystem

GRID_NAME = "grid"
MONKEY_NAME = "monkey"
AXES_NAME = "axes"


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
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(renderer)
        self.widget.scene.set_background([0.12, 0.12, 0.14, 1.0])
        self.grid_visible = False
        self.coordinate_system = coordinate_system
        self.axis_size = axis_size
        self.translation = np.zeros(3, dtype=np.float64)
        self.rotation_kind: RotationKind = "euler"
        self.euler_order: EulerOrder = "xyz"
        self.rotation_values = np.zeros(3, dtype=np.float64)

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)
        axes_material = rendering.MaterialRecord()
        axes_material.shader = "defaultUnlit"
        self.widget.scene.add_geometry(AXES_NAME, axes, axes_material)
        self.apply_axes_transform()

        monkey = o3d.io.read_triangle_mesh(o3d.data.MonkeyModel().path)
        monkey.compute_vertex_normals()
        monkey_material = rendering.MaterialRecord()
        monkey_material.shader = "defaultLit"
        monkey_material.base_color = [0.75, 0.75, 0.78, 1.0]
        self.widget.scene.add_geometry(MONKEY_NAME, monkey, monkey_material)
        self.apply_model_transform()

        self.grid_material = rendering.MaterialRecord()
        self.grid_material.shader = "unlitLine"
        self.grid_material.line_width = 1.0
        self.add_grid()

        bounds = monkey.get_axis_aligned_bounding_box()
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

    def axes_transform(self) -> np.ndarray:
        scale = self.coordinate_system.axes_scale()
        transform = np.eye(4, dtype=np.float64)
        transform[0, 0] = scale[0]
        transform[1, 1] = scale[1]
        transform[2, 2] = scale[2]
        return transform

    def apply_axes_transform(self) -> None:
        self.scene.set_geometry_transform(AXES_NAME, self.axes_transform())

    def current_rotation(self) -> EulerAngle | AxisAngle | Quaternion:
        """Return the active rotation as a Rotations object."""
        values = self.rotation_values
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
        """Apply the current translation/rotation to the monkey model."""
        self.scene.set_geometry_transform(MONKEY_NAME, self.model_transform())

    def set_translation(self, translation: np.ndarray) -> None:
        """
        Parameters
        ----------
        translation :
            Model translation [x, y, z].
        """
        self.translation = np.asarray(translation, dtype=np.float64)
        self.apply_model_transform()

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
        self.rotation_values = np.asarray(values, dtype=np.float64)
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
        self.apply_axes_transform()
        self.camera_controls.set_coordinate_system(coordinate_system)
