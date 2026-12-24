"""Mode-aware gimbal geometry for Euler, axis-angle, and quaternion views."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

from core.rotations import AXIS, EulerOrder, RotationKind, rotation_matrix_nd
from viz.coordinates import AXIS_COLOR

GIMBAL_NAMES = ("gimbal_outer", "gimbal_middle", "gimbal_inner")
AXIS_RING_NAME = "axis_gimbal_ring"
AXIS_LINE_NAME = "axis_gimbal_axis"
AXIS_GIMBAL_COLOR = [0.95, 0.82, 0.28, 1.0]
# Scales are relative to the model AABB. 1.0 on the inner ring matches the AABB.
INNER_RADIUS_SCALE = 1.0
MIDDLE_RADIUS_SCALE = 1.0
OUTER_RADIUS_SCALE = 1.0
DEFAULT_INNER_RADIUS = 1.55 * 0.64
DEFAULT_TUBE_RADIUS = 0.035
# Map default torus (+Z hole) onto each coordinate axis.
AXIS_ALIGN = {
    "x": rotation_matrix_nd(np.pi / 2, AXIS["y"]),
    "y": rotation_matrix_nd(-np.pi / 2, AXIS["x"]),
    "z": np.eye(3, dtype=np.float64),
}


def rotation_align_z_to(axis: np.ndarray) -> np.ndarray:
    """
    Rotation that maps +Z onto a target axis.

    Parameters
    ----------
    axis :
        Target axis direction. Need not be unit length.
    """
    z = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(z))
    if norm < 1e-12:
        z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z = z / norm
    helper = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(z[2]) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def aabb_fit_radius(bounds: o3d.geometry.AxisAlignedBoundingBox) -> float:
    """Radius of the AABB bounding sphere: half the box diagonal."""
    extent = np.asarray(bounds.max_bound, dtype=np.float64) - np.asarray(
        bounds.min_bound, dtype=np.float64
    )
    return 0.5 * float(np.linalg.norm(extent))


def gimbal_inner_radius_for_aabb(bounds: o3d.geometry.AxisAlignedBoundingBox) -> float:
    """Inner-ring radius: INNER_RADIUS_SCALE times the model AABB size."""
    return INNER_RADIUS_SCALE * aabb_fit_radius(bounds)


def gimbal_tube_radius(inner_radius: float) -> float:
    """Tube radius scaled with the inner ring."""
    return DEFAULT_TUBE_RADIUS * (inner_radius / DEFAULT_INNER_RADIUS)


class EulerGimbal:
    """Three nested rings, one per Euler axis in apply-order."""

    def __init__(self, radius: float = 1.55, tube: float = 0.035) -> None:
        """
        Parameters
        ----------
        radius :
            Inner ring major radius. At INNER_RADIUS_SCALE = 1 this matches the AABB.
        tube :
            Torus tube radius.
        """
        self.visible = False
        self.radii = (
            radius * OUTER_RADIUS_SCALE,
            radius * MIDDLE_RADIUS_SCALE,
            radius * INNER_RADIUS_SCALE,
        )
        self.tube = tube
        self.materials = {
            name: self.make_material([1.0, 1.0, 1.0, 1.0]) for name in GIMBAL_NAMES
        }

    def make_material(self, color: list[float]) -> rendering.MaterialRecord:
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.base_color = color
        return material

    def torus(self, radius: float) -> o3d.geometry.TriangleMesh:
        """Torus in the XY plane (hole along +Z)."""
        mesh = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=radius,
            tube_radius=self.tube,
            radial_resolution=48,
            tubular_resolution=16,
        )
        mesh.compute_vertex_normals()
        return mesh

    def add_to_scene(self, scene: rendering.Open3DScene) -> None:
        """Add the three ring geometries (initially hidden)."""
        for name, radius in zip(GIMBAL_NAMES, self.radii):
            scene.add_geometry(name, self.torus(radius), self.materials[name])
            scene.show_geometry(name, self.visible)

    def set_visible(self, scene: rendering.Open3DScene, visible: bool) -> None:
        """Show or hide all gimbal rings."""
        self.visible = visible
        for name in GIMBAL_NAMES:
            scene.show_geometry(name, visible)

    def update(
        self,
        scene: rendering.Open3DScene,
        angles: np.ndarray,
        order: EulerOrder,
        translation: np.ndarray,
    ) -> None:
        """
        Pose rings for the Euler apply-sequence in order.

        Outer ring = first axis in order, then middle, then inner.
        Each child inherits rotations of its parents, matching
        EulerAngle.to_matrix.
        """
        angles = np.asarray(angles, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        for name, axis_char in zip(GIMBAL_NAMES, order):
            self.materials[name].base_color = AXIS_COLOR[axis_char]
            scene.modify_geometry_material(name, self.materials[name])

            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = R @ AXIS_ALIGN[axis_char]
            transform[:3, 3] = translation
            scene.set_geometry_transform(name, transform)

            R = rotation_matrix_nd(float(angles[AXIS[axis_char]]), AXIS[axis_char]) @ R


class AxisAngleGimbal:
    """Single ring perpendicular to a rotation axis, plus a line along that axis."""

    def __init__(self, radius: float = 1.55, tube: float = 0.035) -> None:
        """
        Parameters
        ----------
        radius :
            Ring major radius.
        tube :
            Torus tube radius.
        """
        self.visible = False
        self.radius = radius
        self.tube = tube
        self.ring_material = rendering.MaterialRecord()
        self.ring_material.shader = "defaultUnlit"
        self.ring_material.base_color = AXIS_GIMBAL_COLOR
        self.axis_material = rendering.MaterialRecord()
        self.axis_material.shader = "defaultUnlit"
        self.axis_material.base_color = AXIS_GIMBAL_COLOR

    def torus(self) -> o3d.geometry.TriangleMesh:
        """Torus in the XY plane (hole along +Z)."""
        mesh = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=self.radius,
            tube_radius=self.tube,
            radial_resolution=48,
            tubular_resolution=16,
        )
        mesh.compute_vertex_normals()
        return mesh

    def axis_mesh(self) -> o3d.geometry.TriangleMesh:
        """Thin cylinder along +Z, long enough to pass through the ring."""
        mesh = o3d.geometry.TriangleMesh.create_cylinder(
            radius=self.tube * 0.7,
            height=2.35 * self.radius,
            resolution=16,
            split=1,
        )
        mesh.compute_vertex_normals()
        return mesh

    def add_to_scene(self, scene: rendering.Open3DScene) -> None:
        """Add the ring and axis (initially hidden)."""
        scene.add_geometry(AXIS_RING_NAME, self.torus(), self.ring_material)
        scene.add_geometry(AXIS_LINE_NAME, self.axis_mesh(), self.axis_material)
        scene.show_geometry(AXIS_RING_NAME, self.visible)
        scene.show_geometry(AXIS_LINE_NAME, self.visible)

    def set_visible(self, scene: rendering.Open3DScene, visible: bool) -> None:
        """Show or hide the axis-angle ring and axis."""
        self.visible = visible
        scene.show_geometry(AXIS_RING_NAME, visible)
        scene.show_geometry(AXIS_LINE_NAME, visible)

    def update(
        self,
        scene: rendering.Open3DScene,
        axis: np.ndarray,
        translation: np.ndarray,
    ) -> None:
        """
        Align the ring and axis line with the given rotation axis.

        Parameters
        ----------
        axis :
            Rotation axis in world space.
        translation :
            Model origin.
        """
        rotation = rotation_align_z_to(axis)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = np.asarray(translation, dtype=np.float64)
        scene.set_geometry_transform(AXIS_RING_NAME, transform)
        scene.set_geometry_transform(AXIS_LINE_NAME, transform)


class RotationGimbal:
    """Show nested Euler rings or an axis-angle ring, depending on rotation mode."""

    def __init__(self, radius: float = 1.55, tube: float = 0.035) -> None:
        """
        Parameters
        ----------
        radius :
            Inner Euler-ring radius. Axis-angle uses the corresponding outer radius.
        tube :
            Torus tube radius.
        """
        self.visible = False
        self.kind: RotationKind = "euler"
        self.euler = EulerGimbal(radius=radius, tube=tube)
        self.axis = AxisAngleGimbal(radius=radius * OUTER_RADIUS_SCALE, tube=tube)

    def add_to_scene(self, scene: rendering.Open3DScene) -> None:
        """Add both gimbal styles, initially hidden."""
        self.euler.add_to_scene(scene)
        self.axis.add_to_scene(scene)

    def set_visible(self, scene: rendering.Open3DScene, visible: bool) -> None:
        """Remember the Show Gimbal state and apply it for the current mode."""
        self.visible = visible
        self.apply_visibility(scene)

    def set_kind(self, scene: rendering.Open3DScene, kind: RotationKind) -> None:
        """Switch Euler rings versus the axis-angle ring and axis."""
        self.kind = kind
        self.apply_visibility(scene)

    def apply_visibility(self, scene: rendering.Open3DScene) -> None:
        """Show only the widget that matches the current mode and toggle."""
        show_euler = self.visible and self.kind == "euler"
        show_axis = self.visible and self.kind != "euler"
        self.euler.set_visible(scene, show_euler)
        self.axis.set_visible(scene, show_axis)

    def update_euler(
        self,
        scene: rendering.Open3DScene,
        angles: np.ndarray,
        order: EulerOrder,
        translation: np.ndarray,
    ) -> None:
        """Pose the nested Euler rings."""
        self.euler.update(scene, angles, order, translation)

    def update_axis(
        self,
        scene: rendering.Open3DScene,
        axis: np.ndarray,
        translation: np.ndarray,
    ) -> None:
        """Pose the axis-angle ring and axis line."""
        self.axis.update(scene, axis, translation)
