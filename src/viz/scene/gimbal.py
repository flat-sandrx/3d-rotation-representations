"""Nested Euler-angle gimbal geometry for demonstrating gimbal lock."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

from core.rotations import AXIS, EulerOrder, rotation_matrix_nd
from viz.coordinates import AXIS_COLOR

GIMBAL_NAMES = ("gimbal_outer", "gimbal_middle", "gimbal_inner")
# Map default torus (+Z hole) onto each coordinate axis.
AXIS_ALIGN = {
    "x": rotation_matrix_nd(np.pi / 2, AXIS["y"]),
    "y": rotation_matrix_nd(-np.pi / 2, AXIS["x"]),
    "z": np.eye(3, dtype=np.float64),
}


class EulerGimbal:
    """Three nested rings, one per Euler axis in apply-order."""

    def __init__(self, radius: float = 1.55, tube: float = 0.035) -> None:
        """
        Parameters
        ----------
        radius :
            Outer ring major radius.
        tube :
            Torus tube radius.
        """
        self.visible = False
        self.radii = (radius, radius * 0.82, radius * 0.64)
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
