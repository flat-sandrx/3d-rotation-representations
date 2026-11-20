"""Default scene model loaded from local arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

_DATA = np.load(Path(__file__).with_name("model.npz"))
MODEL_VERTICES = np.asarray(_DATA["vertices"], dtype=np.float64)
MODEL_TRIANGLES = np.asarray(_DATA["triangles"], dtype=np.int32)
MODEL_NORMALS = np.asarray(_DATA["normals"], dtype=np.float64)


def default_model() -> o3d.geometry.TriangleMesh:
    """Return a fresh TriangleMesh of the bundled model."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(MODEL_VERTICES)
    mesh.triangles = o3d.utility.Vector3iVector(MODEL_TRIANGLES)
    mesh.vertex_normals = o3d.utility.Vector3dVector(MODEL_NORMALS)
    return mesh
