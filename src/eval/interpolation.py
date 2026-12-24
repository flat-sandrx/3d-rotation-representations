"""Visual and numerical comparison of Euler lerp and quaternion slerp."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from core.interpolation import geodesic_angle, lerp_euler, slerp
from core.rotations import EulerAngle, Quaternion

EULER_ORDER = "zyx"
N_PATH_SAMPLES = 101
BODY_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float64)
# Large ZYX angles, not a pure single-axis turn, so the two paths differ.
START_EULER_DEG = np.array([25.0, 40.0, -20.0], dtype=np.float64)
END_EULER_DEG = np.array([130.0, 65.0, 95.0], dtype=np.float64)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval_output"


def endpoint_orientations() -> tuple[Quaternion, Quaternion]:
    """Return the documented Euler ZYX start and end orientations."""
    start = EulerAngle(START_EULER_DEG, order=EULER_ORDER, degrees=True).to_quaternion()
    end = EulerAngle(END_EULER_DEG, order=EULER_ORDER, degrees=True).to_quaternion()
    return start, end


def sample_clip(
    start: Quaternion,
    end: Quaternion,
    method: str,
    count: int = N_PATH_SAMPLES,
) -> list[Quaternion]:
    """
    Sample an interpolation clip at equally spaced times in [0, 1].

    Parameters
    ----------
    start, end :
        Endpoint orientations.
    method :
        "euler" or "slerp".
    count :
        Number of samples, including both endpoints.
    """
    if count < 2:
        raise ValueError("count must be at least 2")
    samples: list[Quaternion] = []
    for i in range(count):
        t = i / (count - 1)
        if method == "euler":
            samples.append(lerp_euler(start, end, t, EULER_ORDER))
        elif method == "slerp":
            samples.append(slerp(start, end, t))
        else:
            raise ValueError(f"unknown interpolation method: {method}")
    return samples


def body_axis_path(orientations: list[Quaternion]) -> np.ndarray:
    """World-space tips of the local +X body axis for each orientation."""
    points = [orientation.to_matrix() @ BODY_AXIS for orientation in orientations]
    return np.asarray(points, dtype=np.float64)


def polyline_length(points: np.ndarray) -> float:
    """Euclidean length of a polyline."""
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def rotation_path_length(orientations: list[Quaternion]) -> float:
    """Sum of rotation angles between consecutive orientations."""
    return float(
        sum(
            geodesic_angle(orientations[i], orientations[i + 1])
            for i in range(len(orientations) - 1)
        )
    )


def angular_speed_profile(orientations: list[Quaternion]) -> tuple[np.ndarray, np.ndarray]:
    """
    Finite-difference angular speed along t in [0, 1].

    Returns
    -------
    t_mid, omega :
        Midpoint times and |ω| in radians per unit interpolation parameter.
    """
    count = len(orientations)
    dt = 1.0 / (count - 1)
    omega = np.empty(count - 1, dtype=np.float64)
    t_mid = np.empty(count - 1, dtype=np.float64)
    for i in range(count - 1):
        omega[i] = geodesic_angle(orientations[i], orientations[i + 1]) / dt
        t_mid[i] = (i + 0.5) * dt
    return t_mid, omega


def max_geodesic_deviation(
    euler_samples: list[Quaternion],
    slerp_samples: list[Quaternion],
) -> float:
    """Maximum geodesic angle between Euler and slerp samples at the same t."""
    return float(
        max(
            geodesic_angle(euler_q, slerp_q)
            for euler_q, slerp_q in zip(euler_samples, slerp_samples)
        )
    )


def speed_stats(omega: np.ndarray) -> dict[str, float]:
    """Min, max, mean, and std of an angular-speed profile."""
    return {
        "min": float(np.min(omega)),
        "max": float(np.max(omega)),
        "mean": float(np.mean(omega)),
        "std": float(np.std(omega)),
    }


def _sphere_wireframe() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 18)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def save_body_axis_figure(
    euler_path: np.ndarray,
    slerp_path: np.ndarray,
    output_path: Path,
) -> None:
    """Save a 3D plot of both body-axis traces on the unit sphere."""
    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    sx, sy, sz = _sphere_wireframe()
    ax.plot_wireframe(sx, sy, sz, color="0.85", linewidth=0.4, rstride=2, cstride=2)
    ax.plot(
        euler_path[:, 0],
        euler_path[:, 1],
        euler_path[:, 2],
        color="#c44e52",
        linewidth=2.0,
        label="Euler ZYX lerp",
    )
    ax.plot(
        slerp_path[:, 0],
        slerp_path[:, 1],
        slerp_path[:, 2],
        color="#4c72b0",
        linewidth=2.0,
        label="Quaternion slerp",
    )
    ax.scatter(*euler_path[0], color="0.15", s=36, label="Start")
    ax.scatter(*euler_path[-1], color="0.15", s=36, marker="s", label="End")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Path of the body +X axis")
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_angular_velocity_figure(
    t_euler: np.ndarray,
    omega_euler: np.ndarray,
    t_slerp: np.ndarray,
    omega_slerp: np.ndarray,
    output_path: Path,
) -> None:
    """Save both angular-speed profiles versus interpolation parameter t."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(t_euler, omega_euler, color="#c44e52", linewidth=2.0, label="Euler ZYX lerp")
    ax.plot(t_slerp, omega_slerp, color="#4c72b0", linewidth=2.0, label="Quaternion slerp")
    ax.set_xlabel("t")
    ax.set_ylabel("|ω| (rad / unit t)")
    ax.set_title("Angular velocity profile")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def run_interpolation_comparison(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    count: int = N_PATH_SAMPLES,
) -> dict[str, object]:
    """
    Compare Euler ZYX lerp and slerp, save figures, and return metrics.

    Parameters
    ----------
    output_dir :
        Directory for body_axis_path.png and angular_velocity.png.
    count :
        Number of samples along each clip.
    """
    start, end = endpoint_orientations()
    euler_samples = sample_clip(start, end, "euler", count=count)
    slerp_samples = sample_clip(start, end, "slerp", count=count)
    euler_path = body_axis_path(euler_samples)
    slerp_path = body_axis_path(slerp_samples)
    t_euler, omega_euler = angular_speed_profile(euler_samples)
    t_slerp, omega_slerp = angular_speed_profile(slerp_samples)

    output_dir.mkdir(parents=True, exist_ok=True)
    body_fig = output_dir / "body_axis_path.png"
    speed_fig = output_dir / "angular_velocity.png"
    save_body_axis_figure(euler_path, slerp_path, body_fig)
    save_angular_velocity_figure(t_euler, omega_euler, t_slerp, omega_slerp, speed_fig)

    return {
        "start_euler_deg": START_EULER_DEG,
        "end_euler_deg": END_EULER_DEG,
        "geodesic_distance": geodesic_angle(start, end),
        "euler_body_axis_length": polyline_length(euler_path),
        "slerp_body_axis_length": polyline_length(slerp_path),
        "euler_rotation_length": rotation_path_length(euler_samples),
        "slerp_rotation_length": rotation_path_length(slerp_samples),
        "max_geodesic_deviation": max_geodesic_deviation(euler_samples, slerp_samples),
        "euler_speed": speed_stats(omega_euler),
        "slerp_speed": speed_stats(omega_slerp),
        "body_axis_figure": body_fig,
        "angular_velocity_figure": speed_fig,
    }


def print_interpolation_report(metrics: dict[str, object]) -> None:
    """Print numerical interpolation metrics and figure paths."""
    start = np.asarray(metrics["start_euler_deg"], dtype=np.float64)
    end = np.asarray(metrics["end_euler_deg"], dtype=np.float64)
    euler_speed = metrics["euler_speed"]
    slerp_speed = metrics["slerp_speed"]
    assert isinstance(euler_speed, dict)
    assert isinstance(slerp_speed, dict)

    print()
    print("Interpolation comparison (Euler ZYX lerp vs quaternion slerp)")
    print(
        "Endpoints (ZYX degrees, stored as [x, y, z]): "
        f"start={start.tolist()}, end={end.tolist()}"
    )
    print(f"{'metric':<36} {'Euler lerp':>14} {'slerp':>14}")
    print("-" * 66)
    print(
        f"{'body-axis path length':<36} "
        f"{float(metrics['euler_body_axis_length']):14.6f} "
        f"{float(metrics['slerp_body_axis_length']):14.6f}"
    )
    print(
        f"{'rotation path length (rad)':<36} "
        f"{float(metrics['euler_rotation_length']):14.6f} "
        f"{float(metrics['slerp_rotation_length']):14.6f}"
    )
    print(
        f"{'geodesic endpoint distance (rad)':<36} "
        f"{'':>14} "
        f"{float(metrics['geodesic_distance']):14.6f}"
    )
    print(
        f"{'max geodesic deviation (rad)':<36} "
        f"{float(metrics['max_geodesic_deviation']):14.6f}"
    )
    print(
        f"{'|ω| min (rad / unit t)':<36} "
        f"{euler_speed['min']:14.6f} {slerp_speed['min']:14.6f}"
    )
    print(
        f"{'|ω| max (rad / unit t)':<36} "
        f"{euler_speed['max']:14.6f} {slerp_speed['max']:14.6f}"
    )
    print(
        f"{'|ω| mean (rad / unit t)':<36} "
        f"{euler_speed['mean']:14.6f} {slerp_speed['mean']:14.6f}"
    )
    print(
        f"{'|ω| std (rad / unit t)':<36} "
        f"{euler_speed['std']:14.6f} {slerp_speed['std']:14.6f}"
    )
    print(f"Wrote {metrics['body_axis_figure']}")
    print(f"Wrote {metrics['angular_velocity_figure']}")
