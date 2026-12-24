"""Round-trip conversion tests on Haar-uniform random rotations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from core.rotations import AxisAngle, EulerAngle, Quaternion

N_SAMPLES = 1000
SEED = 0
EULER_ORDER = "zyx"

RoundTrip = Callable[[Quaternion], Quaternion]


def orientation_error(start: Quaternion, end: Quaternion) -> float:
    """
    Geodesic angle between two orientations, in radians.

    Uses atan2 of the relative rotation so near-zero reconstruction
    errors are not limited by arccos around a unit quaternion dot product.
    """
    relative = start.to_matrix().T @ end.to_matrix()
    cos_angle = float(np.clip(0.5 * (np.trace(relative) - 1.0), -1.0, 1.0))
    skew = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=np.float64,
    )
    sin_angle = 0.5 * float(np.linalg.norm(skew))
    return float(np.arctan2(sin_angle, cos_angle))


def haar_quaternions(count: int = N_SAMPLES, seed: int = SEED) -> list[Quaternion]:
    """
    Sample Haar-uniform rotations as normalized Gaussian quaternions.

    Parameters
    ----------
    count :
        Number of rotations.
    seed :
        RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    samples: list[Quaternion] = []
    for _ in range(count):
        samples.append(Quaternion(rng.normal(size=4)))
    return samples


def _from_matrix_quaternion(rotation: Quaternion) -> Quaternion:
    return Quaternion.from_matrix(rotation.to_matrix())


def _from_matrix_euler(rotation: Quaternion) -> Quaternion:
    recovered = Quaternion.from_matrix(rotation.to_matrix())
    return recovered.to_euler(EULER_ORDER).to_quaternion()


def _from_matrix_axis_angle(rotation: Quaternion) -> Quaternion:
    recovered = Quaternion.from_matrix(rotation.to_matrix())
    return recovered.to_axis_angle().to_quaternion()


def _euler_quaternion_euler(rotation: Quaternion) -> Quaternion:
    euler = rotation.to_euler(EULER_ORDER)
    return EulerAngle.from_quaternion(euler.to_quaternion(), order=EULER_ORDER).to_quaternion()


def _quaternion_euler_quaternion(rotation: Quaternion) -> Quaternion:
    return rotation.to_euler(EULER_ORDER).to_quaternion()


def _axis_angle_quaternion_axis_angle(rotation: Quaternion) -> Quaternion:
    axis_angle = rotation.to_axis_angle()
    return AxisAngle.from_quaternion(axis_angle.to_quaternion()).to_quaternion()


def _quaternion_axis_angle_quaternion(rotation: Quaternion) -> Quaternion:
    return rotation.to_axis_angle().to_quaternion()


def _euler_axis_angle_euler(rotation: Quaternion) -> Quaternion:
    euler = rotation.to_euler(EULER_ORDER)
    return EulerAngle.from_axis_angle(euler.to_axis_angle(), order=EULER_ORDER).to_quaternion()


def _axis_angle_euler_axis_angle(rotation: Quaternion) -> Quaternion:
    axis_angle = rotation.to_axis_angle()
    return AxisAngle.from_euler(axis_angle.to_euler(EULER_ORDER)).to_quaternion()


ROUND_TRIPS: tuple[tuple[str, RoundTrip], ...] = (
    ("matrix -> quaternion -> matrix", _from_matrix_quaternion),
    ("matrix -> Euler ZYX -> matrix", _from_matrix_euler),
    ("matrix -> axis-angle -> matrix", _from_matrix_axis_angle),
    ("Euler ZYX -> quaternion -> Euler ZYX", _euler_quaternion_euler),
    ("quaternion -> Euler ZYX -> quaternion", _quaternion_euler_quaternion),
    ("axis-angle -> quaternion -> axis-angle", _axis_angle_quaternion_axis_angle),
    ("quaternion -> axis-angle -> quaternion", _quaternion_axis_angle_quaternion),
    ("Euler ZYX -> axis-angle -> Euler ZYX", _euler_axis_angle_euler),
    ("axis-angle -> Euler ZYX -> axis-angle", _axis_angle_euler_axis_angle),
)


def max_round_trip_errors(
    samples: list[Quaternion] | None = None,
    count: int = N_SAMPLES,
    seed: int = SEED,
) -> dict[str, float]:
    """
    Maximum geodesic reconstruction error for each conversion hop.

    Parameters
    ----------
    samples :
        Optional pre-sampled rotations. Drawn with Haar sampling if omitted.
    count, seed :
        Used only when samples is omitted.

    Returns
    -------
    dict of str to float
        Maximum error in radians, keyed by conversion name.
    """
    if samples is None:
        samples = haar_quaternions(count=count, seed=seed)
    errors = {name: 0.0 for name, _ in ROUND_TRIPS}
    for rotation in samples:
        for name, convert in ROUND_TRIPS:
            recovered = convert(rotation)
            error = orientation_error(rotation, recovered)
            if error > errors[name]:
                errors[name] = error
    return errors


def print_round_trip_report(errors: dict[str, float], count: int, seed: int) -> None:
    """
    Print maximum round-trip errors.

    Parameters
    ----------
    errors :
        Mapping from conversion name to maximum geodesic error in radians.
    count, seed :
        Sample count and RNG seed used for the test.
    """
    print(f"Round-trip conversion tests ({count} Haar-uniform rotations, seed={seed})")
    print(f"{'conversion':<42} {'max error (rad)':>16}")
    print("-" * 60)
    for name, _ in ROUND_TRIPS:
        print(f"{name:<42} {errors[name]:16.6e}")
    overall = max(errors.values()) if errors else 0.0
    print("-" * 60)
    print(f"{'overall maximum':<42} {overall:16.6e}")
