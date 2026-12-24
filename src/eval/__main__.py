"""Run conversion round-trips and the Euler-lerp / slerp comparison."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.conversions import (
    N_SAMPLES,
    SEED,
    haar_quaternions,
    max_round_trip_errors,
    print_round_trip_report,
)
from eval.interpolation import print_interpolation_report, run_interpolation_comparison


def main() -> None:
    """Run the evaluation suite and print the reports."""
    samples = haar_quaternions(count=N_SAMPLES, seed=SEED)
    errors = max_round_trip_errors(samples=samples)
    print_round_trip_report(errors, count=N_SAMPLES, seed=SEED)
    metrics = run_interpolation_comparison()
    print_interpolation_report(metrics)


if __name__ == "__main__":
    main()
