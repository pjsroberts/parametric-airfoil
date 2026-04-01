"""
parametric-airfoil CLI
~~~~~~~~~~~~~~~~~~~~~~

Command-line interface for automated airfoil aerodynamic analysis.
Supports single-airfoil sweeps, multi-airfoil comparisons, and
Reynolds number sensitivity studies.

Usage:
    # Single airfoil analysis
    PYTHONPATH=. python analyze.py --airfoil naca2412 --re 500000 --aoa -5:15:1

    # Compare multiple airfoils
    PYTHONPATH=. python analyze.py --compare naca0012 naca2412 naca4412 --re 1e6

    # Reynolds number sweep
    PYTHONPATH=. python analyze.py --airfoil naca2412 --re-sweep 1e5 5e5 1e6 5e6

Output:
    results/polar.png          — single airfoil four-panel plot
    results/polar_data.csv     — raw coefficient data
    results/comparison.png     — multi-airfoil overlay
    results/reynolds_sweep.png — Re sensitivity study
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from src.analysis import analyze_airfoil, compare_airfoils, FlightCondition
from src.plots import plot_polar, plot_reynolds_sweep


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


def parse_aoa(aoa_str: str) -> tuple[float, float, float]:
    """Parse an angle-of-attack range string.

    Args:
        aoa_str: Colon-separated ``"start:end:step"`` string
                 (e.g. ``"-5:15:1"``).

    Returns:
        Tuple of (start, end, step) as floats.
    """
    parts = aoa_str.split(":")
    return float(parts[0]), float(parts[1]), float(parts[2])


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------


def run_reynolds_sweep(args, outdir: Path) -> None:
    """Execute a Reynolds number sweep on a single airfoil."""
    print(f"Reynolds sweep for {args.airfoil}: {args.re_sweep}")
    plot_reynolds_sweep(
        args.airfoil,
        args.re_sweep,
        output=str(outdir / "reynolds_sweep.png"),
    )


def run_comparison(args, outdir: Path, condition: FlightCondition) -> None:
    """Compare multiple airfoils under identical conditions."""
    print(f"Comparing: {args.compare} at Re={args.re:.0e}")
    results = compare_airfoils(args.compare, condition)
    plot_polar(results, output=str(outdir / "comparison.png"))

    # Print summary table
    header = f"{'Airfoil':<12} {'Cl_max':>8} {'Cd_min':>8} {'L/D_max':>8} {'α(L/D)':>8}"
    print(f"\n{header}")
    print("-" * len(header))

    for r in results:
        s = r.summary()
        print(
            f"{s['airfoil']:<12} "
            f"{s['Cl_max']:>8.3f} "
            f"{s['Cd_min']:>8.5f} "
            f"{s['L/D_max']:>8.1f} "
            f"{s['alpha_L/D_max']:>8.1f}°"
        )


def run_single(args, outdir: Path, condition: FlightCondition) -> None:
    """Analyze a single airfoil and export results."""
    print(f"Analyzing {args.airfoil} at Re={args.re:.0e}, M={args.mach}")

    result = analyze_airfoil(args.airfoil, condition)
    plot_polar(result, output=str(outdir / "polar.png"))

    # Print key metrics
    s = result.summary()
    print(f"\nResults for {s['airfoil']}:")
    print(f"  Cl_max  = {s['Cl_max']:.3f} at α = {s['alpha_Cl_max']:.1f}°")
    print(f"  Cd_min  = {s['Cd_min']:.5f}")
    print(f"  L/D_max = {s['L/D_max']:.1f} at α = {s['alpha_L/D_max']:.1f}°")

    # Export raw data to CSV
    df = pd.DataFrame(
        {
            "alpha": np.ravel(result.alphas),
            "Cl": np.ravel(result.Cl),
            "Cd": np.ravel(result.Cd),
            "Cm": np.ravel(result.Cm),
            "Cl_Cd": np.ravel(result.Cl_Cd),
        }
    )

    csv_path = outdir / "polar_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Data saved: {csv_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse arguments and dispatch to the appropriate run mode."""
    parser = argparse.ArgumentParser(
        description="Parametric airfoil aerodynamic analysis",
        epilog="Example: PYTHONPATH=. python analyze.py --compare naca0012 naca2412 --re 1e6",
    )

    parser.add_argument(
        "--airfoil",
        type=str,
        default="naca2412",
        help="Airfoil name (default: naca2412)",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Compare multiple airfoils (e.g. --compare naca0012 naca2412 naca4412)",
    )
    parser.add_argument(
        "--re",
        type=float,
        default=1e6,
        help="Reynolds number (default: 1e6)",
    )
    parser.add_argument(
        "--mach",
        type=float,
        default=0.0,
        help="Mach number (default: 0.0)",
    )
    parser.add_argument(
        "--aoa",
        type=str,
        default="-5:15:1",
        help="Angle of attack range as start:end:step (default: -5:15:1)",
    )
    parser.add_argument(
        "--re-sweep",
        nargs="+",
        type=float,
        help="Reynolds numbers to sweep (e.g. --re-sweep 1e5 5e5 1e6)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory (default: results)",
    )

    args = parser.parse_args()

    # Setup
    outdir = Path(args.output)
    outdir.mkdir(exist_ok=True)

    alpha_start, alpha_end, alpha_step = parse_aoa(args.aoa)
    condition = FlightCondition(
        reynolds=args.re,
        mach=args.mach,
        alpha_start=alpha_start,
        alpha_end=alpha_end,
        alpha_step=alpha_step,
    )

    # Dispatch
    if args.re_sweep:
        run_reynolds_sweep(args, outdir)
    elif args.compare:
        run_comparison(args, outdir, condition)
    else:
        run_single(args, outdir, condition)

    print("\nDone.")


if __name__ == "__main__":
    main()
