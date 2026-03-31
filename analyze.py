import argparse
import json
import numpy as np
from pathlib import Path
from src.analysis import analyze_airfoil, compare_airfoils, FlightCondition
from src.plots import plot_polar, plot_reynolds_sweep


def parse_aoa(aoa_str: str) -> tuple[float, float, float]:
    parts = aoa_str.split(":")
    return float(parts[0]), float(parts[1]), float(parts[2])


def main():
    parser = argparse.ArgumentParser(description="Parametric airfoil analysis")
    parser.add_argument("--airfoil", type=str, default="naca2412", help="Airfoil name")
    parser.add_argument("--compare", nargs="+", help="Compare multiple airfoils")
    parser.add_argument("--re", type=float, default=1e6, help="Reynolds number")
    parser.add_argument("--mach", type=float, default=0.0, help="Mach number")
    parser.add_argument(
        "--aoa", type=str, default="-5:15:1", help="AoA range as start:end:step"
    )
    parser.add_argument(
        "--re-sweep", nargs="+", type=float, help="Reynolds number sweep"
    )
    parser.add_argument(
        "--output", type=str, default="results", help="Output directory"
    )
    args = parser.parse_args()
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
    if args.re_sweep:
        print(f"Reynolds sweep for {args.airfoil}: {args.re_sweep}")
        plot_reynolds_sweep(
            args.airfoil, args.re_sweep, output=str(outdir / "reynolds_sweep.png")
        )
    elif args.compare:
        print(f"Comparing: {args.compare} at Re={args.re:.0e}")
        results = compare_airfoils(args.compare, condition)
        plot_polar(results, output=str(outdir / "comparison.png"))
        print(
            f"\n{'Airfoil':<12} {'Cl_max':>8} {'Cd_min':>8} {'L/D_max':>8} {'α(L/D)':>8}"
        )
        print("-" * 48)
        for r in results:
            s = r.summary()
            print(
                f"{s['airfoil']:<12} {s['Cl_max']:>8.3f} {s['Cd_min']:>8.5f} "
                f"{s['L/D_max']:>8.1f} {s['alpha_L/D_max']:>8.1f}°"
            )
    else:
        print(f"Analyzing {args.airfoil} at Re={args.re:.0e}, M={args.mach}")
        result = analyze_airfoil(args.airfoil, condition)
        plot_polar(result, output=str(outdir / "polar.png"))
        s = result.summary()
        print(f"\nResults for {s['airfoil']}:")
        print(f"  Cl_max  = {s['Cl_max']:.3f} at α = {s['alpha_Cl_max']:.1f}°")
        print(f"  Cd_min  = {s['Cd_min']:.5f}")
        print(f"  L/D_max = {s['L/D_max']:.1f} at α = {s['alpha_L/D_max']:.1f}°")
        import pandas as pd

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
    print("\nDone.")


if __name__ == "__main__":
    main()
