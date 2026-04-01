"""
parametric-airfoil.plots
~~~~~~~~~~~~~~~~~~~~~~~~

Publication-quality aerodynamic analysis plots. Generates four-panel
polar plots, multi-airfoil comparisons, and Reynolds number sweep
studies from :class:`~src.analysis.AirfoilResult` data.

All plots use a consistent visual style suitable for technical
reports, trade studies, and client deliverables.

Usage:
    >>> from src.analysis import analyze_airfoil, compare_airfoils
    >>> from src.plots import plot_polar
    >>>
    >>> results = compare_airfoils(["naca0012", "naca2412"])
    >>> plot_polar(results, output="comparison.png")
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Global style configuration
# ---------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "lines.linewidth": 1.5,
        "savefig.bbox": "tight",
    }
)

# Colour palette — accessible, visually distinct, print-safe
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


# ---------------------------------------------------------------------------
# Four-panel polar plot
# ---------------------------------------------------------------------------


def plot_polar(
    results,
    output: str | None = None,
) -> plt.Figure:
    """Generate a four-panel aerodynamic polar plot.

    Panels:
        - **Top-left:**     Cl vs α (lift curve)
        - **Top-right:**    Cd vs α (drag curve)
        - **Bottom-left:**  Cl/Cd vs α (efficiency curve, max L/D starred)
        - **Bottom-right:** Cl vs Cd (drag polar)

    Accepts a single :class:`~src.analysis.AirfoilResult` or a list
    for side-by-side comparison.

    Args:
        results: A single :class:`AirfoilResult` or a list of them.
        output:  File path to save the figure. If ``None``, the figure
                 is returned without saving.

    Returns:
        The generated :class:`matplotlib.figure.Figure`.

    Example:
        >>> results = compare_airfoils(["naca0012", "naca2412"])
        >>> fig = plot_polar(results, output="comparison.png")
    """
    if not isinstance(results, list):
        results = [results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    (ax_cl, ax_cd), (ax_ld, ax_polar) = axes

    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        label = f"{r.airfoil_name} (Re={r.reynolds:.0e})"

        # Lift curve
        ax_cl.plot(
            r.alphas,
            r.Cl,
            "-o",
            color=color,
            markersize=3,
            label=label,
        )

        # Drag curve
        ax_cd.plot(
            r.alphas,
            r.Cd,
            "-o",
            color=color,
            markersize=3,
            label=label,
        )

        # Efficiency curve with max L/D marker
        ax_ld.plot(
            r.alphas,
            r.Cl_Cd,
            "-o",
            color=color,
            markersize=3,
            label=label,
        )
        idx = np.argmax(r.Cl_Cd)
        ax_ld.plot(
            r.alphas[idx],
            r.Cl_Cd[idx],
            "*",
            color=color,
            markersize=12,
        )

        # Drag polar
        ax_polar.plot(
            r.Cd,
            r.Cl,
            "-o",
            color=color,
            markersize=3,
            label=label,
        )

    # --- Axis labels and formatting ---

    ax_cl.set_xlabel("α (°)")
    ax_cl.set_ylabel("Cl")
    ax_cl.set_title("Lift Coefficient")
    ax_cl.legend(fontsize=9, framealpha=0.9)
    ax_cl.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)

    ax_cd.set_xlabel("α (°)")
    ax_cd.set_ylabel("Cd")
    ax_cd.set_title("Drag Coefficient")

    ax_ld.set_xlabel("α (°)")
    ax_ld.set_ylabel("Cl / Cd")
    ax_ld.set_title("Lift-to-Drag Ratio")

    ax_polar.set_xlabel("Cd")
    ax_polar.set_ylabel("Cl")
    ax_polar.set_title("Drag Polar")

    fig.suptitle("Aerodynamic Analysis", fontsize=16, y=1.01)
    fig.tight_layout()

    _save(fig, output)
    return fig


# ---------------------------------------------------------------------------
# Reynolds number sweep
# ---------------------------------------------------------------------------


def plot_reynolds_sweep(
    name: str,
    reynolds_list: list[float],
    alphas: np.ndarray | None = None,
    output: str | None = None,
) -> plt.Figure:
    """Plot the effect of Reynolds number on a single airfoil.

    Runs :func:`~src.analysis.analyze_airfoil` at each Reynolds number
    and overlays the results on a four-panel polar plot.

    Args:
        name:          Airfoil identifier (e.g. ``"naca2412"``).
        reynolds_list: List of Reynolds numbers to sweep.
        alphas:        Custom AoA array. If ``None``, uses the default
                       range from :class:`FlightCondition`.
        output:        File path to save the figure.

    Returns:
        The generated :class:`matplotlib.figure.Figure`.

    Example:
        >>> plot_reynolds_sweep("naca2412", [1e5, 5e5, 1e6, 5e6],
        ...                    output="re_sweep.png")
    """
    from .analysis import analyze_airfoil, FlightCondition

    results = []
    for re in reynolds_list:
        cond = FlightCondition(reynolds=re)
        if alphas is not None:
            cond.alpha_start = alphas[0]
            cond.alpha_end = alphas[-1]
            cond.alpha_step = alphas[1] - alphas[0]
        results.append(analyze_airfoil(name, cond))

    return plot_polar(results, output=output)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, output: str | None) -> None:
    """Save a figure to disk if an output path is provided.

    Creates parent directories automatically.

    Args:
        fig:    The figure to save.
        output: Destination file path, or ``None`` to skip saving.
    """
    if output is None:
        return

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"  Saved: {path}")
