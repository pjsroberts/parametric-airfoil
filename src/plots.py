import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from pathlib import Path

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

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def plot_polar(results, output: str | None = None) -> plt.Figure:
    if not isinstance(results, list):
        results = [results]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    (ax_cl, ax_cd), (ax_ld, ax_polar) = axes
    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        label = f"{r.airfoil_name} (Re={r.reynolds:.0e})"
        ax_cl.plot(r.alphas, r.Cl, "-o", color=color, markersize=3, label=label)
        ax_cd.plot(r.alphas, r.Cd, "-o", color=color, markersize=3, label=label)
        ax_ld.plot(r.alphas, r.Cl_Cd, "-o", color=color, markersize=3, label=label)
        ax_polar.plot(r.Cd, r.Cl, "-o", color=color, markersize=3, label=label)
        idx = np.argmax(r.Cl_Cd)
        ax_ld.plot(r.alphas[idx], r.Cl_Cd[idx], "*", color=color, markersize=12)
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
    if output:
        fig.savefig(output)
        print(f"  Saved: {output}")
    return fig


def plot_reynolds_sweep(
    name: str,
    reynolds_list: list[float],
    alphas: np.ndarray | None = None,
    output: str | None = None,
) -> plt.Figure:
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
