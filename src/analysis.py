"""
parametric-airfoil.analysis
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Automated airfoil aerodynamic analysis using AeroSandbox and NeuralFoil.
Runs angle-of-attack sweeps, Reynolds number studies, and multi-airfoil
comparisons, returning structured results for plotting and export.

The analysis pipeline:
    1. Define flight conditions (Re, Mach, AoA range).
    2. Evaluate aerodynamic coefficients via NeuralFoil (neural-net
       surrogate trained on XFoil data — fast and differentiable).
    3. Return results as an :class:`AirfoilResult` dataclass with
       built-in summary statistics and derived quantities.

Usage:
    >>> from src.analysis import analyze_airfoil, FlightCondition
    >>> cond = FlightCondition(reynolds=5e5, alpha_start=-5, alpha_end=15)
    >>> result = analyze_airfoil("naca2412", cond)
    >>> print(result.summary())
"""

import numpy as np
import aerosandbox as asb
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class FlightCondition:
    """Flight conditions for an airfoil analysis sweep.

    Defines the freestream environment and the angle-of-attack range
    to evaluate.

    Attributes:
        reynolds:    Reynolds number based on chord length.
        mach:        Freestream Mach number.
        alpha_start: Starting angle of attack (degrees).
        alpha_end:   Ending angle of attack (degrees), inclusive.
        alpha_step:  Angle of attack increment (degrees).
    """

    reynolds: float = 1e6
    mach: float = 0.0
    alpha_start: float = -5.0
    alpha_end: float = 15.0
    alpha_step: float = 1.0

    @property
    def alphas(self) -> np.ndarray:
        """Generate the full array of angles of attack."""
        return np.arange(
            self.alpha_start,
            self.alpha_end + self.alpha_step,
            self.alpha_step,
        )


@dataclass
class AirfoilResult:
    """Results from an airfoil angle-of-attack sweep.

    Stores the raw coefficient arrays alongside metadata about the
    airfoil and flight conditions. Provides derived quantities
    (L/D ratio) and a summary dictionary for tabular output.

    Attributes:
        alphas:       Array of angles of attack (degrees).
        Cl:           Lift coefficient at each alpha.
        Cd:           Drag coefficient at each alpha.
        Cm:           Pitching moment coefficient at each alpha.
        airfoil_name: Identifier string (e.g. ``"naca2412"``).
        reynolds:     Reynolds number used in the analysis.
        mach:         Mach number used in the analysis.
    """

    alphas: np.ndarray
    Cl: np.ndarray
    Cd: np.ndarray
    Cm: np.ndarray
    airfoil_name: str
    reynolds: float
    mach: float

    @property
    def Cl_Cd(self) -> np.ndarray:
        """Lift-to-drag ratio at each angle of attack.

        Returns zero where Cd is negligibly small to avoid division
        by zero.
        """
        return np.where(self.Cd > 1e-10, self.Cl / self.Cd, 0.0)

    @property
    def max_Cl_Cd(self) -> float:
        """Maximum lift-to-drag ratio across the sweep."""
        return float(np.max(self.Cl_Cd))

    @property
    def alpha_max_Cl_Cd(self) -> float:
        """Angle of attack at maximum L/D (degrees)."""
        return float(self.alphas[np.argmax(self.Cl_Cd)])

    def summary(self) -> dict:
        """Return a dictionary of key aerodynamic performance metrics.

        Returns:
            Dictionary with keys: ``airfoil``, ``Re``, ``Mach``,
            ``Cl_max``, ``alpha_Cl_max``, ``Cd_min``, ``L/D_max``,
            ``alpha_L/D_max``.
        """
        return {
            "airfoil": self.airfoil_name,
            "Re": self.reynolds,
            "Mach": self.mach,
            "Cl_max": float(np.max(self.Cl)),
            "alpha_Cl_max": float(self.alphas[np.argmax(self.Cl)]),
            "Cd_min": float(np.min(self.Cd)),
            "L/D_max": self.max_Cl_Cd,
            "alpha_L/D_max": self.alpha_max_Cl_Cd,
        }


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------


def analyze_airfoil(
    name: str = "naca2412",
    condition: FlightCondition | None = None,
) -> AirfoilResult:
    """Run an angle-of-attack sweep on a single airfoil.

    Uses AeroSandbox's NeuralFoil backend — a neural-network surrogate
    trained on XFoil data. Fast (~ms per evaluation), differentiable,
    and accurate for attached-flow conditions.

    Args:
        name:      NACA 4-digit code (e.g. ``"naca2412"``) or any airfoil
                   name recognised by AeroSandbox's database.
        condition: Flight conditions and AoA range. Uses defaults
                   (Re=10⁶, M=0, α=-5° to 15°) if ``None``.

    Returns:
        :class:`AirfoilResult` containing Cl, Cd, Cm arrays and metadata.

    Example:
        >>> result = analyze_airfoil("naca0012", FlightCondition(reynolds=5e5))
        >>> print(f"Max L/D: {result.max_Cl_Cd:.1f}")
    """
    if condition is None:
        condition = FlightCondition()

    airfoil = asb.Airfoil(name)
    alphas = condition.alphas

    Cls: list[float] = []
    Cds: list[float] = []
    Cms: list[float] = []

    for alpha in alphas:
        try:
            aero = airfoil.get_aero_from_neuralfoil(
                alpha=alpha,
                Re=condition.reynolds,
                mach=condition.mach,
            )
            Cls.append(aero["CL"])
            Cds.append(aero["CD"])
            Cms.append(aero["CM"])
        except Exception:
            Cls.append(np.nan)
            Cds.append(np.nan)
            Cms.append(np.nan)

    return AirfoilResult(
        alphas=alphas,
        Cl=np.array(Cls),
        Cd=np.array(Cds),
        Cm=np.array(Cms),
        airfoil_name=name,
        reynolds=condition.reynolds,
        mach=condition.mach,
    )


def compare_airfoils(
    names: list[str],
    condition: FlightCondition | None = None,
) -> list[AirfoilResult]:
    """Run the same analysis on multiple airfoils for comparison.

    Evaluates each airfoil under identical flight conditions, making
    the results directly comparable on overlay plots.

    Args:
        names:     List of airfoil identifiers.
        condition: Shared flight conditions for all airfoils.

    Returns:
        List of :class:`AirfoilResult` objects, one per airfoil.

    Example:
        >>> results = compare_airfoils(["naca0012", "naca2412", "naca4412"])
        >>> for r in results:
        ...     print(f"{r.airfoil_name}: L/D_max = {r.max_Cl_Cd:.1f}")
    """
    return [analyze_airfoil(name, condition) for name in names]
