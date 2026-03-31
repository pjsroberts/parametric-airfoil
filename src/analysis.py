import numpy as np
import aerosandbox as asb
import aerosandbox.numpy as np_asb
from dataclasses import dataclass


@dataclass
class FlightCondition:
    reynolds: float = 1e6
    mach: float = 0.0
    alpha_start: float = -5.0
    alpha_end: float = 15.0
    alpha_step: float = 1.0

    @property
    def alphas(self) -> np.ndarray:
        return np.arange(
            self.alpha_start, self.alpha_end + self.alpha_step, self.alpha_step
        )


@dataclass
class AirfoilResult:
    alphas: np.ndarray
    Cl: np.ndarray
    Cd: np.ndarray
    Cm: np.ndarray
    airfoil_name: str
    reynolds: float
    mach: float

    @property
    def Cl_Cd(self) -> np.ndarray:
        return np.where(self.Cd > 1e-10, self.Cl / self.Cd, 0.0)

    @property
    def max_Cl_Cd(self) -> float:
        return float(np.max(self.Cl_Cd))

    @property
    def alpha_max_Cl_Cd(self) -> float:
        return float(self.alphas[np.argmax(self.Cl_Cd)])

    def summary(self) -> dict:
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


def analyze_airfoil(
    name: str = "naca2412", condition: FlightCondition | None = None
) -> AirfoilResult:
    if condition is None:
        condition = FlightCondition()

    airfoil = asb.Airfoil(name)
    alphas = condition.alphas

    Cls = []
    Cds = []
    Cms = []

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
    names: list[str], condition: FlightCondition | None = None
) -> list[AirfoilResult]:
    return [analyze_airfoil(name, condition) for name in names]
