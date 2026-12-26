"""Linker geometry: ideal Gaussian-chain effective molarity for a two-site bridge.

This is a *ranking index*. Real effective molarities are far lower than the ideal
chain value (orientation, sterics, strain), so absolute Kd values from this model
are not meaningful; relative comparisons across linker lengths are.
"""
from __future__ import annotations

import math

from .config import Physics

NM3_TO_MOLAR = 1.66054  # 1 molecule / nm^3 expressed in mol/L
N_DISTANCE_POINTS = 11


def distance_grid(p: Physics) -> list[float]:
    """Bridging distances (nm) averaged over: the allowed exosite-gap range, uniformly weighted."""
    lo, hi = p.exosite_distance_nm, max(p.exosite_distance_nm, p.exosite_distance_max_nm)
    if hi <= lo:
        return [lo]
    return [lo + (hi - lo) * k / (N_DISTANCE_POINTS - 1) for k in range(N_DISTANCE_POINTS)]


def _density(r2: float, d: float) -> float:
    """Probability density (nm^-3) of a Gaussian chain with <r^2> = r2 ending at distance d."""
    return (3.0 / (2.0 * math.pi * r2)) ** 1.5 * math.exp(-3.0 * d * d / (2.0 * r2))


def chain_geometry(n_linker_nt: int, p: Physics) -> dict:
    """Contour length, RMS end-to-end distance and ideal-chain effective molarity (M),
    averaged over the allowed exosite-gap range."""
    n_eff = n_linker_nt + p.junction_slack_nt
    contour = n_eff * p.rise_nm_per_nt
    r2 = contour * p.kuhn_nm  # <r^2> of a Gaussian chain with Kuhn length b: L*b
    if r2 <= 0:
        return {"contour_nm": 0.0, "rms_nm": 0.0, "c_eff_M": 0.0}
    grid = distance_grid(p)
    density = sum(_density(r2, d) for d in grid) / len(grid)
    return {"contour_nm": contour, "rms_nm": math.sqrt(r2),
            "c_eff_M": density * NM3_TO_MOLAR * p.orientation_efficiency}


def optimal_linker_nt_at(distance_nm: float, p: Physics) -> float:
    """Length maximising the ideal-chain effective molarity at ONE distance: <r^2> = d^2 -> L = d^2 / b."""
    return distance_nm ** 2 / p.kuhn_nm / p.rise_nm_per_nt - p.junction_slack_nt


def optimal_linker_nt(p: Physics) -> int:
    """Length maximising the range-averaged effective molarity (numeric)."""
    return max(range(p.min_linker_nt, p.max_linker_nt + 1), key=lambda n: chain_geometry(n, p)["c_eff_M"])
