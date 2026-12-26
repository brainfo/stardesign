"""Deterministic diagnosis of a scored candidate: what limits it, and what would help.

Findings carry machine-readable `suggests` tags that the reviser maps to proposals.
The LLM (if enabled) only *explains* these findings; it does not invent them.
"""
from __future__ import annotations

from .config import Physics
from .models import Finding, Module
from .pool import usable_modules

INTEGRITY_LOW = 0.85
CROSS_PAIRING_HIGH = 0.10
LINKER_PAIRED_HIGH = 0.30
# Self-complementarity. The lab-in-the-loop aptamer study (arXiv 2610.24806) removed palindromic / self-complementary
# sequences to avoid synthesis and sequencing dropout. The numeric cut-offs below are ours, not the paper's:
#  - palindrome >= 10 nt occurs in about 7% of random 77-mers (about 24% at 8 nt), so it marks an unusual sequence;
#  - homodimer ddG <= -10 kcal/mol sits between a real top design (-7.5) and a deliberate 12-nt double-EcoRI
#    palindrome control (-10.8); that control is the only calibration point.
PALINDROME_WARN_NT = 10
DIMER_DDG_WARN_KCAL = -10.0
WEAK_PRIOR_RATIO = 10.0  # module Kd this many times worse than the best same-exosite alternative


def diagnose(card: dict, first: Module, second: Module,
             registry: dict[str, Module], p: Physics) -> list[Finding]:
    f: list[Finding] = []
    d_lo, d_hi = p.exosite_distance_nm, max(p.exosite_distance_nm, p.exosite_distance_max_nm)
    n = card["linker_len"]

    # --- geometry -------------------------------------------------------------
    if card["contour_nm"] < d_lo:
        sev = min(1.0, (d_lo - card["contour_nm"]) / d_lo)
        f.append(Finding(code="SPAN_SHORT", severity=round(sev, 3),
                         detail=f"Fully extended tether ({card['contour_nm']:.1f} nm) is shorter than the nearest allowed "
                                f"exosite gap ({d_lo:.1f} nm), so both sites cannot be bridged.",
                         suggests=["lengthen_linker"]))
    elif n > 0 and card["rms_nm"] > 1.6 * d_hi:
        sev = min(1.0, (card["rms_nm"] / d_hi - 1.6) / 1.5)
        f.append(Finding(code="SPAN_LONG", severity=round(sev, 3),
                         detail=f"Tether RMS span ({card['rms_nm']:.1f} nm) far exceeds the farthest allowed gap "
                                f"({d_hi:.1f} nm); entropy lowers the effective concentration of the second module.",
                         suggests=["shorten_linker"]))

    # --- fold interference ----------------------------------------------------
    for tag, mod, key in (("first", first, "integrity_first"), ("second", second, "integrity_second")):
        integ = card[key]
        if integ < INTEGRITY_LOW:
            f.append(Finding(code=f"MODULE_DISRUPTED_{tag.upper()}", severity=round(1 - integ, 3),
                             detail=f"Context changes the pairing of {mod.id}'s core in "
                                    f"{card[f'disruption_{tag}']:.0%} of its core positions "
                                    f"(integrity {integ:.2f}).",
                             suggests=["swap_orientation", "change_linker_composition", "swap_module", "trim_module"]))
    if card["cross_pairing"] > CROSS_PAIRING_HIGH:
        f.append(Finding(code="CROSS_PAIRING", severity=round(min(1.0, card["cross_pairing"] * 3), 3),
                         detail=f"{card['cross_pairing']:.2f} base pairs per nt form directly between "
                                f"{first.id} and {second.id}: each module competes for the other's fold.",
                         suggests=["lengthen_linker", "swap_orientation", "swap_module", "trim_module"]))
    if card["linker_paired"] > LINKER_PAIRED_HIGH and n > 0:
        f.append(Finding(code="LINKER_STRUCTURED", severity=round(card["linker_paired"], 3),
                         detail=f"{card['linker_paired']:.0%} of the linker is base-paired "
                                f"(to modules: {card['linker_to_module']:.2f}); a structured linker is a poor tether.",
                         suggests=["change_linker_composition"]))
    if card["linker_g_tracts"] or card["junction_g_tracts"]:
        f.append(Finding(code="G4_REGISTER_RISK", severity=0.6,
                         detail=f"{card['linker_g_tracts']} G-run(s) in the linker and "
                                f"{card['junction_g_tracts']} straddling a junction can form alternative "
                                "G-quadruplex registers.",
                         suggests=["change_linker_composition"]))

    if card["palindrome_nt"] >= PALINDROME_WARN_NT or card["dimer_ddg_kcal"] <= DIMER_DDG_WARN_KCAL:
        f.append(Finding(code="SELF_COMPLEMENTARY",
                         severity=round(min(1.0, 0.4 + 0.05 * max(0, card["palindrome_nt"] - PALINDROME_WARN_NT)
                                            + 0.03 * max(0.0, -card["dimer_ddg_kcal"] + DIMER_DDG_WARN_KCAL)), 3),
                         detail=f"Longest palindrome {card['palindrome_nt']} nt; homodimer is {card['dimer_ddg_kcal']:.1f} kcal/mol "
                                "below two monomers. Self-complementary constructs dimerise and drop out of synthesis.",
                         suggests=["change_linker_composition", "swap_module"]))

    # --- module choice --------------------------------------------------------
    if card["exosite_coverage"] < 1.0:
        f.append(Finding(code="EXOSITE_UNCERTAIN" if card["exosite_coverage"] > 0 else "EXOSITE_MISMATCH",
                         severity=0.9 if card["exosite_coverage"] == 0 else 0.4,
                         detail=f"{first.id} is exosite {first.exosite}, {second.id} is exosite {second.exosite}; "
                                "a bridge needs one module for each exosite.",
                         suggests=["swap_module"]))
    for mod in (first, second):
        if mod.kd_nM is None:
            f.append(Finding(code="NO_PRIOR", severity=0.2,
                             detail=f"{mod.id} has no measured Kd in the pool; the default prior is used.",
                             suggests=[]))
        elif mod.exosite in ("I", "II"):
            alts = [m for m in usable_modules(registry, mod.exosite) if m.kd_nM is not None]
            if alts and mod.kd_nM > WEAK_PRIOR_RATIO * alts[0].kd_nM:
                f.append(Finding(code="WEAK_MODULE", severity=round(min(1.0, 0.3 + 0.1 * (mod.kd_nM / alts[0].kd_nM) ** 0.5), 3),
                                 detail=f"{mod.id} (pool Kd {mod.kd_nM:g} nM) is >{WEAK_PRIOR_RATIO:g}x weaker than "
                                        f"{alts[0].id} ({alts[0].kd_nM:g} nM) for exosite {mod.exosite}; "
                                        "pool Kds come from different assays, so treat as a hypothesis.",
                                 suggests=["swap_module"]))
    return sorted(f, key=lambda x: -x.severity)
