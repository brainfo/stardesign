"""Fold-prediction tools: ViennaRNA ensemble (DNA parameters) and G4Hunter.

ViennaRNA models Watson-Crick folding only. It cannot predict a G-quadruplex, so
an isolated TBA15 is "unfolded" to it. We therefore track how construct context
changes the pairing state of each module's core (G-tracts + structured positions)
instead of asking whether Vienna reproduces the quadruplex.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import RNA

RNA.params_load_DNA_Mathews2004()  # same energy set the pool's precomputed folds used


@dataclass(frozen=True)
class FoldResult:
    structure: str
    mfe: float
    ensemble_fe: float
    bpp: np.ndarray  # symmetric (n, n) base-pair probabilities
    p_paired: np.ndarray  # (n,) probability each position is paired
    ensemble_defect: float  # mean fraction of nt whose pairing differs from the MFE structure (0 = well defined)


@lru_cache(maxsize=8192)
def fold_ensemble(seq: str, temperature_C: float = 37.0, salt_M: float = 0.15) -> FoldResult:
    md = RNA.md()
    md.temperature = temperature_C
    md.salt = salt_M
    fc = RNA.fold_compound(seq, md)
    structure, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, gfe = fc.pf()
    upper = np.array(fc.bpp(), dtype=float)[1:, 1:]
    bpp = upper + upper.T
    bpp.setflags(write=False)
    p = bpp.sum(axis=1)
    p.setflags(write=False)
    return FoldResult(structure, float(mfe), float(gfe), bpp, p, float(fc.ensemble_defect(structure)))


@lru_cache(maxsize=8192)
def homodimer_ddg(seq: str, temperature_C: float = 37.0, salt_M: float = 0.15) -> float:
    """MFE of the seq&seq homodimer minus twice the monomer MFE (kcal/mol). Very negative = self-dimerises."""
    md = RNA.md()
    md.temperature = temperature_C
    md.salt = salt_M
    _, dimer = RNA.fold_compound(seq + "&" + seq, md).mfe_dimer()
    return float(dimer - 2 * fold_ensemble(seq, temperature_C, salt_M).mfe)


_COMP = str.maketrans("ACGT", "TGCA")


def longest_palindrome(seq: str) -> int:
    """Longest contiguous reverse-complement palindrome (even length, e.g. GAATTC = 6)."""
    best = 0
    for c in range(1, len(seq)):
        k = 0
        while c - 1 - k >= 0 and c + k < len(seq) and seq[c - 1 - k] == seq[c + k].translate(_COMP):
            k += 1
        best = max(best, 2 * k)
    return best


def g_tracts(seq: str, min_len: int = 2) -> list[tuple[int, int]]:
    """0-based half-open spans of G runs of at least `min_len`."""
    return [(m.start(), m.end()) for m in re.finditer(rf"G{{{min_len},}}", seq)]


def g4hunter_max(seq: str, window: int = 25) -> float:
    """Signed G4Hunter score, maximised over windows (whole sequence if shorter).

    Reproduces the pool's `g4hunter_max` column (e.g. TBA15 -> 1.1333).
    """
    score = np.zeros(len(seq))
    for m in re.finditer(r"G+|C+", seq):
        k = min(m.end() - m.start(), 4)
        score[m.start():m.end()] = k if seq[m.start()] == "G" else -k
    if len(seq) <= window:
        return float(score.mean())
    csum = np.concatenate([[0.0], np.cumsum(score)])
    return float(((csum[window:] - csum[:-window]) / window).max())


def module_core_mask(seq: str, p_iso: np.ndarray, paired_cut: float = 0.5) -> np.ndarray:
    """Positions a module needs: its G-tract guanines and positions it pairs in isolation."""
    core = p_iso >= paired_cut
    for a, b in g_tracts(seq):
        core[a:b] = True
    return core


def interference(construct: FoldResult, spans: dict[str, tuple[int, int]],
                 first: FoldResult, second: FoldResult,
                 first_seq: str, second_seq: str) -> dict:
    """How the construct context changes each module's core pairing state.

    disruption_m = mean |P_paired(context) - P_paired(isolated)| over the module core.
    """
    out: dict = {}
    for tag, iso, seq in (("first", first, first_seq), ("second", second, second_seq)):
        a, b = spans[tag]
        core = module_core_mask(seq, iso.p_paired)
        delta = np.abs(construct.p_paired[a:b] - iso.p_paired)
        out[f"disruption_{tag}"] = float(delta[core].mean()) if core.any() else 0.0
        out[f"core_nt_{tag}"] = int(core.sum())
    (a1, b1), (a2, b2) = spans["first"], spans["second"]
    la, lb = b1 - a1, b2 - a2
    out["cross_pairing"] = float(construct.bpp[a1:b1, a2:b2].sum() / max(1, min(la, lb)))
    l0, l1 = spans["linker"]
    if l1 > l0:
        out["linker_paired"] = float(construct.p_paired[l0:l1].mean())
        mod_cols = np.r_[a1:b1, a2:b2]
        out["linker_to_module"] = float(construct.bpp[l0:l1][:, mod_cols].sum() / (l1 - l0))
    else:
        out["linker_paired"] = out["linker_to_module"] = 0.0
    return out


def g4_junction_report(construct_seq: str, spans: dict[str, tuple[int, int]]) -> dict:
    """G-tracts that sit in the linker or straddle a region boundary (alternative registers)."""
    bounds = [spans["first"][1], spans["linker"][1]]
    in_linker, crossing = 0, 0
    l0, l1 = spans["linker"]
    for a, b in g_tracts(construct_seq):
        if any(a < x < b for x in bounds):
            crossing += 1
        elif a >= l0 and b <= l1 and l1 > l0:
            in_linker += 1
    return {"linker_g_tracts": in_linker, "junction_g_tracts": crossing}


def mean_log10(x: float) -> float:
    return math.log10(x) if x > 0 else float("-inf")
