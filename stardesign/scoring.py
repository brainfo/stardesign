"""Assemble a candidate's sequence and score it with the fold + geometry tools."""
from __future__ import annotations

import math

from .avidity import chain_geometry
from .config import Physics
from .folding import fold_ensemble, g4_junction_report, g4hunter_max, homodimer_ddg, interference, longest_palindrome
from .models import Candidate, Module


def assemble_sequence(cand: Candidate, registry: dict[str, Module]) -> tuple[str, dict[str, tuple[int, int]]]:
    a, b = registry[cand.first_id].seq, registry[cand.second_id].seq
    n1, nl = len(a), len(cand.linker)
    spans = {"first": (0, n1), "linker": (n1, n1 + nl), "second": (n1 + nl, n1 + nl + len(b))}
    return a + cand.linker + b, spans


def exosite_coverage(first: Module, second: Module) -> float:
    pair = {first.exosite, second.exosite}
    if pair == {"I", "II"}:
        return 1.0
    if len(pair) == 2 and "unknown" in pair:
        return 0.5  # one module has an agent-hypothesised exosite
    return 0.0


def score_candidate(cand: Candidate, registry: dict[str, Module], p: Physics) -> dict:
    first, second = registry[cand.first_id], registry[cand.second_id]
    seq, spans = assemble_sequence(cand, registry)
    ctx = fold_ensemble(seq, p.temperature_C, p.salt_M)
    f1 = fold_ensemble(first.seq, p.temperature_C, p.salt_M)
    f2 = fold_ensemble(second.seq, p.temperature_C, p.salt_M)
    intf = interference(ctx, spans, f1, f2, first.seq, second.seq)

    integ1 = min(1.0, max(p.integrity_floor, 1.0 - intf["disruption_first"]))
    integ2 = min(1.0, max(p.integrity_floor, 1.0 - intf["disruption_second"]))
    geom = chain_geometry(len(cand.linker), p)
    flex = 1.0 - intf["linker_paired"]  # a paired linker is not a free tether
    cov = exosite_coverage(first, second)

    kd1 = (first.kd_nM or p.default_kd_nM) / integ1
    kd2 = (second.kd_nM or p.default_kd_nM) / integ2
    kd_strong, kd_weak = min(kd1, kd2), max(kd1, kd2)
    c_eff_nM = geom["c_eff_M"] * 1e9 * flex * cov
    kd_bi = kd_strong / (1.0 + c_eff_nM / kd_weak)
    pkd_ideal = 9.0 - math.log10(kd_bi)
    len_pen = p.length_penalty_per_nt * len(seq)
    score = pkd_ideal - len_pen

    # score range: every module Kd at either end of its plausible range (never narrower than the noise floor)
    def kd_ends(m: Module, integ: float) -> tuple[float, float]:
        lo, hi = m.kd_range_nM() or (p.default_kd_nM, p.default_kd_nM)
        pad = 10 ** (p.kd_noise_floor_log10 / 2)
        mid = math.sqrt(lo * hi)
        return min(lo, mid / pad) / integ, max(hi, mid * pad) / integ

    ends1, ends2 = kd_ends(first, integ1), kd_ends(second, integ2)
    pk = []
    for a in ends1:
        for b in ends2:
            strong, weak = min(a, b), max(a, b)
            pk.append(9.0 - math.log10(strong / (1.0 + c_eff_nM / weak)))
    score_lo, score_hi = min(pk) - len_pen, max(pk) - len_pen

    return {
        "key": cand.key,
        "seq": seq,
        "length": len(seq),
        "linker_len": len(cand.linker),
        "spans": spans,
        "score": round(score, 4),
        "score_lo": round(score_lo, 4),
        "score_hi": round(score_hi, 4),
        "pkd_ideal": round(pkd_ideal, 4),
        "gain_log10": round(math.log10(kd_strong / kd_bi), 4),
        "kd_first_eff_nM": round(kd1, 4),
        "kd_second_eff_nM": round(kd2, 4),
        "integrity_first": round(integ1, 4),
        "integrity_second": round(integ2, 4),
        "exosite_coverage": cov,
        "c_eff_M": geom["c_eff_M"],
        "contour_nm": round(geom["contour_nm"], 3),
        "rms_nm": round(geom["rms_nm"], 3),
        "mfe": round(ctx.mfe, 3),
        "structure": ctx.structure,
        "g4hunter_construct": round(g4hunter_max(seq), 3),
        "ensemble_defect": round(ctx.ensemble_defect, 4),
        "palindrome_nt": longest_palindrome(seq),
        "dimer_ddg_kcal": round(homodimer_ddg(seq, p.temperature_C, p.salt_M), 2),
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in intf.items()},
        **g4_junction_report(seq, spans),
        "prior_missing": [m.id for m in (first, second) if m.kd_nM is None],
    }
