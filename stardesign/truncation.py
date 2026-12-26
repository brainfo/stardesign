"""Empirical cost of trimming a module, learned from truncation series in the pool.

When one measured module is a contiguous piece of another (e.g. 60-18[29] -> 60-18[27]),
the Kd ratio is direct evidence of what the removed nucleotides were worth. The trim
action uses the median cost per removed nucleotide as its prior instead of a guess.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .folding import g_tracts
from .models import Module

MAX_EVIDENCE_TRIM_NT = 4  # only small trims inform the cost of a small trim
FALLBACK_COST_LOG10_PER_NT = 0.3  # used only when the pool holds no usable truncation pair
TRIM_STEPS = ((1, 1), (2, 2), (0, 2), (2, 0))  # (5' nt, 3' nt) removed


@dataclass(frozen=True)
class TruncationEvidence:
    pairs: list[dict]
    cost_log10_per_nt: float  # median over pairs; Kd rises by 10**(cost*nt)
    low: float
    high: float
    n: int


def truncation_pairs(registry: dict[str, Module]) -> list[dict]:
    # measured modules only: agent-proposed trims carry Kds derived from this very estimate
    mods = [m for m in registry.values() if m.usable and m.role == "monomer" and m.kd_nM and m.source != "agent"]
    out = []
    for parent in mods:
        for child in mods:
            if child.id == parent.id or len(child.seq) >= len(parent.seq):
                continue
            i = parent.seq.find(child.seq)
            if i < 0:
                continue
            k5, k3 = i, len(parent.seq) - i - len(child.seq)
            out.append({"parent": parent.id, "child": child.id, "trim_5": k5, "trim_3": k3,
                        "parent_kd_nM": parent.kd_nM, "child_kd_nM": child.kd_nM,
                        "log10_ratio": round(math.log10(child.kd_nM / parent.kd_nM), 3)})
    return out


def learn_trim_cost(registry: dict[str, Module]) -> TruncationEvidence:
    pairs = truncation_pairs(registry)
    use = [p for p in pairs if 0 < p["trim_5"] + p["trim_3"] <= MAX_EVIDENCE_TRIM_NT]
    costs = [max(0.0, p["log10_ratio"]) / (p["trim_5"] + p["trim_3"]) for p in use]
    if not costs:
        c = FALLBACK_COST_LOG10_PER_NT
        return TruncationEvidence(pairs, c, c, c, 0)
    return TruncationEvidence(pairs, statistics.median(costs), min(costs), max(costs), len(costs))


def protected_span(seq: str) -> tuple[int, int]:
    """First G-tract start to last G-tract end: the part of a module a trim must not touch."""
    t = g_tracts(seq)
    return (t[0][0], t[-1][1]) if t else (0, len(seq))


def trim_variants(m: Module, registry: dict[str, Module], ev: TruncationEvidence) -> list[Module]:
    """Trimmed forms of `m`. A trim that equals a measured pool module returns that module."""
    if m.exosite not in ("I", "II") or m.role != "monomer":
        return []
    lo, hi = protected_span(m.seq)
    by_seq = {x.seq: x for x in registry.values() if x.usable and x.role == "monomer" and x.source != "agent"}
    out: dict[str, Module] = {}
    for k5, k3 in TRIM_STEPS:
        if k5 > lo or k3 > len(m.seq) - hi:
            continue
        seq = m.seq[k5:len(m.seq) - k3]
        if len(seq) < 12 or seq in out:
            continue
        if seq in by_seq and by_seq[seq].id != m.id:
            out[seq] = by_seq[seq]  # measured truncation: use its own Kd
            continue
        nt = k5 + k3
        kd = (m.kd_nM or 0) * 10 ** (ev.cost_log10_per_nt * nt) if m.kd_nM else None
        basis = (f"median cost {ev.cost_log10_per_nt:.2f} log10/nt from {ev.n} measured truncations"
                 if ev.n else f"no measured truncations; fallback {ev.cost_log10_per_nt} log10/nt")
        out[seq] = Module(
            id=f"{m.id}~{k5}-{k3}", name=f"{m.name} trimmed {k5}/{k3}", seq=seq, exosite=m.exosite,
            exosite_identity=m.exosite_identity, kd_nM=kd, kd_values_nM=[kd] if kd else [],
            kd_spread_log10=round((ev.high - ev.low) * nt, 3) if ev.n else 0.0, source="agent",
            note=f"agent-proposed trim of {m.id} (-{k5} nt 5', -{k3} nt 3'); Kd prior inferred: {basis}")
    return list(out.values())
