"""Estimate the effective bridging distance from the one published linker series.

The 5-7 nm exosite-to-exosite gap is a project-supplied prior. A linker really spans the
distance between the two aptamers' termini in the bound state, which can be shorter. This
module fits that effective distance to Hasegawa et al. 2008 (Table 2) and writes ONLY the
fitted result to calibration/exosite_gap.json. The design agents read that file, never the
raw measurements (only this module and benchmark.py may open the held-out truth file).

Fit: one parameter (the gap, single value) with a free additive offset, because the model's
absolute scale is not a Kd. Four points, and the model cannot reproduce the non-monotonic
trend, so the estimate is rough. Using it in a design run makes the benchmark in-sample.

    uv run python -m stardesign.calibration
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import ROOT, SEED_I_ID, SEED_II_ID, Physics
from .models import Candidate
from .pool import build_registry
from .scoring import score_candidate

TRUTH = ROOT / "benchmarks" / "hasegawa2008_table2.json"
RESULT_PATH = ROOT / "calibration" / "exosite_gap.json"
GAP_GRID_NM = np.round(np.arange(1.0, 10.001, 0.1), 2)
BAND_FACTOR, BAND_SLACK = 1.25, 0.05  # "about as good a fit": SSE <= max(1.25 x min, min + 0.05), a description, not a confidence interval
RISES = (0.5, 0.6, 0.7)


def _sse_curve(constructs: list[dict], metric: str, registry, physics: Physics) -> list[tuple[float, float]]:
    key = (lambda c: c["kd1_nM"]) if metric == "kd1" else (lambda c: math.sqrt(c["kd1_nM"] * c["kd2_nM"]))
    measured = np.array([9 - math.log10(key(c)) for c in constructs])
    curve = []
    for gap in GAP_GRID_NM:
        p = replace(physics, exosite_distance_nm=float(gap), exosite_distance_max_nm=float(gap))
        pred = np.array([score_candidate(Candidate(first_id=SEED_I_ID, second_id=SEED_II_ID, linker="T" * c["linker_dT"]),
                                         registry, p)["pkd_ideal"] for c in constructs])
        res = measured - pred
        res -= res.mean()  # free offset
        curve.append((float(gap), float((res ** 2).sum())))
    return curve


def fit_effective_gap(constructs: list[dict], registry, physics: Physics, metric: str = "kd1") -> dict:
    """Best single bridging distance (nm) for 5'-TBA15-(dT)n-TBA29-3' constructs, plus a near-equal-fit band."""
    curve = _sse_curve(constructs, metric, registry, physics)
    gap, sse = min(curve, key=lambda r: r[1])
    cut = max(BAND_FACTOR * sse, sse + BAND_SLACK)
    band = [g for g, s in curve if s <= cut]
    return {"best_gap_nm": gap, "band_nm": [min(band), max(band)], "sse_log10_sq": round(sse, 3),
            "rise_nm_per_nt": physics.rise_nm_per_nt, "metric": metric, "n_points": len(constructs)}


def best_length_for_gap(gap: float, registry, physics: Physics) -> int:
    """Model's best poly-T length (0-40 nt) for the TBA15-TBA29 pair at a single bridging distance."""
    p = replace(physics, exosite_distance_nm=float(gap), exosite_distance_max_nm=float(gap))
    curve = {n: score_candidate(Candidate(first_id=SEED_I_ID, second_id=SEED_II_ID, linker="T" * n), registry, p)["score"]
             for n in range(p.min_linker_nt, p.max_linker_nt + 1)}
    return max(curve, key=curve.get)


def gap_matching_best_length(target_dT: int, registry, physics: Physics) -> dict:
    """Bridging distance at which the model's preferred linker length equals the paper's measured best (median of the
    distances that do; the nearest ones if none does exactly)."""
    best = {float(g): best_length_for_gap(g, registry, physics) for g in GAP_GRID_NM}
    gap_err = {g: abs(n - target_dT) for g, n in best.items()}
    hit = [g for g, e in gap_err.items() if e == min(gap_err.values())]
    return {"gap_nm": float(np.median(hit)), "band_nm": [min(hit), max(hit)], "target_dT": target_dT, "length_error_nt": int(min(gap_err.values()))}


def calibrate(truth_path: Path = TRUTH, out: Path = RESULT_PATH, physics: Physics | None = None) -> dict:
    physics = physics or Physics()
    truth = json.loads(truth_path.read_text())
    reg = build_registry(extras=None)  # the calibration must not depend on a network cache
    cons = truth["constructs"]
    curve = fit_effective_gap(cons, reg, physics, "kd1")
    match = gap_matching_best_length(truth["paper_best_by_kd1"], reg, physics)
    result = {
        # what a --calibrated design run uses: the distance at which the model's preferred length equals the paper's best,
        # because linker length is the design question. The least-squares fit to all four affinities is reported beside it.
        "effective_gap_nm": match["gap_nm"], "band_nm": match["band_nm"],
        "estimate_range_nm": sorted([curve["best_gap_nm"], match["gap_nm"]]),
        "best_length_match": match,
        "curve_fit": {"gap_nm": curve["best_gap_nm"], "band_nm": curve["band_nm"], "sse_log10_sq": curve["sse_log10_sq"],
                      "model_best_length_nt": best_length_for_gap(curve["best_gap_nm"], reg, physics)},
        "at_rise_nm_per_nt": physics.rise_nm_per_nt, "kuhn_nm": physics.kuhn_nm, "junction_slack_nt": physics.junction_slack_nt,
        "metric": "Kd1 (the paper's own reading of 'best')", "n_points": curve["n_points"],
        "by_rise": {str(r): {k: fit_effective_gap(cons, reg, replace(physics, rise_nm_per_nt=r), "kd1")[k] for k in ("best_gap_nm", "band_nm")} for r in RISES},
        "geomean_kd_fit": {k: fit_effective_gap(cons, reg, physics, "geomean")[k] for k in ("best_gap_nm", "band_nm")},
        "prior_gap_nm": [Physics().exosite_distance_nm, Physics().exosite_distance_max_nm],
        "source": f"{truth['source']['citation']} {truth['source']['tables']}",
        "fit": "one parameter (single bridging distance) with a free additive offset; the band is the set of distances about as good as the best, not a confidence interval",
        "in_sample": True,
        "caveat": "Four constructs, and the ideal-chain model cannot reproduce the non-monotonic trend. Using this value in a design run makes the "
                  "benchmark in-sample: it then shows consistency with the paper, not predictive power.",
        "fitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    r = calibrate()
    cf, bm = r["curve_fit"], r["best_length_match"]
    print(f"estimated effective bridging distance: {r['estimate_range_nm'][0]:g}-{r['estimate_range_nm'][1]:g} nm (prior was {r['prior_gap_nm'][0]:g}-{r['prior_gap_nm'][1]:g} nm)")
    print(f"  least-squares fit to all four affinities: {cf['gap_nm']:g} nm (about as good: {cf['band_nm'][0]:g}-{cf['band_nm'][1]:g}); its model best length is {cf['model_best_length_nt']} nt")
    print(f"  distance at which the model's best length = the paper's {bm['target_dT']} dT: {bm['gap_nm']:g} nm ({bm['band_nm'][0]:g}-{bm['band_nm'][1]:g})  <- used by --calibrated")
    print("by rise per nt:", {k: (v["best_gap_nm"], v["band_nm"]) for k, v in r["by_rise"].items()})
    print(f"wrote {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
