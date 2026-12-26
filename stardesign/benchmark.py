"""Benchmark: can the agents recover the best linker length with the measurements hidden?

The ground truth (Hasegawa et al. 2008, Table 2) lives in benchmarks/ and is read only
here, after the graph has finished. Three checks:

  A. search     run the full graph with the registry restricted to TBA15 + TBA29; read its best poly-T length
  B. ranking    score the paper's four constructs and rank-correlate with the measured Kd1
  C. sensitivity re-run the length optimisation over a grid of geometric assumptions

    uv run python -m stardesign.benchmark
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .calibration import fit_effective_gap, gap_matching_best_length
from .config import ROOT, RUNS_DIR, SEED_I_ID, SEED_II_ID, Physics, RunConfig
from .graph import run_graph
from .llm import LLM
from .models import Candidate
from .pool import build_registry  # always called with extras=None: the benchmark is parquet-only and offline
from .scoring import score_candidate

TRUTH = ROOT / "benchmarks" / "hasegawa2008_table2.json"


def _ranks(x: list[float]) -> np.ndarray:
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def best_length(reg, physics: Physics, lengths=range(0, 41), unit: str = "T") -> tuple[int, dict[int, float]]:
    curve = {n: score_candidate(Candidate(first_id=SEED_I_ID, second_id=SEED_II_ID, linker=unit * n), reg, physics)["score"]
             for n in lengths}
    return max(curve, key=curve.get), curve


def search_benchmark(truth: dict, cfg: RunConfig) -> dict:
    reg = build_registry(extras=None)
    for m in reg.values():  # the agents may only use the paper's two aptamers
        if m.id not in (SEED_I_ID, SEED_II_ID):
            m.usable = False
    cfg = replace(cfg, offline=True, max_rounds=8, patience=3)
    final = run_graph(cfg, LLM(enabled=False), registry=reg, thread_id="bench")
    curve = {}
    for e in final["archive"].values():
        c = e["candidate"]
        if (c["first_id"], c["second_id"]) == (SEED_I_ID, SEED_II_ID) and set(c["linker"]) <= {"T"}:
            curve[len(c["linker"])] = e["card"]["score"]
    n_star = max(curve, key=curve.get)
    paper = truth["paper_best_by_kd1"]
    return {"agent_best_dT": n_star, "paper_best_dT": paper, "abs_error_nt": abs(n_star - paper),
            "exact": n_star == paper, "within_1nt": abs(n_star - paper) <= 1,
            "lengths_tried": sorted(curve), "scores": {str(k): v for k, v in sorted(curve.items())},
            "designs_scored": len(final["archive"])}


def ranking_benchmark(truth: dict, physics: Physics) -> dict:
    reg = build_registry(extras=None)
    rows = []
    for c in truth["constructs"]:
        s = score_candidate(Candidate(first_id=SEED_I_ID, second_id=SEED_II_ID, linker="T" * c["linker_dT"]), reg, physics)
        rows.append({"linker_dT": c["linker_dT"], "score": s["score"], "kd1_nM": c["kd1_nM"],
                     "kd_geomean_nM": math.sqrt(c["kd1_nM"] * c["kd2_nM"])})
    sc = [r["score"] for r in rows]
    return {
        "rows": rows,
        "spearman_vs_kd1": spearman(sc, [-math.log10(r["kd1_nM"]) for r in rows]),
        "spearman_vs_geomean": spearman(sc, [-math.log10(r["kd_geomean_nM"]) for r in rows]),
        "model_order_best_first": [r["linker_dT"] for r in sorted(rows, key=lambda r: -r["score"])],
        "measured_order_by_kd1": [r["linker_dT"] for r in sorted(rows, key=lambda r: r["kd1_nM"])],
        "n_points": len(rows),
    }


def sensitivity_benchmark(truth: dict, base: Physics) -> dict:
    reg = build_registry(extras=None)
    paper = truth["paper_best_by_kd1"]
    gaps = ((2.5, 2.5), (3.0, 3.0), (3.4, 3.4), (4.0, 4.0), (5.0, 5.0), (6.0, 6.0), (7.0, 7.0), (5.0, 7.0))  # (nearest, farthest) nm
    grid = itertools.product(gaps, (0.4, 0.5, 0.6, 0.7, 1.0), (2.0, 3.0, 4.0), (0.0, 2.0, 4.0))
    res = []
    for (d, d_max), rise, kuhn, slack in grid:
        n_star, _ = best_length(reg, replace(base, exosite_distance_nm=d, exosite_distance_max_nm=d_max, rise_nm_per_nt=rise,
                                             kuhn_nm=kuhn, junction_slack_nt=slack))
        res.append({"gap_nm": f"{d:g}-{d_max:g}" if d_max > d else f"{d:g}", "rise_nm": rise, "kuhn_nm": kuhn, "slack_nt": slack, "best_dT": n_star})
    errs = np.array([abs(r["best_dT"] - paper) for r in res])
    best = np.array([r["best_dT"] for r in res])
    by_d = {g: [min(v), int(np.median(v)), max(v)] for g in dict.fromkeys(r["gap_nm"] for r in res)
            for v in [[r["best_dT"] for r in res if r["gap_nm"] == g]]}
    return {"n_settings": len(res), "frac_within_1nt": float((errs <= 1).mean()), "frac_within_2nt": float((errs <= 2).mean()),
            "frac_exact": float((errs == 0).mean()), "best_dT_min": int(best.min()), "best_dT_median": float(np.median(best)),
            "best_dT_max": int(best.max()), "best_dT_by_exosite_distance": by_d}


def calibrated_in_sample(truth: dict, physics: Physics) -> dict:
    """Two ways to 'tune to the paper', each scored on the same four constructs it was tuned on. In-sample by construction."""
    reg = build_registry(extras=None)
    fit = fit_effective_gap(truth["constructs"], reg, physics, "kd1")
    match = gap_matching_best_length(truth["paper_best_by_kd1"], reg, physics)
    out = {"paper_best_dT": truth["paper_best_by_kd1"]}
    for name, gap in (("curve_fit", fit["best_gap_nm"]), ("best_length_match", match["gap_nm"])):
        p = replace(physics, exosite_distance_nm=gap, exosite_distance_max_nm=gap)
        n_star, _ = best_length(reg, p)
        rk = ranking_benchmark(truth, p)
        out[name] = {"gap_nm": gap, "best_dT": n_star, "spearman_vs_kd1": rk["spearman_vs_kd1"],
                     "model_order_best_first": rk["model_order_best_first"], "measured_order_by_kd1": rk["measured_order_by_kd1"]}
    out["curve_fit"]["band_nm"], out["best_length_match"]["band_nm"] = fit["band_nm"], match["band_nm"]
    return out


def render(res: dict) -> str:
    a, b, c = res["search"], res["ranking"], res["sensitivity"]
    L = ["# Benchmark: linker length with the measurements hidden", "",
         f"Truth: Hasegawa et al. 2008 Table 2 (5'-TBA15-(dT)n-TBA29-3'; paper's best by Kd1 = {a['paper_best_dT']} dT).", "",
         "## A. Search recovery (full graph, registry restricted to TBA15 + TBA29)", "",
         f"- Agent's best poly-T length: **{a['agent_best_dT']} nt** (paper: {a['paper_best_dT']} nt; |error| = {a['abs_error_nt']} nt; exact: {a['exact']}; within 1 nt: {a['within_1nt']}).",
         f"- Scored {a['designs_scored']} designs; lengths tried: {a['lengths_tried']}.", "",
         "## B. Held-out ranking of the four measured constructs", "",
         "| dT | model score | measured Kd1 (nM) | geomean Kd1,Kd2 (nM) |", "|---|---|---|---|"]
    L += [f"| {r['linker_dT']} | {r['score']:.3f} | {r['kd1_nM']} | {r['kd_geomean_nM']:.3f} |" for r in b["rows"]]
    L += ["", f"- Model order (best first): {b['model_order_best_first']}; measured order by Kd1: {b['measured_order_by_kd1']}.",
          f"- Spearman rho vs Kd1: {b['spearman_vs_kd1']:+.2f}; vs geometric-mean Kd: {b['spearman_vs_geomean']:+.2f} (n = {b['n_points']}, so this has almost no statistical power).", "",
          "## C. Sensitivity of the best length to the geometric assumptions", "",
          f"- {c['n_settings']} settings of exosite gap (2.5-7.0 nm, including the 5-7 nm default range and the 3.4 nm the paper quotes), rise per nt (0.4-1.0 nm), Kuhn length (2-4 nm), junction slack (0-4 nt).",
          f"- Best length within 1 nt of the paper's in {c['frac_within_1nt']:.0%} of settings (exact {c['frac_exact']:.0%}; within 2 nt {c['frac_within_2nt']:.0%}); range {c['best_dT_min']}-{c['best_dT_max']} nt, median {c['best_dT_median']:g}.",
          f"- Best length by exosite gap in nm, as [min, median, max] over the other parameters: {c['best_dT_by_exosite_distance']}.", "",
          "## D. Effective bridging distance tuned to these same constructs (IN-SAMPLE)", "",
          "Two readings of 'tune to the paper', both far below the 5-7 nm prior:", "",
          f"- **Least-squares fit to all four affinities:** {res['calibrated']['curve_fit']['gap_nm']:g} nm "
          f"(about as good: {res['calibrated']['curve_fit']['band_nm'][0]:g}-{res['calibrated']['curve_fit']['band_nm'][1]:g} nm). The model's best length is then "
          f"{res['calibrated']['curve_fit']['best_dT']} nt, Spearman rho {res['calibrated']['curve_fit']['spearman_vs_kd1']:+.2f}.",
          f"- **Distance at which the model's best length equals the paper's {res['calibrated']['paper_best_dT']} nt:** {res['calibrated']['best_length_match']['gap_nm']:g} nm "
          f"({res['calibrated']['best_length_match']['band_nm'][0]:g}-{res['calibrated']['best_length_match']['band_nm'][1]:g} nm); Spearman rho {res['calibrated']['best_length_match']['spearman_vs_kd1']:+.2f}. "
          "This is the value `--calibrated` designs with.",
          "- Both are fitted on the data they are scored on, so they show the model *can* be made consistent with the paper, not that it predicts it. Parts A to C are the held-out test.", "",
          "## Reading these results", "",
          "- The ideal-chain optimum is set almost entirely by the exosite gap, the rise per nucleotide and the Kuhn length. Part A therefore tests that geometric prior, not the agents' fold analysis. The default gap (5-7 nm) is project-supplied exosite-to-exosite geometry; a linker actually spans the distance between the two aptamers' termini in the bound state, which can be shorter, and the paper's own 3.4 nm lies in that shorter regime. Part C shows how far the answer moves with the gap.",
          "- The measured data are non-monotonic in length (10 dT is the weakest dimer) and 0 vs 5 dT are close under the mean of Kd1 and Kd2; an ideal-chain model cannot reproduce either, so part B is expected to be weak."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    truth = json.loads(TRUTH.read_text())
    cfg = RunConfig()
    res = {"search": search_benchmark(truth, cfg), "ranking": ranking_benchmark(truth, cfg.physics),
           "sensitivity": sensitivity_benchmark(truth, cfg.physics), "calibrated": calibrated_in_sample(truth, cfg.physics)}
    out = a.out or RUNS_DIR / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2))
    (out / "benchmark.md").write_text(render(res))
    print(render(res))
    print(f"wrote {out}/benchmark.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
