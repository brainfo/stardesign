"""CLI: run the design graph and write the report.

    uv run python -m stardesign.run --offline            # deterministic policies, no API key needed
    uv run python -m stardesign.run                      # adds LLM proposals/explanations if OPENLLM_API_KEY is set
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from .config import RUNS_DIR, RunConfig, calibrated_physics
from .export import write_candidates
from .graph import build_graph, run_graph
from .llm import LLM, LLMRouter
from .html_report import render_html
from .report import render_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="never call the LLM")
    ap.add_argument("--rounds", type=int, default=RunConfig.max_rounds)
    ap.add_argument("--patience", type=int, default=RunConfig.patience)
    ap.add_argument("--out", type=Path, default=None, help="output dir (default runs/<timestamp>)")
    ap.add_argument("--evidence-table", type=Path, help="combined S1–S6 TSV to audit in the report")
    ap.add_argument("--evidence-policy", type=Path, help="evidence_run.json with a retained reporter instruction")
    ap.add_argument("--calibrated", action="store_true",
                    help="design with the effective bridging distance fitted to the published linker series (run stardesign.calibration "
                         "first); the hidden-data benchmark is then in-sample")
    ap.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    a = ap.parse_args(argv)

    cfg = replace(RunConfig(), offline=a.offline, max_rounds=a.rounds, patience=a.patience,
                  evidence_table=a.evidence_table, evidence_policy=a.evidence_policy,
                  geometry="calibrated" if a.calibrated else "prior")
    if a.mermaid:
        print(build_graph(cfg, LLM(enabled=False)).get_graph().draw_mermaid())
        return 0

    llm = LLMRouter.from_env(enabled=not cfg.offline)  # per-role models from .env (OPENLLM_MODEL_<ROLE>)
    t0 = time.time()
    final = run_graph(cfg, llm)
    report = final["report"]
    out = a.out or RUNS_DIR / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    (out / "archive.json").write_text(json.dumps(final["archive"], indent=1))
    bench = sorted(RUNS_DIR.glob("benchmark-*/benchmark.json"))  # latest hidden-data check, if one has been run
    phys = calibrated_physics(cfg.physics) if cfg.geometry == "calibrated" else cfg.physics
    (out / "report.html").write_text(render_html(report, phys, json.loads(bench[-1].read_text()) if bench else None))
    write_candidates(report, final["registry"], phys, out)  # candidates.csv / .fasta / modules.fasta for 3D modelling
    s = report["summary"]
    print(f"{s['n_scored']} designs scored in {s['rounds_run']} rounds ({time.time() - t0:.1f}s); "
          f"stop: {s['stop_reason']}; llm calls: {s['llm_calls']}")
    if s["llm_used"]:
        print("  models by role: " + "; ".join(f"{r}: {', '.join(m)} ({s['llm_calls_by_role'].get(r, 0)} calls)" for r, m in s["llm_models"].items()))
    for r in report["shortlist"][:5]:
        print(f"  #{r['rank']} {r['first']} -[{r['linker'] or '-'}]- {r['second']}  score {r['score']:.3f}  {r['limiting_factors']}")
    print(f"wrote {out}/report.html (human-readable), report.md, report.json, candidates.csv/.fasta, modules.fasta")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
