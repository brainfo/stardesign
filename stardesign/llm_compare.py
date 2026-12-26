"""Compare the endpoint's chat models on this project's own two LLM tasks.

Every model gets the same two prompts, built from a real two-round offline search:
  proposals    the design-proposal prompt (assembler / reviser role)
  explanation  the diagnostic explanation of the best design (diagnostician role)

Measured per model: latency, whether the JSON parsed, how many proposals were valid and new,
the best score among them, explanation length against the 60-word limit, and a heuristic flag for
one known failure (calling LOW cross-pairing a limitation, which is backwards).

One prompt per model at temperature 0.3 is an anecdote, not a benchmark: use it to rule models out
and to choose what to try per role, not to crown a winner.

    uv run python -m stardesign.llm_compare                       # every chat model the endpoint lists
    uv run python -m stardesign.llm_compare --models a,b          # chosen models
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import agents
from .config import RUNS_DIR, RunConfig
from .graph import run_graph
from .llm import LLM, chat_models
from .models import Module
from .scoring import score_candidate

# "low cross-pairing ... limits / reduces / weak": the explanation misreads the direction of the number
MISREAD = re.compile(r"(low|small|minimal|weak)[^.]{0,40}cross[- ]?pairing[^.]{0,80}(limit|reduc|weak|poor|hinder|restrict|constrain|strain)", re.I)
WORD_LIMIT = 60


def _one_model(model: str, client, registry, archive, p, top, findings, gap_text, archive_best: float) -> dict:
    row: dict = {"model": model}
    llm = LLM(client=client, model=model)
    t0 = time.time()
    props, new_mods, rejects = agents.llm_proposals([llm], registry, archive, p, 1)
    row["proposal_seconds"] = round(time.time() - t0, 1)
    row["json_ok"] = not any("llm unavailable" in r for r in rejects)
    row["error"] = llm.last_error if not row["json_ok"] else None
    row["valid"] = len(props)
    row["rejected"] = sum("llm unavailable" not in r for r in rejects)
    reg2 = {**registry, **new_mods}
    cards = []
    for pr in props:
        try:
            cards.append(score_candidate(pr.candidate, reg2, p))
        except Exception as e:  # a proposal the scorer cannot handle counts as a failure of the model's output
            row["rejected"] += 1
            row.setdefault("scoring_errors", []).append(f"{type(e).__name__}: {e}")
    new = [c for c in cards if c["key"] not in archive]
    row["new"] = len(new)
    row["new_modules"] = len(new_mods)
    row["best_new_score"] = max((c["score"] for c in new), default=None)
    row["beats_search_best"] = bool(new and row["best_new_score"] > archive_best)
    t0 = time.time()
    ex = agents.explain_design(LLM(client=client, model=model), top, findings, gap_text)
    row["explanation_seconds"] = round(time.time() - t0, 1)
    row["explanation_source"] = ex["explanation_source"]
    row["explanation"] = ex["explanation"] if ex["explanation_source"] == "llm" else ""
    row["words"] = len(row["explanation"].split())
    row["within_word_limit"] = bool(row["explanation"]) and row["words"] <= WORD_LIMIT
    row["misread_low_cross_pairing"] = bool(MISREAD.search(row["explanation"]))
    return row


def compare(models: list[str] | None = None, workers: int = 3, client=None) -> dict:
    base = LLM(client=client) if client is not None else LLM()
    if not base.enabled:
        raise SystemExit("no OPENLLM_API_KEY: put it in .env")
    client = base.client
    models = models or chat_models(client)
    cfg = replace(RunConfig(), offline=True, max_rounds=2)
    state = run_graph(cfg, LLM(enabled=False), thread_id="cmp")  # the realistic state every model sees
    registry = {k: Module(**v) for k, v in state["registry"].items()}
    archive, p = state["archive"], cfg.physics
    confirmed = [e for e in archive.values() if e["card"]["exosite_coverage"] == 1.0]
    top = max(confirmed, key=lambda e: e["card"]["score"])
    hi = max(p.exosite_distance_nm, p.exosite_distance_max_nm)
    gap_text = f"{p.exosite_distance_nm:g} to {hi:g} nm" if hi > p.exosite_distance_nm else f"{p.exosite_distance_nm:g} nm"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda m: _one_model(m, client, registry, archive, p, top, top["findings"] or [], gap_text,
                                                top["card"]["score"]), models))
    return {"prompt_state": {"designs_in_archive": len(archive), "search_best": top["card"]["key"], "search_best_score": top["card"]["score"]},
            "temperature": 0.3, "gap": gap_text, "models": rows}


def render(res: dict) -> str:
    L = ["# LLM comparison on this project's tasks", "",
         f"Same two prompts for every model, built from a real 2-round offline search ({res['prompt_state']['designs_in_archive']} designs; "
         f"best {res['prompt_state']['search_best']} at {res['prompt_state']['search_best_score']:.2f}). One prompt per model, temperature {res['temperature']}: "
         "an anecdote, not a benchmark.", "",
         "| model | proposals: s | JSON ok | valid | new | best new score | beats search best | explanation: s | words (limit 60) | misread flag |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["models"]:
        L.append(f"| {r['model']} | {r['proposal_seconds']} | {'yes' if r['json_ok'] else 'NO'} | {r['valid']} | {r['new']} | "
                 f"{'-' if r['best_new_score'] is None else format(r['best_new_score'], '.2f')} | {'yes' if r['beats_search_best'] else 'no'} | "
                 f"{r['explanation_seconds']} | {r['words'] if r['explanation'] else '-'}{'' if r['within_word_limit'] or not r['explanation'] else ' (over)'} | "
                 f"{'FLAG' if r['misread_low_cross_pairing'] else 'no'} |")
    L += ["", "The misread flag is a regular-expression heuristic for 'low cross-pairing is a limitation'; read the texts below.", "", "## Explanations", ""]
    for r in res["models"]:
        L += [f"**{r['model']}**" + (f" (error: {r['error']})" if r["error"] else ""), "", r["explanation"] or "_no explanation returned_", ""]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated model ids (default: every chat model listed)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = compare([m.strip() for m in a.models.split(",")] if a.models else None, a.workers)
    out = a.out or RUNS_DIR / f"llm-compare-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "llm_compare.json").write_text(json.dumps(res, indent=1))
    (out / "llm_compare.md").write_text(render(res))
    print(render(res))
    print(f"wrote {out}/llm_compare.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
