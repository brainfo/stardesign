"""Use the four configured LLM roles to test a revision to the evidence reporter's instruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from .config import RUNS_DIR
from .evidence import BASE_INSTRUCTION, TABLE, Record, audit, instruction, read_policy, read_table, review
from .llm import LLMRouter


def partition(rows: list[Record]) -> tuple[list[Record], list[Record]]:
    # Hash order gives a reproducible split independent of TSV order and measurement coverage.
    groups = sorted({r.group for r in rows})
    if len(groups) < 2:
        raise ValueError("Evaluation requires at least two distinct printed sequences")
    held = set(groups[:max(1, len(groups) // 3)])
    return [r for r in rows if r.group not in held], [r for r in rows if r.group in held]


def _ask(agent, role: str, task: str, payload: dict, key: str) -> str:
    obj = agent.json(task + f' Return JSON with one string field "{key}" (1 to 800 characters).',
                     json.dumps(payload), temperature=0)
    if not isinstance(obj, dict):
        raise ValueError(f"{role} did not return a JSON object")
    try:
        return instruction({"instruction": obj.get(key)})
    except ValueError as exc:
        raise ValueError(f"{role} returned an invalid {key}") from exc


def evolve(path: Path, router: LLMRouter, incumbent: str = BASE_INSTRUCTION) -> dict:
    if not router.enabled:
        raise ValueError("Live evidence review requires OPENLLM_API_KEY")
    rows, digest = read_table(path)
    development, held = partition(rows)
    baseline = review(development, incumbent, router.reporter)
    context = {"incumbent_instruction": incumbent, "development_audit": baseline}
    rule = ("Write a reusable counting instruction for a table metadata reporter. It receives columns for "
            "stated, printed and counted length, PT and aPTT presence, and number of SPR fields (0 to 5). "
            "Leave out sample-specific answers, IDs and row counts. ")
    drafts = [_ask(agent, "assembler", rule, context, "instruction") for agent in router.assembler]
    context["drafts"] = drafts
    diagnosis = _ask(router.diagnostician, "diagnostician",
                     "Use the development errors to critique these counting instructions. "
                     "If the baseline was accurate, acknowledge that.", context, "critique")
    context["critique"] = diagnosis
    trials = []
    for agent in router.reviser:
        candidate = _ask(agent, "reviser", rule + "Use the critique to refine the draft.", context, "instruction")
        if candidate not in [t["instruction"] for t in trials]:
            trials.append({"instruction": candidate, "development": review(development, candidate, router.reporter)})

    # Choose the challenger before either reporter call on the reserved records.
    dev_errors = set(baseline["errors"])
    eligible = [t for t in trials if set(t["development"]["errors"]) <= dev_errors]
    chosen = max(eligible or trials, key=lambda t: t["development"]["correct_fields"])
    held_base = review(held, incumbent, router.reporter)
    same = chosen["instruction"] == incumbent
    held_trial = held_base if same else review(held, chosen["instruction"], router.reporter)
    dev_ok = set(chosen["development"]["errors"]) <= dev_errors
    held_gain = set(held_trial["errors"]) < set(held_base["errors"])
    promoted = not same and dev_ok and held_gain
    return {
        "version": 1, "instruction": chosen["instruction"] if promoted else incumbent, "promoted": promoted,
        "criterion": "Keep all previously correct fields in both splits and correct at least one held-out field.",
        "table": audit(rows, path, digest),
        "development": {"row_ids": [r.row_id for r in development], "incumbent": baseline,
                        "incumbent_instruction": incumbent, "drafts": drafts, "critique": diagnosis, "trials": trials},
        "holdout": {"row_ids": [r.row_id for r in held], "incumbent": held_base, "challenger": held_trial,
                    "challenger_instruction": chosen["instruction"]},
        "models": router.models_used(), "calls_by_role": router.calls_by_role(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--policy", type=Path, help="start from the instruction retained in a previous evidence run")
    ap.add_argument("--out", type=Path, help="directory for evidence_run.json (default: a new directory in runs/)")
    args = ap.parse_args(argv)
    if args.out and (args.out / "evidence_run.json").exists():
        ap.exit(1, "Output already contains evidence_run.json. Choose a new run directory.\n")
    try:
        incumbent = read_policy(args.policy) if args.policy else BASE_INSTRUCTION
        result = evolve(args.table, LLMRouter.from_env(), incumbent)
    except (ValueError, OSError) as exc:
        ap.exit(1, f"Evidence run failed: {exc}\n")
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
    else:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="evidence-", dir=RUNS_DIR))
    file = out / "evidence_run.json"
    with file.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    h = result["holdout"]
    print(f"Held-out fields correct: {h['incumbent']['correct_fields']} before, "
          f"{h['challenger']['correct_fields']} after, out of {len(h['incumbent']['expected'])}. "
          f"Revised instruction promoted: {result['promoted']}. Wrote {file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
