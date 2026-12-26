"""Compare the existing card score with measurements on the fixed S1–S6 records."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from .config import RUNS_DIR, Physics, calibrated_physics
from .evidence import TABLE, measurement, read_source
from .models import Candidate, Module
from .pool import build_registry
from .scoring import score_candidate

# Direction of a hypothesized positive association with the existing high-is-better card score.
ENDPOINTS = {"PT_sec": 1, "aPTT_sec": 1, "SPR_kd1_per_s": -1, "SPR_kd2_per_s": -1}


def agreement(pairs: list[tuple[float, float]]) -> dict:
    concordant = discordant = tied_score = tied_endpoint = tied_both = 0
    for (x1, y1), (x2, y2) in combinations(pairs, 2):
        if x1 == x2 and y1 == y2:
            tied_both += 1
        elif x1 == x2:
            tied_score += 1
        elif y1 == y2:
            tied_endpoint += 1
        elif (x1 > x2) == (y1 > y2):
            concordant += 1
        else:
            discordant += 1
    x = [a for a, _ in pairs]
    y = [b for _, b in pairs]
    rho = statistics.correlation(x, y, method="ranked") if len(set(x)) > 1 and len(set(y)) > 1 else None
    return {"n": len(pairs), "spearman": rho, "concordant": concordant, "discordant": discordant,
            "tied_score_only": tied_score, "tied_endpoint_only": tied_endpoint, "tied_both": tied_both}


def _literal_candidate(seq: str, anchors: list[Module], physics: Physics) -> tuple[Candidate | None, str]:
    starts = [m for m in anchors if seq.startswith(m.seq)]
    ends = [m for m in anchors if seq.endswith(m.seq)]
    matches = [(a, b) for a in starts for b in ends if a.id != b.id and len(a.seq) + len(b.seq) <= len(seq)]
    if len(matches) != 1:
        return None, "ambiguous terminal modules" if matches else "no exact pair of terminal modules"
    first, second = matches[0]
    middle = seq[len(first.seq):-len(second.seq)]
    if len(middle) > physics.max_linker_nt:
        return None, "intervening sequence exceeds configured linker limit"
    return Candidate(first_id=first.id, second_id=second.id, linker=middle), ""


def archived_coverage(files: list[Path], measured_sequences: set[str]) -> dict:
    distinct: set[str] = set()
    entries = 0
    for path in files:
        archive = json.loads(path.read_bytes())
        entries += len(archive)
        distinct.update(e["card"]["seq"] for e in archive.values())
    return {"runs": [p.parent.name for p in files], "entries": entries, "distinct_sequences": len(distinct),
            "distinct_measured_sequences": len(measured_sequences),
            "distinct_measured_sequences_found": len(distinct & measured_sequences)}


def _assay_metrics(scores: dict, endpoints: dict, disputed_spacers: list[str]) -> dict:
    metrics = {}
    for field, direction in ENDPOINTS.items():
        known = endpoints[field]
        matched = {i: (score, direction * known[i]) for i, score in scores.items() if i in known}
        metrics[field] = {
            "measured": len(known), "direction": "higher" if direction == 1 else "lower",
            **agreement(list(matched.values())),
            "excluding_spacer_conflicts": agreement([pair for i, pair in matched.items() if i not in disputed_spacers]),
        }
    return metrics


def evaluate(path: Path, archives: list[Path], registry: dict[str, Module] | None = None) -> dict:
    records, digest = read_source(path, ("other_details_remarks", "spacer"))
    registry = build_registry() if registry is None else registry
    physics = Physics()
    sequences = {r.row_id: "".join(raw["sequence_5_to_3"].upper().split()) for r, raw in records}
    # Anchor identity comes from whole printed sequences that also exist as single modules in the frozen pool.
    printed = set(sequences.values())
    anchors = [m for m in registry.values() if m.usable and m.role == "monomer" and m.seq in printed]
    candidates, excluded = {}, defaultdict(list)
    conflicts = {"stated_length": [], "printed_length": [], "spacer_annotation": []}
    for r, raw in records:
        if not (r.pt or r.aptt or r.spr_fields):
            reason = "no measurements"
        elif raw["other_details_remarks"].strip().casefold() == "clicked":
            reason = "clicked chemistry outside scorer representation"
        else:
            seq = sequences[r.row_id]
            candidate, reason = _literal_candidate(seq, anchors, physics)
            if candidate is not None:
                candidates[r.row_id] = candidate
                if r.stated != r.actual:
                    conflicts["stated_length"].append(r.row_id)
                if r.printed != r.actual:
                    conflicts["printed_length"].append(r.row_id)
                if raw["spacer"] != f"T{len(candidate.linker)}" or set(candidate.linker) - {"T"}:
                    conflicts["spacer_annotation"].append(r.row_id)
        if reason:
            excluded[reason].append(r.row_id)

    settings = {"default": physics}
    try:
        settings["calibrated"] = calibrated_physics(physics)
    except FileNotFoundError:
        pass  # the local calibration is optional in the design graph as well
    predictions = {}
    for name, parameters in settings.items():
        scores = {}
        for row_id, candidate in candidates.items():
            card = score_candidate(candidate, registry, parameters)
            if card["seq"] != sequences[row_id]:
                raise ValueError(f"Scorer did not reproduce the printed input for row {row_id}")
            scores[row_id] = card["score"]
        predictions[name] = scores

    endpoints = {field: {} for field in ENDPOINTS}
    for r, raw in records:
        for field in endpoints:
            value = measurement(raw[field])
            if value is not None:
                endpoints[field][r.row_id] = value
    measured_sequences = {sequences[i] for known in endpoints.values() for i in known}
    profiles = {name: {"physics": asdict(settings[name]),
                       "endpoints": _assay_metrics(scores, endpoints, conflicts["spacer_annotation"])}
                for name, scores in predictions.items()}
    anchor_data = sorted((m.model_dump() for m in anchors), key=lambda m: m["id"])
    return {"table": path.name, "table_sha256": digest, "table_rows": len(records),
            "score": "score_candidate(...)['score']", "profiles": profiles,
            "saved_calibration_available": "calibrated" in profiles,
            "anchor_ids": [m["id"] for m in anchor_data],
            "anchor_sha256": hashlib.sha256(json.dumps(anchor_data, sort_keys=True).encode()).hexdigest(),
            "scored_ids": list(candidates), "excluded_ids": dict(excluded), "conflicts_among_scored": conflicts,
            "archived_coverage": archived_coverage(archives, measured_sequences)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--runs", type=Path, default=RUNS_DIR, help="directory containing archived runs")
    ap.add_argument("--out", type=Path, help="also save the benchmark JSON in a new file")
    args = ap.parse_args(argv)
    result = evaluate(args.table, sorted(args.runs.glob("*/archive.json")))
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            f.write(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
