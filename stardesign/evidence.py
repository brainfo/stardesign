"""Audit coverage and transcription in the combined S1–S6 table."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT

TABLE = ROOT / "data/table_S1_S6_combined.tsv"
SPR = ("SPR_kd1_per_s", "SPR_kd1_fraction", "SPR_kd2_per_s", "SPR_kd2_fraction",
       "SPR_thrombin_immobilized_RU")
LENGTHS = ("stated_total_length", "length_of_printed_sequence")
REQUIRED = ("seq_id", "sequence_5_to_3", *LENGTHS, "PT_sec", "aPTT_sec", *SPR)
BASE_INSTRUCTION = "Read the records carefully and count each requested item."


@dataclass(frozen=True)
class Record:
    row_id: str
    group: str  # identical printed sequences stay together during evaluation
    stated: int
    printed: int
    actual: int
    pt: bool
    aptt: bool
    spr_fields: int

    def metadata(self) -> list:
        return [self.stated, self.printed, self.actual, self.pt, self.aptt, self.spr_fields]


def measurement(value: str) -> float | None:
    if not value.strip() or value.strip().casefold() in {"-", "na", "n/a"}:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError("expected a finite nonnegative measurement")
    return numeric


def read_source(path: Path, extra_columns: tuple[str, ...] = ()) -> tuple[list[tuple[Record, dict]], str]:
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter="\t", strict=True)
    header = reader.fieldnames or []
    missing = set((*REQUIRED, *extra_columns)) - set(header)
    if missing or len(set(header)) != len(header):
        raise ValueError(f"{path.name} has duplicate or missing columns. Missing columns {sorted(missing)}")
    rows, seen = [], set()
    for r in reader:
        row_id = r["seq_id"].strip() if r["seq_id"] else ""
        try:
            if None in r or None in r.values():
                raise ValueError("wrong number of columns")
            if not row_id or row_id in seen:
                raise ValueError("missing or duplicate seq_id")
            seq = "".join(r["sequence_5_to_3"].upper().split())
            if not seq or set(seq) - set("ACGT"):
                raise ValueError("expected a printed DNA sequence")
            stated, printed = (int(r[k]) for k in LENGTHS)
            if min(stated, printed) < 0:
                raise ValueError("negative length")
            record = Record(row_id, hashlib.sha256(seq.encode()).hexdigest(), stated, printed, len(seq),
                            measurement(r["PT_sec"]) is not None, measurement(r["aPTT_sec"]) is not None,
                            sum(measurement(r[k]) is not None for k in SPR))
            rows.append((record, r))
            seen.add(row_id)
        except ValueError as exc:
            raise ValueError(f"{path.name} line {reader.line_num}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path.name} has no records")
    return rows, hashlib.sha256(raw).hexdigest()


def read_table(path: Path) -> tuple[list[Record], str]:
    records, digest = read_source(path)
    return [record for record, _ in records], digest


def counts(rows: list[Record]) -> dict[str, int]:
    return {
        "rows": len(rows),
        "pt_rows": sum(r.pt for r in rows),
        "aptt_rows": sum(r.aptt for r in rows),
        "spr_complete_rows": sum(r.spr_fields == len(SPR) for r in rows),
        "spr_partial_rows": sum(0 < r.spr_fields < len(SPR) for r in rows),
        "stated_length_conflicts": sum(r.stated != r.actual for r in rows),
        "printed_length_conflicts": sum(r.printed != r.actual for r in rows),
    }


def audit(rows: list[Record], path: Path, digest: str) -> dict:
    return {"source": path.name, "sha256": digest, "counts": counts(rows),
            "stated_length_conflict_ids": [r.row_id for r in rows if r.stated != r.actual],
            "printed_length_conflict_ids": [r.row_id for r in rows if r.printed != r.actual]}


def evidence_lines(result: dict) -> list[str]:
    c = result["counts"]
    lines = [
        f"{result['source']} contains {c['rows']} records. PT is present in {c['pt_rows']} and aPTT in "
        f"{c['aptt_rows']}. Both clotting times are recorded in seconds.",
        f"{c['spr_complete_rows']} records have all five SPR fields and {c['spr_partial_rows']} have partial "
        "SPR data. The two dissociation rates are in inverse seconds, with a fraction for each component "
        "and the immobilization level in response units. Equilibrium affinity requires additional information.",
    ]
    for field in ("stated", "printed"):
        ids = result[f"{field}_length_conflict_ids"]
        detail = f" (seq_id {', '.join(ids)})" if ids else ""
        lines.append(f"The {field} length differs from the counted sequence length in {len(ids)} records{detail}.")
    if "review_status" in result:
        lines.append(result["review_status"])
    return lines


def read_policy(path: Path) -> str:
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1:
        raise ValueError(f"Unrecognized evidence policy in {path.name}")
    return instruction(obj)


def instruction(obj: dict) -> str:
    value = obj.get("instruction")
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 800:
        raise ValueError("Expected a reporting instruction of 1 to 800 characters")
    return value.strip()


def review(rows: list[Record], policy: str, reporter) -> dict:
    expected = counts(rows)
    system = ("Audit table metadata. Return one JSON object with exactly these integer counts: "
              + ", ".join(expected) + ". A complete SPR record has all five fields. Partial means one to four. "
              "Compare each of the two supplied lengths independently with the counted length.")
    data = {"instruction": policy, "columns": ["stated_length", "printed_length", "counted_length",
            "pt_present", "aptt_present", "number_of_spr_fields"], "records": [r.metadata() for r in rows]}
    observed = reporter.json(system, json.dumps(data), temperature=0)
    if (not isinstance(observed, dict) or set(observed) != set(expected)
            or any(type(v) is not int or v < 0 for v in observed.values())):
        raise ValueError("Reporter failed to return the required integer counts")
    errors = [k for k, v in expected.items() if observed[k] != v]
    return {"expected": expected, "observed": observed, "errors": errors, "correct_fields": len(expected) - len(errors)}


def report_evidence(path: Path, policy_path: Path | None, reporter) -> dict:
    rows, digest = read_table(path)
    result = audit(rows, path, digest)
    if policy_path is None:
        return result
    policy = read_policy(policy_path)
    if not reporter.enabled:
        result["review_status"] = "The LLM reporter was disabled. The coverage counts were computed locally."
        return result
    try:
        checked = review(rows, policy, reporter)
    except ValueError as exc:
        result["review_status"] = f"{exc}. The coverage counts were computed locally."
    else:
        result["review"] = checked
        result["review_status"] = (f"The LLM reporter reproduced {checked['correct_fields']} of "
                                   f"{len(checked['expected'])} locally verified counts.")
    return result
