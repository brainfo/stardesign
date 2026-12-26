"""Export the shortlisted designs for 3D structure prediction (done outside this repo).

Writes candidates.csv, candidates.fasta and modules.fasta. Spans are 1-based and inclusive.
The 2D structure is ViennaRNA's MFE at the run's temperature and salt; it cannot contain
G-quadruplexes, so the G-tract spans are given so a 3D tool can be told to form them.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .config import Physics
from .folding import fold_ensemble, g_tracts


def _span(a: int, b: int) -> str:
    return f"{a + 1}-{b}" if b > a else ""


def _module(r: dict, which: str, registry: dict, archive: dict | None, seq: str) -> tuple[str, str]:
    """(sequence, exosite) of a design's 5' or 3' module. Modules missing from the registry (agent trims, runs saved before the
    registry was stored) are cut out of the construct using the spans recorded on the scored card."""
    mid = r[which]
    if registry and mid in registry:
        return registry[mid]["seq"], registry[mid]["exosite"]
    a, b = archive[r["key"]]["card"]["spans"][which]
    return seq[a:b], "unknown"


def candidate_rows(report: dict, registry: dict[str, dict], physics: Physics, archive: dict | None = None) -> list[dict]:
    rows = []
    for tier, prefix, key in (("both sites inferred", "S", "shortlist"), ("exploratory (one site unknown)", "E", "exploratory_shortlist")):
        for r in report.get(key, []):
            seq = r["sequence"]
            (s1, e1), (s2, e2) = _module(r, "first", registry, archive, seq), _module(r, "second", registry, archive, seq)
            first, second = {"seq": s1, "exosite": e1}, {"seq": s2, "exosite": e2}
            n1, nl = len(s1), len(r["linker"])
            assert s1 + r["linker"] + s2 == seq, f"sequence mismatch for {r['key']}"
            f = fold_ensemble(seq, physics.temperature_C, physics.salt_M)
            rows.append({
                "id": f"{prefix}{r['rank']:02d}", "tier": tier, "rank": r["rank"], "length_nt": len(seq),
                "five_prime_module": r["first"], "five_prime_site": first["exosite"], "five_prime_span": _span(0, n1),
                "linker": r["linker"] or "", "linker_span": _span(n1, n1 + nl),
                "three_prime_module": r["second"], "three_prime_site": second["exosite"], "three_prime_span": _span(n1 + nl, len(seq)),
                "sequence_5to3": seq, "g_tract_spans": ";".join(_span(a, b) for a, b in g_tracts(seq)),
                "vienna_mfe_dotbracket": f.structure, "vienna_mfe_kcal": round(f.mfe, 2),
                "score": r["score"], "score_low": (r.get("score_range") or ["", ""])[0], "score_high": (r.get("score_range") or ["", ""])[1],  # runs saved before score ranges existed have none
            })
    return rows


def write_candidates(report: dict, registry: dict[str, dict], physics: Physics, out: Path, archive: dict | None = None) -> list[Path]:
    rows = candidate_rows(report, registry, physics, archive)
    paths = [out / "candidates.csv", out / "candidates.fasta", out / "modules.fasta"]
    if rows:
        with paths[0].open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    paths[1].write_text("".join(
        f">{r['id']} {r['five_prime_module']}({r['five_prime_span']}) linker({r['linker_span'] or 'none'}) "
        f"{r['three_prime_module']}({r['three_prime_span']}) len={r['length_nt']}\n{r['sequence_5to3']}\n" for r in rows))
    mods: dict[str, tuple[str, str, object]] = {}
    for r in rows:
        for which, span in (("five_prime", r["five_prime_span"]), ("three_prime", r["three_prime_span"])):
            a, b = map(int, span.split("-"))
            mid = r[f"{which}_module"]
            m = registry.get(mid) if registry else None
            mods.setdefault(mid, (r["sequence_5to3"][a - 1:b], r[f"{which}_site"], m["kd_nM"] if m else None))
    paths[2].write_text("".join(f">{mid} site={site} kd_nM={kd if kd is not None else 'NA'} len={len(sq)}\n{sq}\n" for mid, (sq, site, kd) in mods.items()))
    return paths


def export_saved_run(run_dir: Path, force: bool = False) -> list[Path]:
    """Write candidates.csv / candidates.fasta / modules.fasta for a run that was saved without them. Nothing is re-run: the
    sequences, scores and module boundaries all come from the run's own report.json and archive.json."""
    import json

    from .pool import build_registry

    run_dir = Path(run_dir)
    if (run_dir / "candidates.csv").exists() and not force:
        return []
    report, archive = json.loads((run_dir / "report.json").read_text()), json.loads((run_dir / "archive.json").read_text())
    try:
        registry = {k: m.model_dump() for k, m in build_registry(extras="auto").items()}
    except Exception:
        registry = {}
    return write_candidates(report, registry, Physics(), run_dir, archive)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Backfill candidates.csv / .fasta / modules.fasta into saved run folders.")
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    for run in ap.parse_args(argv).runs:
        written = export_saved_run(run, ap.parse_args(argv).force)
        print(f"{run}: " + (", ".join(p.name for p in written) if written else "already has candidates.csv (use --force)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
