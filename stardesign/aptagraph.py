"""Read-only client for the AptaGraph knowledge base, plus a local cache.

The pool parquet holds one thrombin entity (PR:000007299). AptaGraph lists several
thrombin targets, and some aptamers have more than one binding record. This module
pulls the rest and stores them in data/aptagraph_cache/ (gitignored: records carry
per-source licences). A graph run only ever reads the cache; the network is touched
only by `python -m stardesign.aptagraph --refresh`.

    uv run python -m stardesign.aptagraph --refresh
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .config import POOL_PARQUET, ROOT

BASE = "https://aptagraph.serve.scilifelab.se/api"
CACHE_PATH = ROOT / "data" / "aptagraph_cache" / "thrombin.json"
USER_AGENT = "stardesign-hackathon/0.1 (read-only)"
KD_QUALIFIERS = ("exact", "approx", "source_kd")  # "range", "no_unit" and '>X' values are not point estimates


def _get(path: str, retries: int = 2, **params) -> dict:
    url = f"{BASE}/{path}" + (("?" + urllib.parse.urlencode(params)) if params else "")
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _primers(origin: dict) -> tuple[str, str]:
    """Library primers from the selection record, e.g. 5'-AGATGCC...-N30-...-3'."""
    for row in (origin or {}).get("rows", []):
        try:
            d = json.loads(row.get("details") or "{}")
        except json.JSONDecodeError:
            continue
        if "primer_5" in d or "primer_3" in d:
            clean = lambda s: re.sub(r"[^ACGT]", "", str(s or "").upper().replace("U", "T"))
            return clean(d.get("primer_5")), clean(d.get("primer_3"))
    return "", ""


def normalise(detail: dict) -> dict:
    """One /api/aptamer/{id} response -> the compact record the registry consumes."""
    a, calc = detail["aptamer"], detail["calculation"]
    p5, p3 = _primers(detail.get("origin", {}))
    return {
        "aptamer_id": a["aptamer_id"],
        "names": detail.get("names", []),
        "chemistry": a["chemistry"],
        "is_modified": bool(a["is_modified"]),
        "modification_text": list(a.get("modification_text") or []),
        "canonical_seq": calc["canonical_seq"],
        "primer_5": p5,
        "primer_3": p3,
        "bindings": [{
            "binding_id": b["binding_id"], "source_db": b["source_db"], "target_id": b["target_id"],
            "target": b["target"], "value_nM": b.get("value_nM"), "qualifier": b.get("qualifier"),
            "kind": b.get("kind"), "kd_suspect": bool(b.get("kd_suspect")), "doi": b.get("doi") or "",
            "title": b.get("title") or "", "year": b.get("year"), "buffer_raw": b.get("buffer_raw"),
            "license": b.get("license"), "redistributable": b.get("redistributable"),
        } for b in detail.get("bindings", [])],
    }


def refresh(cache: Path = CACHE_PATH, pause: float = 0.25, log=print) -> dict:
    """Fetch every thrombin-named target, then full records for aptamers the parquet lacks
    or that have more than one record or target. Read-only GETs; no credentials."""
    pool = pd.read_parquet(POOL_PARQUET, columns=["aptamer_id", "aptamer_n_records", "aptamer_n_targets"])
    in_pool = set(pool.aptamer_id)
    multi = set(pool.aptamer_id[(pool.aptamer_n_records > 1) | (pool.aptamer_n_targets > 1)])
    targets = _get("find_targets", q="thrombin", limit=50)["results"]
    log(f"{len(targets)} thrombin targets: " + ", ".join(f"{t['preferred_name']} ({t['n_records']})" for t in targets))
    seen: dict[str, str] = {}
    for t in targets:
        for r in _get("find_aptamers", target_id=t["target_id"], limit=500, sort="kd")["results"]:
            seen.setdefault(r["aptamer_id"], t["target_id"])
        time.sleep(pause)
    wanted = sorted((set(seen) - in_pool) | multi)
    log(f"{len(seen)} aptamers across targets; fetching {len(wanted)} full records "
        f"({len(set(seen) - in_pool)} new, {len(multi)} multi-record in the parquet)")
    records, failed = [], []
    for aid in wanted:
        try:
            records.append(normalise(_get(f"aptamer/{aid}")))
        except Exception as e:
            failed.append(f"{aid}: {type(e).__name__}")
        time.sleep(pause)
    meta = _get("meta").get("meta", {})
    out = {"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "base": BASE,
           "kb_version": meta.get("kb_version"), "targets": [{k: t[k] for k in ("target_id", "preferred_name", "n_records")} for t in targets],
           "n_new_aptamers": len(set(seen) - in_pool), "failed": failed, "aptamers": records}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    log(f"wrote {cache} ({len(records)} records, {len(failed)} failed)")
    return out


def load_cache(cache: Path = CACHE_PATH) -> list[dict] | None:
    """Cached aptamer records, or None if there is no cache (graph runs never fetch)."""
    if not cache.exists():
        return None
    return json.loads(cache.read_text())["aptamers"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="fetch from the API and rewrite the cache")
    a = ap.parse_args(argv)
    if a.refresh:
        refresh()
    else:
        recs = load_cache()
        print("no cache; run with --refresh" if recs is None else f"cache: {len(recs)} aptamer records at {CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
