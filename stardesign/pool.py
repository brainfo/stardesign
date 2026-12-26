"""Load the thrombin aptamer pool and turn it into a registry of usable modules.

The pool (Aptabase / AptaNexus derived) has no epitope annotation, so exosite
assignment is *inferred* from similarity to the two reference aptamers. Monomer
Kd values come from many labs and assays; they are a prior, not a ground truth.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import (
    POOL_PARQUET,
    SEED_I_ID,
    SEED_II_ID,
    TBA15_SEQ,
    TBA29_CORE,
    TBA29_SEQ,
)
from .aptagraph import KD_QUALIFIERS
from .models import Module

# 13/15 matches to TBA15; 18/21 to the TBA29 G4 core. A looser I threshold admits
# G-rich SELEX clones by chance.
MIN_IDENTITY = {"I": 0.86, "II": 0.85}
MIN_ARM_NT = 12
REFERENCE_NAME = re.compile(r"^(HD1|HD22|TBA\d*|thrombin \(\d+mer\))$", re.I)
# modification_text values that are notes, not chemistry. Anything else (e.g. "ACTGCATCTAKATT...") lists
# non-natural bases whose letters canonical_seq has replaced, so is_modified alone is not enough.
NON_CHEMICAL_MOD_TEXT = {"", "Not applicable", "The aptamer was truncated"}
MULTIVALENT_TITLE = re.compile(r"multivalent|bivalent|divalent|dimer|concatenat", re.I)


def load_pool(path: Path = POOL_PARQUET) -> pd.DataFrame:
    return pd.read_parquet(path)


def overlap_identity(seq: str, ref: str) -> float:
    """Best ungapped overlap of `ref` against `seq`: matches / len(ref).

    Dividing by len(ref) penalises seqs that only cover part of the reference.
    """
    best = 0
    for off in range(-(len(ref) - 1), len(seq)):
        lo, hi = max(0, off), min(len(seq), off + len(ref))
        if hi <= lo:
            continue
        m = sum(seq[i] == ref[i - off] for i in range(lo, hi))
        best = max(best, m)
    return best / len(ref)


def classify_exosite(seq: str) -> tuple[str, float]:
    """Return (exosite, identity). 'unknown' if neither reference is matched."""
    i15 = overlap_identity(seq, TBA15_SEQ)
    i29 = overlap_identity(seq, TBA29_CORE)
    ok15, ok29 = i15 >= MIN_IDENTITY["I"], i29 >= MIN_IDENTITY["II"]
    if not (ok15 or ok29):
        return "unknown", max(i15, i29)
    if ok15 and (not ok29 or i15 >= i29):
        return "I", i15
    return "II", i29


def _common_arm(seqs: list[str], end: str) -> str | None:
    """Longest 5' prefix (or 3' suffix) shared by >=60% (and >=3) of `seqs`."""
    need = max(3, int(0.6 * len(seqs)))
    for k in range(30, MIN_ARM_NT - 1, -1):
        cut = [s[:k] if end == "5" else s[-k:] for s in seqs if len(s) > k + 8]
        if not cut:
            continue
        arm, n = Counter(cut).most_common(1)[0]
        if n >= need:
            return arm
    return None


def strip_constant_arms(df: pd.DataFrame) -> pd.Series:
    """Remove SELEX primer arms from long clones.

    Records that name their library primers (AptaGraph) are stripped exactly. For the rest,
    arms shared by most long clones of one paper (same DOI) are inferred.
    """
    out = df["canonical_seq"].copy()
    known = (df["primer_5"] != "") | (df["primer_3"] != "")
    for idx in df.index[known]:
        s, p5, p3 = out[idx], df.at[idx, "primer_5"], df.at[idx, "primer_3"]
        if p5 and s.startswith(p5):
            s = s[len(p5):]
        if p3 and s.endswith(p3):
            s = s[: len(s) - len(p3)]
        out[idx] = s
    rest = df[~known]
    for _, grp in rest.groupby("doi"):
        long_ = grp[grp["length"] >= 50]
        if len(long_) < 4:
            continue
        seqs = long_["canonical_seq"].tolist()
        a5, a3 = _common_arm(seqs, "5"), _common_arm(seqs, "3")
        for idx in long_.index:
            s = out[idx]
            if a5 and s.startswith(a5):
                s = s[len(a5):]
            if a3:
                for trim in range(0, 3):  # tolerate a 1-2 nt truncated arm
                    arm = a3[: len(a3) - trim]
                    if s.endswith(arm):
                        s = s[: len(s) - len(arm)]
                        break
            out[idx] = s
    return out


def _slug(name: object, fallback: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return fallback
    s = re.sub(r"[^A-Za-z0-9_.#-]+", "_", name.strip()).strip("_")
    return s or fallback


def _kd_key(rec: dict) -> float:
    """Identical values for one aptamer are one measurement mirrored between databases."""
    return round(rec["value_nM"], 4)


def unify(df: pd.DataFrame, extras: list[dict] | None) -> pd.DataFrame:
    """One row per aptamer from the parquet plus AptaGraph records (new aptamers and extra bindings)."""
    rows: dict[str, dict] = {}
    for r in df.itertuples(index=False):
        kd = []
        if pd.notna(r.value_nM) and r.qualifier in KD_QUALIFIERS and r.kd_suspect is not True:
            kd = [{"value_nM": float(r.value_nM), "doi": str(r.doi), "source_db": str(r.source_db)}]
        rows[r.aptamer_id] = {
            "aptamer_id": r.aptamer_id, "aptamer_name": r.aptamer_name, "canonical_seq": r.canonical_seq,
            "length": int(r.length), "chemistry": r.chemistry, "is_modified": bool(r.is_modified),
            "modification_text": tuple(r.modification_text), "titles": [str(r.title)], "doi": str(r.doi),
            "kd_records": kd, "primer_5": "", "primer_3": "", "origin": "parquet"}
    for e in extras or []:
        aid = e["aptamer_id"]
        kd, seen_kd = [], set()
        for b in e["bindings"]:
            if b.get("value_nM") and b.get("kind") == "Kd" and b.get("qualifier") in KD_QUALIFIERS and not b["kd_suspect"]:
                rec = {"value_nM": float(b["value_nM"]), "doi": b["doi"], "source_db": b["source_db"]}
                if _kd_key(rec) not in seen_kd:
                    seen_kd.add(_kd_key(rec))
                    kd.append(rec)
        titles = [b["title"] for b in e["bindings"] if b["title"]]
        if aid in rows:
            row = rows[aid]
            have = {_kd_key(k) for k in row["kd_records"]}
            for k in kd:
                if _kd_key(k) not in have:
                    row["kd_records"].append(k)
                    have.add(_kd_key(k))
            row["titles"] += [t for t in titles if t not in row["titles"]]
            row["primer_5"], row["primer_3"] = e["primer_5"], e["primer_3"]
        else:
            seq = e["canonical_seq"].upper().replace("U", "T")
            rows[aid] = {
                "aptamer_id": aid, "aptamer_name": e["names"][0] if e["names"] else None, "canonical_seq": seq,
                "length": len(seq), "chemistry": e["chemistry"], "is_modified": e["is_modified"],
                "modification_text": tuple(e["modification_text"]), "titles": titles or [""],
                "doi": next((b["doi"] for b in e["bindings"] if b["doi"]), ""),
                "kd_records": kd, "primer_5": e["primer_5"], "primer_3": e["primer_3"], "origin": "aptagraph"}
    u = pd.DataFrame(list(rows.values()))
    u["title"] = u["titles"].map("; ".join)
    return u


def _geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def build_registry(df: pd.DataFrame | None = None, extras: list[dict] | str | None = "auto") -> dict[str, Module]:
    """Registry of every pool aptamer as a Module. Unusable ones stay in, flagged.

    extras: AptaGraph records to merge ("auto" = the local cache if it exists, None = parquet only).
    """
    from .aptagraph import load_cache

    df = load_pool() if df is None else df
    extras = load_cache() if isinstance(extras, str) else extras
    u = unify(df, extras)
    trimmed = strip_constant_arms(u)
    name_counts = Counter(_slug(n, "") for n in u["aptamer_name"])
    registry: dict[str, Module] = {}
    seen_seq: dict[str, str] = {}

    for idx, row in u.iterrows():
        seq = str(trimmed[idx]).upper()
        reasons = []
        multivalent = bool(MULTIVALENT_TITLE.search(row["title"]))
        if multivalent:
            reasons.append("construct from a bi/multivalent-ligand paper; Kd is not a monomer value")
        if row["chemistry"] != "DNA":
            reasons.append("RNA")
        mod_text = "; ".join(row["modification_text"])
        if row["is_modified"] or mod_text not in NON_CHEMICAL_MOD_TEXT:
            reasons.append("chemically modified (non-natural bases in the source)")
        if not re.fullmatch(r"[ACGT]+", seq):
            reasons.append("non-ACGT")
        if not (12 <= len(seq) <= 60):
            reasons.append(f"trimmed length {len(seq)} outside 12-60")
        if not reasons and seq in seen_seq:
            reasons.append(f"duplicate of {seen_seq[seq]}")

        if seq == TBA15_SEQ:
            mid = SEED_I_ID
        elif seq == TBA29_SEQ:
            mid = SEED_II_ID
        else:
            slug = _slug(row["aptamer_name"], "")
            mid = slug if slug and name_counts[slug] == 1 and slug not in registry else row["aptamer_id"]
        if mid in registry:
            mid = row["aptamer_id"]

        kds = sorted(k["value_nM"] for k in row["kd_records"])
        extra_note = ""
        if reasons or not re.fullmatch(r"[ACGT]+", seq):
            exo, ident = "unknown", 0.0
            module_seq = seq if re.fullmatch(r"[ACGT]{8,80}", seq) else "ACGTACGT"  # placeholder, unusable
        else:
            exo, ident = classify_exosite(seq)
            module_seq = seq
            seen_seq[seq] = mid
            if exo == "unknown" and REFERENCE_NAME.match(str(row["aptamer_name"]).strip()):
                extra_note = (f"pool name '{row['aptamer_name']}' suggests a reference aptamer but the sequence is only "
                              f"{ident:.2f} identical to TBA15/TBA29; check the source before trusting its Kd")
        monomer_kds = [] if multivalent else kds
        registry[mid] = Module(
            id=mid,
            name=str(row["aptamer_name"]) if pd.notna(row["aptamer_name"]) else mid,
            seq=module_seq,
            exosite=exo,
            exosite_identity=round(ident, 3),
            kd_nM=_geomean(monomer_kds) if monomer_kds else None,
            kd_values_nM=monomer_kds,
            kd_spread_log10=round(math.log10(monomer_kds[-1] / monomer_kds[0]), 3) if len(monomer_kds) > 1 else 0.0,
            construct_kd_nM=_geomean(kds) if (multivalent and kds) else None,
            source=row["doi"],
            usable=not reasons,
            role="multivalent_reference" if multivalent else "monomer",
            note="; ".join(reasons) or extra_note,
        )
    return registry


def usable_modules(registry: dict[str, Module], exosite: str) -> list[Module]:
    """Usable modules for an exosite, best (lowest) pool Kd first; unmeasured last."""
    mods = [m for m in registry.values() if m.usable and m.exosite == exosite]
    return sorted(mods, key=lambda m: (m.kd_nM is None, m.kd_nM if m.kd_nM is not None else 0.0))


def multivalent_references(registry: dict[str, Module]) -> list[Module]:
    """Literature multivalent constructs in the pool, for comparison with agent designs."""
    return [m for m in registry.values() if m.role == "multivalent_reference"]


def pool_summary(registry: dict[str, Module]) -> dict:
    c = Counter((m.exosite, m.usable) for m in registry.values())
    return {f"{e}{'' if u else ' (unusable)'}": n for (e, u), n in sorted(c.items())}
