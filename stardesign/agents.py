"""Agent policies: seed assembler, reviser, and the LLM proposal validator.

Each policy has a deterministic heuristic core. If an LLM is available it may add
more proposals (tagged source="llm"); those are validated against the registry and
capped, never trusted blindly.
"""
from __future__ import annotations

from collections import defaultdict

from pydantic import ValidationError

from .config import SEED_I_ID, SEED_II_ID, TBA15_SEQ, TBA29_CORE, Physics, RunConfig
from .avidity import optimal_linker_nt
from .models import Candidate, Module, Proposal
from .pool import classify_exosite, overlap_identity, usable_modules
from .truncation import learn_trim_cost, trim_variants

LINKER_UNITS = ("T", "A", "TTA", "TA", "TTTA")  # alternative linker compositions to explore
MAX_LLM_PROPOSALS = 6


# --------------------------------------------------------------------------- helpers
def linker_of(unit: str, n: int) -> str:
    return (unit * n)[:n] if unit else ""


def periodic_unit(linker: str) -> str | None:
    """Smallest repeating unit (<=4 nt, >=1.5 repeats) of a linker, else None.

    Short linkers (<=2 nt) are their own unit. A truncated last repeat is allowed,
    so "TTATT" has unit "TTA".
    """
    n = len(linker)
    if n == 0:
        return None
    for k in range(1, min(4, max(1, (2 * n) // 3)) + 1):
        if linker_of(linker[:k], n) == linker:
            return linker[:k]
    return linker if n <= 2 else None


def core_window(seq: str, ref: str) -> str:
    """The window of `seq` that best matches `ref`; used to avoid proposing near-duplicate modules."""
    if len(seq) <= len(ref):
        return seq
    best, arg = -1, 0
    for i in range(len(seq) - len(ref) + 1):
        m = sum(a == b for a, b in zip(seq[i:i + len(ref)], ref))
        if m > best:
            best, arg = m, i
    return seq[arg:arg + len(ref)]


def diverse_alternatives(registry: dict[str, Module], exosite: str, exclude: set[str], n: int) -> list[Module]:
    """Best-Kd modules for an exosite whose core windows differ from one another."""
    ref = TBA15_SEQ if exosite == "I" else TBA29_CORE
    seen = {core_window(registry[e].seq, ref) for e in exclude if e in registry}
    out: list[Module] = []
    for m in usable_modules(registry, exosite):
        if m.id in exclude:
            continue
        w = core_window(m.seq, ref)
        if w in seen:
            continue
        seen.add(w)
        out.append(m)
        if len(out) == n:
            break
    return out


# --------------------------------------------------------------------------- seeding
def seed_proposals(registry: dict[str, Module], cfg: RunConfig) -> list[Proposal]:
    props: list[Proposal] = []
    unit = cfg.seed_linker_unit
    for first, second in ((SEED_I_ID, SEED_II_ID), (SEED_II_ID, SEED_I_ID)):
        for n in cfg.seed_lengths:
            props.append(Proposal(
                candidate=Candidate(first_id=first, second_id=second, linker=linker_of(unit, n)),
                kind="seed",
                rationale=f"reference pair {first}->{second}, poly-{unit} x{n} (coarse length scan)"))
    alt_i = diverse_alternatives(registry, "I", {SEED_I_ID}, cfg.n_alt_modules)
    alt_ii = diverse_alternatives(registry, "II", {SEED_II_ID}, cfg.n_alt_modules)
    ref_nt = optimal_linker_nt(cfg.physics)  # the model's own optimum for the allowed exosite gap, not a fixed number
    ref = linker_of(unit, ref_nt)
    pairs = [(a.id, SEED_II_ID) for a in alt_i] + [(SEED_I_ID, b.id) for b in alt_ii] \
        + [(a.id, b.id) for a in alt_i for b in alt_ii]
    for first, second in pairs:
        props.append(Proposal(
            candidate=Candidate(first_id=first, second_id=second, linker=ref),
            kind="swap_module",
            rationale=f"pool module combination {first}+{second} at poly-{unit} x{ref_nt}, the ideal-chain optimum for the allowed gap"))
    # Exploratory: strongest-Kd pool aptamers whose epitope is unknown. Paired with the reference of
    # either exosite they test the hypothesis "this module binds the other exosite" (coverage 0.5).
    unknown = sorted((m for m in registry.values() if m.usable and m.exosite == "unknown" and m.kd_nM is not None
                      and "suggests a reference aptamer" not in m.note and len(m.seq) <= 45),
                     key=lambda m: m.kd_nM)[: cfg.n_unknown_modules]
    for m in unknown:
        for ref_id in (SEED_I_ID, SEED_II_ID):
            props.append(Proposal(
                candidate=Candidate(first_id=ref_id, second_id=m.id, linker=ref), kind="swap_module",
                rationale=f"exploratory: {m.id} (pool Kd {m.kd_nM:g} nM, epitope unknown) as the partner of {ref_id}"))
    return props


# --------------------------------------------------------------------------- reviser
def _lineages(archive: dict[str, dict]) -> dict[tuple[str, str, str], dict[int, dict]]:
    """Group scored candidates into (first, second, unit) -> {linker_len: entry} curves."""
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in archive.values():
        c = e["candidate"]
        by_pair[(c["first_id"], c["second_id"])].append(e)
    out: dict[tuple[str, str, str], dict[int, dict]] = {}
    for (a, b), entries in by_pair.items():
        units = {periodic_unit(e["candidate"]["linker"]) for e in entries if e["candidate"]["linker"]}
        for u in units:
            if u is None:
                continue
            curve = {}
            for e in entries:
                lk = e["candidate"]["linker"]
                if lk == "" or periodic_unit(lk) == u:
                    curve[len(lk)] = e
            out[(a, b, u)] = curve
    return out


def _length_steps(curve: dict[int, dict], lo: int, hi: int) -> list[tuple[int, str]]:
    """Bracketed refinement of the best length on a curve; returns (length, why)."""
    lens = sorted(curve)
    best = max(lens, key=lambda n: curve[n]["card"]["score"])
    i = lens.index(best)
    want: dict[int, str] = {}
    left = lens[i - 1] if i > 0 else None
    right = lens[i + 1] if i < len(lens) - 1 else None
    for nb in (left, right):
        if nb is not None and abs(best - nb) > 1:
            want[(best + nb) // 2] = f"bisect between best {best} nt and tried {nb} nt"
    if left is None and best > lo:
        want[max(lo, best - 3)] = f"best {best} nt is the shortest tried; extend downward"
    if right is None and best < hi:
        want[min(hi, best + 3)] = f"best {best} nt is the longest tried; extend upward"
    for nb in (best - 1, best + 1):
        if lo <= nb <= hi and nb not in lens:
            want.setdefault(nb, f"neighbour of best {best} nt")
    return [(n, why) for n, why in sorted(want.items()) if lo <= n <= hi and n not in curve]


def revise(archive: dict[str, dict], registry: dict[str, Module], cfg: RunConfig,
           rnd: int, p: Physics) -> tuple[list[Proposal], dict[str, Module]]:
    """Heuristic reviser. Returns proposals and any new (trimmed) modules they refer to."""
    lin = _lineages(archive)
    ev = learn_trim_cost(registry)
    new_mods: dict[str, Module] = {}
    ranked = sorted(lin.items(), key=lambda kv: -max(e["card"]["score"] for e in kv[1].values()))
    props: list[Proposal] = []
    for (first, second, unit), curve in ranked[: cfg.top_k_diagnose]:
        best_n = max(curve, key=lambda n: curve[n]["card"]["score"])
        best = curve[best_n]
        parent = best["card"]["key"]
        suggests = {s for f in best.get("findings", []) for s in f["suggests"]}

        for n, why in _length_steps(curve, p.min_linker_nt, p.max_linker_nt):
            props.append(Proposal(candidate=Candidate(first_id=first, second_id=second, linker=linker_of(unit, n)),
                                  kind="linker_length", parent=parent, rationale=f"{first}->{second} poly-{unit}: {why}"))

        explore = rnd >= 1
        if explore or "change_linker_composition" in suggests:
            for u in [u for u in LINKER_UNITS if u != unit][:2]:
                props.append(Proposal(candidate=Candidate(first_id=first, second_id=second, linker=linker_of(u, best_n)),
                                      kind="linker_composition", parent=parent,
                                      rationale=f"try {u}-repeat linker at {best_n} nt to relieve "
                                                f"{', '.join(sorted(suggests)) or 'exploration'}"))
        if explore or "swap_orientation" in suggests:
            props.append(Proposal(candidate=Candidate(first_id=second, second_id=first, linker=linker_of(unit, best_n)),
                                  kind="orientation", parent=parent,
                                  rationale=f"reverse module order ({second}->{first}) at {best_n} nt"))
        if explore or "swap_module" in suggests:
            for exo, mid, slot in ((registry[first].exosite, first, "first"), (registry[second].exosite, second, "second")):
                if exo not in ("I", "II"):
                    continue
                for alt in diverse_alternatives(registry, exo, {mid}, 2):
                    a, b = (alt.id, second) if slot == "first" else (first, alt.id)
                    props.append(Proposal(candidate=Candidate(first_id=a, second_id=b, linker=linker_of(unit, best_n)),
                                          kind="swap_module", parent=parent,
                                          rationale=f"replace {mid} (exosite {exo}) with {alt.id} "
                                                    f"(pool Kd {alt.kd_nM if alt.kd_nM is not None else 'n/a'} nM)"))
        if explore or "trim_module" in suggests:
            for slot, mid in (("first", first), ("second", second)):
                for v in trim_variants(registry[mid], registry, ev):
                    a, b = (v.id, second) if slot == "first" else (first, v.id)
                    if v.id not in registry:
                        new_mods[v.id] = v
                    what = v.note if v.source == "agent" else f"measured truncation, pool Kd {v.kd_nM:g} nM"
                    props.append(Proposal(candidate=Candidate(first_id=a, second_id=b, linker=linker_of(unit, best_n)),
                                          kind="trim_module", parent=parent, rationale=f"trim {mid} -> {v.id}: {what}"))
    return props, new_mods


# --------------------------------------------------------------------------- LLM proposals
SYSTEM_DESIGNER = (
    "You are a nucleic-acid aptamer design agent. Goal: a bivalent DNA aptamer for human thrombin joining "
    "ONE exosite-I module (TBA15-like, fibrinogen site) and ONE exosite-II module (TBA29/HD22-like, heparin site) "
    "through a short ssDNA linker. Reuse module ids from the pool list when possible. You may propose new "
    "module sequences; they will be checked by sequence similarity and flagged as unvalidated."
)


def _validate_llm(obj: dict, registry: dict[str, Module], p: Physics) -> tuple[list[Proposal], dict[str, Module], list[str]]:
    """Turn an LLM JSON reply into validated proposals. Returns (proposals, new_modules, rejections).

    A new module whose id is already taken by a *different* sequence (another model, or an earlier round) is
    renamed, and this reply's proposals follow the rename, so one model's module never stands in for another's.
    """
    new_mods: dict[str, Module] = {}
    rename: dict[str, str] = {}
    rejects: list[str] = []
    for nm in obj.get("new_modules", [])[:3]:
        try:
            seq = str(nm["seq"]).upper().replace("U", "T")
            exo, ident = classify_exosite(seq)
            claimed = nm.get("exosite")
            note = "agent-proposed; unvalidated"
            if claimed in ("I", "II") and claimed != exo:
                note += f"; claimed exosite {claimed} not supported by similarity (best match {exo}, identity {ident:.2f})"
            mod = Module(id=f"agent:{str(nm['id'])[:20]}", name=str(nm["id"])[:30], seq=seq, exosite=exo,
                         exosite_identity=round(ident, 3), kd_nM=None, source="agent", note=note)
            wanted, k = mod.id, 2
            while mod.id in registry and registry[mod.id].seq != mod.seq:  # id taken by a different sequence
                mod = mod.model_copy(update={"id": f"{wanted}~{k}"})
                k += 1
            if mod.id != wanted:
                rename[wanted] = mod.id
            if mod.id not in registry:
                new_mods[mod.id] = mod
        except (KeyError, ValueError, ValidationError, TypeError) as e:
            rejects.append(f"new module rejected: {e}")
    known = set(registry) | set(new_mods)
    props: list[Proposal] = []
    for pr in obj.get("proposals", [])[:MAX_LLM_PROPOSALS]:
        try:
            linker = str(pr.get("linker", "")).upper().replace("U", "T")
            if len(linker) > p.max_linker_nt:
                raise ValueError(f"linker longer than {p.max_linker_nt} nt")
            a, b = rename.get(pr["first_id"], pr["first_id"]), rename.get(pr["second_id"], pr["second_id"])
            if a not in known or b not in known:
                raise KeyError(f"unknown module id in ({a}, {b})")
            mods = [new_mods.get(x) or registry[x] for x in (a, b)]
            if not all(m.usable for m in mods):
                raise ValueError("unusable module")
            props.append(Proposal(candidate=Candidate(first_id=a, second_id=b, linker=linker), kind="llm",
                                  source="llm", rationale=str(pr.get("rationale", ""))[:300]))
        except (KeyError, ValueError, ValidationError, TypeError) as e:
            rejects.append(f"proposal rejected: {e}")
    return props, new_mods, rejects


def llm_proposals(llms, registry: dict[str, Module], archive: dict[str, dict], p: Physics,
                  rnd: int) -> tuple[list[Proposal], dict[str, Module], list[str]]:
    """Ask one model, or several, for designs. `llms` is one LLM-like object or a list of them.

    With several models every one is asked the same question; the validated proposals are merged
    (duplicates dropped) and each rationale is tagged with the model that made it.
    """
    llms = list(llms) if isinstance(llms, (list, tuple)) else [llms]
    llms = [l for l in llms if l.enabled]
    if not llms:
        return [], {}, []
    pool = {exo: [f"{m.id} len={len(m.seq)} Kd={m.kd_nM if m.kd_nM is not None else 'n/a'}nM seq={m.seq}"
                  for m in usable_modules(registry, exo)[:8]] for exo in ("I", "II")}
    top = sorted(archive.values(), key=lambda e: -e["card"]["score"])[:6]
    state = [{"key": e["card"]["key"], "score": e["card"]["score"],
              "limiting": [f["code"] for f in e.get("findings", [])[:3]]} for e in top]
    user = (f"Round {rnd}. Pool modules by exosite:\n{pool}\n\nBest designs so far (score = ideal-chain pKd index, higher is better):\n{state}\n\n"
            'Propose up to 6 new designs as {"proposals":[{"first_id":..,"second_id":..,"linker":"ACGT string, 0-40 nt",'
            '"rationale":..}],"new_modules":[{"id":..,"seq":..,"exosite":"I|II","rationale":..}]}. '
            "Prefer designs that address the limiting factors; avoid G-runs in linkers.")
    props: list[Proposal] = []
    new_mods: dict[str, Module] = {}
    rejects: list[str] = []
    seen = {e["candidate"]["first_id"] + "|" + e["candidate"]["second_id"] + "|" + e["candidate"]["linker"] for e in archive.values()}
    for llm in llms:
        obj = llm.json(SYSTEM_DESIGNER, user)
        tag = f"[{llm.model}] "  # the model is resolved by the call above
        if obj is None:
            rejects.append(f"{tag}llm unavailable: {llm.last_error}")
            continue
        got, mods, rej = _validate_llm(obj, {**registry, **new_mods}, p)  # earlier models' new modules count as taken ids
        new_mods.update(mods)
        rejects += [tag + r for r in rej]
        for pr in got:
            if pr.candidate.key not in seen:
                seen.add(pr.candidate.key)
                pr.rationale = tag + pr.rationale
                props.append(pr)
    return props, new_mods, rejects


def explain_design(llm, top: dict, findings: list[dict], gap_text: str) -> dict:
    """Plain-language explanation of the best design. The LLM only explains; the findings are deterministic.

    `gap_text` is the exosite gap actually in force (e.g. "5 to 7 nm"), so the model judges the tether against the right distance.
    """
    c = top["card"]
    fallback = (f"Best so far: {c['key']} (score {c['score']:.2f}, {c['linker_len']} nt linker). "
                + (" ".join(f["detail"] for f in findings[:2]) if findings else "No interference flagged."))
    text = llm.chat(
        "You are a diagnostic agent for aptamer design. In <=60 words, explain in plain language where the "
        "fragments interfere and what limits this design. Use only the numbers given. Direction of each "
        "number: cross-pairing and linker pairing are better when LOW (low means no interference, never a "
        f"limitation); integrity is better when near 1; tether RMS is best near the exosite gap ({gap_text}). "
        "If no findings are listed, say nothing is flagged.",
        f"Candidate {c['key']}; integrity first/second {c['integrity_first']}/{c['integrity_second']}; "
        f"cross-pairing {c['cross_pairing']}; linker paired {c['linker_paired']}; "
        f"tether RMS {c['rms_nm']} nm; findings: {[f['detail'] for f in findings[:4]]}")
    if text:
        return {"explanation": text.strip(), "explanation_source": "llm", "explanation_model": llm.model}
    return {"explanation": fallback, "explanation_source": "template"}
