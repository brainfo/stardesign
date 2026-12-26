"""Final report: ranked shortlist, testable rules, controls, and literature references.

Every rule is computed from the scored archive, so it can be checked against the
numbers. The LLM (if any) only adds an optional prose summary.
"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from .agents import periodic_unit
from .evidence import TABLE, evidence_lines, report_evidence
from .config import SEED_I_ID, SEED_II_ID, RunConfig
from .llm import LLMRouter
from .models import Module
from .config import TBA15_SEQ, TBA29_CORE, Physics, load_calibration
from .pool import multivalent_references, overlap_identity
from .truncation import learn_trim_cost

PLATEAU = 0.05  # score units; lengths within this of the best are "equally good" for the model

CAVEATS = [
    "Scores are an ideal-chain ranking index (log10 scale), not predicted Kd values: real effective "
    "molarities are much lower than the Gaussian-chain estimate, and the model cannot reproduce "
    "non-monotonic length effects.",
    "ViennaRNA does not model G-quadruplexes or K+ dependence. Fold interference is measured as a change "
    "in the pairing state of each module's core, which is a proxy for lost quadruplex folding.",
    "Module Kd priors come from different labs, buffers and assay formats in the pool; a better prior does "
    "not guarantee a better module in your assay. Exosite assignment is inferred from sequence similarity "
    "to TBA15 / TBA29, not from epitope mapping.",
    "Linker rise per nucleotide, Kuhn length and the exosite distance are literature-range assumptions; "
    "the benchmark sweeps them.",
    "The reported score range is built from each module's Kd values on record, widened to at least the assumed "
    "noise floor (Physics.kd_noise_floor_log10). The floor is an assumption, not a measurement: it sets the width "
    "of the range, never the ranking.",
    "AptaGraph records are merged from a local cache (python -m stardesign.aptagraph --refresh). Sources and "
    "licences differ per record; check `redistributable` before sharing derived data.",
    "Text marked LLM-written is unverified model output. The findings and numbers beside it are the source of truth.",
]


def _curve(archive: dict, first: str, second: str, unit: str) -> dict[int, float]:
    out = {}
    for e in archive.values():
        c = e["candidate"]
        if (c["first_id"], c["second_id"]) != (first, second):
            continue
        lk = c["linker"]
        if lk == "" or periodic_unit(lk) == unit:
            out[len(lk)] = e["card"]["score"]
    return dict(sorted(out.items()))


def _shortlist(entries: list[dict], n: int, reg: dict[str, Module]) -> list[dict]:
    """Best design per unordered module pair first (diverse), then fill with the next best.

    Each entry lists the runner-up linkers of the same ordered pair so a lab can run a small sweep.
    """
    chosen, seen_seq, seen_pair = [], set(), set()
    for diverse in (True, False):
        for e in entries:
            c, cand = e["card"], e["candidate"]
            pair = frozenset((cand["first_id"], cand["second_id"]))
            if c["seq"] in seen_seq or (diverse and pair in seen_pair) or len(chosen) == n:
                continue
            seen_seq.add(c["seq"])
            seen_pair.add(pair)
            chosen.append(e)
    out = []
    for e in chosen:
        c, cand = e["card"], e["candidate"]
        mods = [reg[cand["first_id"]], reg[cand["second_id"]]]
        runners = [(x["candidate"]["linker"], x["card"]["score"]) for x in entries
                   if (x["candidate"]["first_id"], x["candidate"]["second_id"]) == (cand["first_id"], cand["second_id"])
                   and x["candidate"]["linker"] != cand["linker"]][:3]
        cautions = []
        for m in mods:
            if m.source == "agent":
                cautions.append(f"{m.id}: agent-proposed, unvalidated")
            elif m.exosite == "unknown":
                i15, i29 = overlap_identity(m.seq, TBA15_SEQ), overlap_identity(m.seq, TBA29_CORE)
                partner = mods[1] if m is mods[0] else mods[0]
                doubt = ""
                if partner.exosite in ("I", "II"):
                    same, other = (i15, i29) if partner.exosite == "I" else (i29, i15)
                    if same > other:
                        doubt = f"; it resembles the partner's exosite ({partner.exosite}) more than the other, so bivalency is doubtful"
                cautions.append(f"{m.id}: epitope unknown (identity to TBA15 {i15:.2f}, to TBA29 core {i29:.2f}){doubt}; "
                                "assign it by competition with TBA15 and TBA29 first")
            if m.kd_nM is None:
                cautions.append(f"{m.id}: no measured Kd prior")
            if m.note and m.source != "agent":
                cautions.append(f"{m.id}: {m.note}")
        out.append({
            "rank": len(out) + 1, "key": c["key"], "first": cand["first_id"], "second": cand["second_id"],
            "first_exosite": mods[0].exosite, "second_exosite": mods[1].exosite,
            "first_kd_nM": mods[0].kd_nM, "second_kd_nM": mods[1].kd_nM,
            "linker": cand["linker"], "linker_len": c["linker_len"], "sequence": c["seq"], "length": c["length"],
            "score": c["score"], "score_range": [c["score_lo"], c["score_hi"]],
            "pkd_ideal": c["pkd_ideal"], "gain_log10": c["gain_log10"],
            "integrity": [c["integrity_first"], c["integrity_second"]],
            "limiting_factors": [f["code"] for f in (e["findings"] or [])[:3]],
            "runner_up_linkers": [{"linker": lk, "score": sc} for lk, sc in runners],
            "provenance": {"found_in_round": e["round"], "action": e["kind"], "source": e["source"], "why": e["rationale"]},
            "cautions": cautions,
        })
    return out


def _rules(archive: dict, entries: list[dict], reg: dict[str, Module]) -> list[str]:
    """Rules computed on designs whose two exosites are both inferred (tier A); `entries` is sorted by score."""
    rules: list[str] = []
    entries = [e for e in entries if e["card"]["exosite_coverage"] == 1.0] or entries
    best = entries[0]["candidate"]
    unit = periodic_unit(best["linker"]) or "T"

    # R1: linker length for the best pair and the reference pair
    for first, second, label in ((best["first_id"], best["second_id"], "best pair"),
                                 (SEED_I_ID, SEED_II_ID, "reference pair")):
        curve = _curve(archive, first, second, unit)
        if len(curve) >= 3:
            n_best = max(curve, key=curve.get)
            plateau = [n for n, s in curve.items() if s >= curve[n_best] - PLATEAU]
            rules.append(
                f"Linker length ({label} {first}->{second}, poly-{unit}): model optimum {n_best} nt; "
                f"{min(plateau)}-{max(plateau)} nt scores within {PLATEAU} of the best. "
                f"Test {n_best} nt first, then {max(0, n_best - 3)} and {n_best + 3} nt to check the optimum is real "
                f"(tried {len(curve)} lengths between {min(curve)} and {max(curve)} nt).")

    # R2: orientation, compared on exosite order and only where both orders were scored with the same linker
    diffs = []
    for e in archive.values():
        c = e["candidate"]
        twin = archive.get(f"{c['second_id']}|{c['first_id']}|{c['linker']}")
        if twin and reg[c["first_id"]].exosite == "I" and reg[c["second_id"]].exosite == "II":
            diffs.append((e["card"]["score"] - twin["card"]["score"], c, twin))
    if diffs:
        vals = [d[0] for d in diffs]
        big = max(diffs, key=lambda d: abs(d[0]))
        why = ", ".join(f["code"] for f in (big[1] and (archive[big[1]["first_id"] + "|" + big[1]["second_id"] + "|" + big[1]["linker"]]["findings"] or [])[:2]))
        rules.append(
            f"Orientation: across {len(diffs)} matched exosite-I/II pairs, putting the exosite-I module at the 5' end changes the "
            f"score by {statistics.mean(vals) + 0.0:+.3f} on average (median {statistics.median(vals):+.3f}; "
            f"{sum(abs(v) > 0.1 for v in vals)} differ by more than 0.1). Largest effect: "
            f"{big[1]['first_id']}->{big[1]['second_id']} vs the reverse with {'linker ' + big[1]['linker'] if big[1]['linker'] else 'no linker'} "
            f"({big[0]:+.3f}{'; flags on the I-first order: ' + why if why else ''}). Test both orders for the top pair.")

    # R3: module swaps (driven largely by the pool Kd prior)
    by_pair_best: dict[tuple[str, str], float] = defaultdict(lambda: -1e9)
    for e in archive.values():
        c = e["candidate"]
        by_pair_best[(c["first_id"], c["second_id"])] = max(by_pair_best[(c["first_id"], c["second_id"])], e["card"]["score"])
    ref = by_pair_best.get((SEED_I_ID, SEED_II_ID))
    if ref is not None and (best["first_id"], best["second_id"]) not in ((SEED_I_ID, SEED_II_ID), (SEED_II_ID, SEED_I_ID)):
        mods = [reg[best["first_id"]], reg[best["second_id"]]]
        rules.append(
            f"Module choice: {best['first_id']} + {best['second_id']} scores "
            f"{entries[0]['card']['score'] - ref:+.2f} above the TBA15 + TBA29 reference at their best linkers. "
            "This gain comes mainly from the pool's monomer Kd prior "
            + ", ".join(f"{m.id} {m.kd_nM:g} nM" if m.kd_nM is not None else f"{m.id} no prior" for m in mods)
            + " (different labs/assays), so test the monomers side by side before trusting it.")

    # R3b: is the top design distinguishable from the rest given Kd-prior noise?
    top = entries[0]["card"]
    tied = [e["card"]["key"] for e in entries[1:] if e["card"]["score_hi"] >= top["score_lo"] and e["card"]["score"] >= top["score"] - 0.5]
    rules.append(
        f"Prior noise: the top design scores {top['score']:.2f} (range {top['score_lo']:.2f} to {top['score_hi']:.2f}). "
        f"{len(tied)} other scored designs lie within 0.5 of it and overlap that range, so the order among them is not "
        "resolved by the Kd priors; choose among them on cautions and ease of synthesis, and let the experiment decide.")

    # R3c: trimming, with the evidence behind its prior
    ev = learn_trim_cost(reg)
    trims = [e for e in entries[:20] if e["kind"] == "trim_module"]
    rules.append(
        f"Trimming: {ev.n} measured truncations in the pool give a median Kd cost of {ev.cost_log10_per_nt:.2f} log10 per "
        f"nucleotide removed (range {ev.low:.2f} to {ev.high:.2f}), i.e. x{10 ** ev.cost_log10_per_nt:.1f} per nt typically but up to "
        f"x{10 ** ev.high:.1f} per nt. " + (f"{len(trims)} trimmed designs rank in the top 20; verify each trim with its parent." if trims
        else "No trimmed design reached the top 20: the expected loss outweighs the interference it relieves."))

    # R4: interference across everything scored
    codes = Counter(f["code"] for e in archive.values() for f in (e["findings"] or []))
    n = len(archive)
    for code, text in (("CROSS_PAIRING", "form direct base pairs between the two modules"),
                       ("LINKER_STRUCTURED", "have a base-paired (structured) linker"),
                       ("G4_REGISTER_RISK", "contain G-runs at junctions or in the linker that can mis-register a quadruplex"),
                       ("SELF_COMPLEMENTARY", "are palindromic or self-dimerising"),
                       ("MODULE_DISRUPTED_FIRST", "disturb the 5' module's core"),
                       ("MODULE_DISRUPTED_SECOND", "disturb the 3' module's core")):
        if codes[code]:
            rules.append(f"Interference: {codes[code]} of {n} scored designs {text}; avoid or test them last.")
    if not any(codes[c] for c in ("CROSS_PAIRING", "LINKER_STRUCTURED", "G4_REGISTER_RISK", "SELF_COMPLEMENTARY",
                                  "MODULE_DISRUPTED_FIRST", "MODULE_DISRUPTED_SECOND")):
        rules.append("Interference: none of the scored designs triggered a fold-interference flag; the ranking is "
                     "therefore driven by linker geometry and the module Kd priors.")
    return rules


def build_report(state: dict, cfg: RunConfig, reg: dict[str, Module], llm: LLMRouter) -> dict:
    archive = state["archive"]
    entries = sorted(archive.values(), key=lambda e: -e["card"]["score"])
    tier_a = [e for e in entries if e["card"]["exosite_coverage"] == 1.0] or entries
    tier_b = [e for e in entries if e["card"]["exosite_coverage"] == 0.5]
    report = {
        "summary": {
            "rounds_run": state["round"] + 1, "n_scored": len(archive), "best_key": tier_a[0]["card"]["key"],
            "best_score": tier_a[0]["card"]["score"],
            "best_exploratory_key": tier_b[0]["card"]["key"] if tier_b else None, "stop_reason": state.get("stop_reason") or "converged",
            "llm_used": llm.enabled,
        },
        "shortlist": _shortlist(tier_a, cfg.shortlist_size, reg),
        "exploratory_shortlist": _shortlist(tier_b, 5, reg),
        "rules": _rules(archive, entries, reg),
        "controls": [
            "TBA15 alone and TBA29 alone (monomer baselines for the avidity gain).",
            "The reference construct with no linker, to confirm that a linker is needed at all.",
            "A counter-screen against unrelated proteins (the lab-in-the-loop aptamer study used myoglobin and HER2): it found "
            "G-quadruplex sequences were 97% of the cross-reactive binders it saw, so G4-rich designs need a specificity check.",
            "For each shortlisted design, the same construct with one module's G-tracts scrambled, to confirm both "
            "exosites contribute (bivalency) rather than one module carrying the binding.",
        ],
        "agent_proposed_modules": [m.model_dump() for m in reg.values() if m.source == "agent"],
        "literature_multivalent_references": [
            {"id": m.id, "name": m.name, "recorded_sequence": m.seq, "construct_kd_nM": m.construct_kd_nM, "source_doi": m.source}
            for m in multivalent_references(reg)],
        "distance_estimate": {
            "mode": cfg.geometry,  # "prior" or "calibrated"
            "used_gap_nm": [cfg.physics.exosite_distance_nm, max(cfg.physics.exosite_distance_nm, cfg.physics.exosite_distance_max_nm)],
            "prior_gap_nm": [Physics().exosite_distance_nm, Physics().exosite_distance_max_nm],
            "calibration": load_calibration(),  # fitted effective bridging distance, or None if not yet fitted
        },
        "trim_evidence": {"n_pairs": learn_trim_cost(reg).n, "median_cost_log10_per_nt": learn_trim_cost(reg).cost_log10_per_nt,
                          "low": learn_trim_cost(reg).low, "high": learn_trim_cost(reg).high,
                          "pairs": [p for p in learn_trim_cost(reg).pairs if 0 < p["trim_5"] + p["trim_3"] <= 4]},
        "kd_prior_noise": {
            "assumed_floor_log10": cfg.physics.kd_noise_floor_log10,
            "modules_with_distinct_values": [{"id": m.id, "values_nM": m.kd_values_nM, "spread_log10": m.kd_spread_log10}
                                             for m in reg.values() if len(m.kd_values_nM) > 1 and m.kd_spread_log10 > 0]},
        "caveats": CAVEATS,
        "trace": state["trace"],
        "notes": state.get("notes", []),
    }
    if cfg.evidence_table is not None or cfg.evidence_policy is not None or TABLE.is_file():
        report["table_evidence"] = report_evidence(cfg.evidence_table or TABLE, cfg.evidence_policy, llm.reporter)
    if llm.enabled:
        context = f"Top designs: {[(s['key'], s['score']) for s in report['shortlist'][:5]]}. Rules: {report['rules']}"
        if "table_evidence" in report:
            context += ("\nSupplementary table coverage (counts of published records): "
                        + str(report["table_evidence"]["counts"])
                        + ". These counts describe the source table. No shortlisted candidate has been matched to a measurement here.")
        text = llm.reporter.chat("You summarise aptamer design results for bench scientists in <=120 words. Use only the "
                        "numbers given; do not claim measured affinities.", context)
        if text:
            report["llm_summary"] = text.strip()
    # accounting last, so the summary-paragraph call above is counted too
    report["summary"].update({"llm_calls": llm.calls, "llm_calls_by_role": llm.calls_by_role(), "llm_models": llm.models_used()})
    return report


def render_markdown(report: dict) -> str:
    s = report["summary"]
    L = ["# Bivalent thrombin aptamer design report", "",
         f"Rounds: {s['rounds_run']} | designs scored: {s['n_scored']} | stopped: {s['stop_reason']} | "
         f"LLM: {('yes (' + '; '.join(f'{r}: {', '.join(m)}' for r, m in s.get('llm_models', {}).items()) + ')') if s['llm_used'] and s.get('llm_models') else 'yes' if s['llm_used'] else 'no (deterministic policies)'}", "",
         "## Ranked shortlist (both exosites inferred from sequence similarity)", "",
         "| # | 5' module | 3' module | linker | nt | score [range] | limiting factors | action (round) | cautions |", "|---|---|---|---|---|---|---|---|---|"]
    for r in report["shortlist"]:
        L.append(f"| {r['rank']} | {r['first']} | {r['second']} | {r['linker'] or '-'} | {r['length']} | {r['score']:.2f} [{r['score_range'][0]:.2f}, {r['score_range'][1]:.2f}] | "
                 f"{', '.join(r['limiting_factors']) or '-'} | {r['provenance']['action']} ({r['provenance']['found_in_round']}) | "
                 f"{'; '.join(r['cautions']) or '-'} |")
    if report["exploratory_shortlist"]:
        L += ["", "## Exploratory designs (one module's exosite is unknown)", "",
              "Scored with half the avidity term. These rank high on strong monomer Kd priors; assign the unknown module's "
              "exosite experimentally (competition with TBA15 and TBA29) before building them.", "",
              "| # | 5' module | 3' module | linker | nt | score [range] | cautions |", "|---|---|---|---|---|---|---|"]
        for r in report["exploratory_shortlist"]:
            L.append(f"| {r['rank']} | {r['first']} | {r['second']} | {r['linker'] or '-'} | {r['length']} | {r['score']:.2f} "
                     f"[{r['score_range'][0]:.2f}, {r['score_range'][1]:.2f}] | {'; '.join(r['cautions']) or '-'} |")
    L += ["", "## Rules to test", ""] + [f"- {x}" for x in report["rules"]]
    L += ["", "## Controls", ""] + [f"- {x}" for x in report["controls"]]
    if report["agent_proposed_modules"]:
        L += ["", "## Agent-proposed modules (unvalidated)", ""] + [f"- {m['id']}: {m['seq']} ({m['note']})" for m in report["agent_proposed_modules"]]
    L += ["", "## Literature multivalent constructs in the pool (comparison only)", "",
          "Recorded sequences may be partial; the Kd belongs to the whole construct.", ""]
    L += [f"- {m['name']}: {m['construct_kd_nM']} nM, {m['source_doi']}" for m in report["literature_multivalent_references"]
          if m["construct_kd_nM"] is not None]
    if "llm_summary" in report:
        L += ["", "## LLM summary (LLM-written, unverified)", "", report["llm_summary"]]
    L += ["", "## Per-round diagnosis", ""]
    for t in report["trace"]:
        tag = " *(LLM-written, unverified)*" if t.get("explanation_source") == "llm" else ""
        L.append(f"- Round {t['round']}: best {t['best_key']} ({t['best_score']:.3f}); limiting factor {t['limiting_factor']}. {t['explanation']}{tag}")
    te, kn = report["trim_evidence"], report["kd_prior_noise"]
    L += ["", "## Evidence behind the trim and noise assumptions", "",
          f"- Truncation pairs (<=4 nt trimmed): {te['n_pairs']}; median cost {te['median_cost_log10_per_nt']:.2f} log10/nt.",
          *[f"  - {p['parent']} -> {p['child']} (-{p['trim_5']} nt 5', -{p['trim_3']} nt 3'): Kd {p['parent_kd_nM']:.3g} -> {p['child_kd_nM']:.3g} nM" for p in te["pairs"]],
          f"- Aptamers with two or more distinct Kd values on record: {len(kn['modules_with_distinct_values'])} "
          + (", ".join(f"{m['id']} {m['values_nM']}" for m in kn["modules_with_distinct_values"]) or "none")
          + f". Too few to estimate noise, so the score range assumes a floor of {kn['assumed_floor_log10']} log10."]
    if "table_evidence" in report:
        L += ["", "## Supplementary table evidence", ""] + [f"- {line}" for line in evidence_lines(report["table_evidence"])]
    L += ["", "## Caveats", ""] + [f"- {c}" for c in report["caveats"]]
    return "\n".join(L) + "\n"
