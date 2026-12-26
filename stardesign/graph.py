"""LangGraph: assemble -> score -> diagnose -> revise -> re-assemble, then finalize.

    START -> init -> assemble -> score -> diagnose --(continue)--> revise -> assemble ...
                        |                    |
                        +--(nothing new)-----+--(converged / max rounds)--> finalize -> END

Node roles
  init      load the pool, build the module registry (exosite I / II inferred by similarity)
  assemble  the assembler agent: seed combinations on the first pass, then validate,
            de-duplicate and cap the reviser's proposals; registers agent-proposed modules
  score     scoring tools: ViennaRNA ensemble + G4Hunter + linker geometry
  diagnose  diagnostic agent: deterministic findings (+ optional LLM explanation), convergence check
  revise    reviser agent: maps findings to new linkers / orientations / modules
  finalize  ranked shortlist, plain-language rules, literature multivalent references
"""
from __future__ import annotations

import operator
from collections import defaultdict
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import agents
from .aptagraph import load_cache
from dataclasses import replace

from .config import Physics, RunConfig, calibrated_physics
from .diagnostics import diagnose
from .llm import LLM, LLMRouter
from .models import Candidate, Module, Proposal
from .pool import build_registry
from .scoring import score_candidate

SEED_CAP = 40


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class State(TypedDict, total=False):
    registry: Annotated[dict, _merge]  # module id -> Module dump (grows with agent-proposed modules)
    proposals: list  # Proposal dumps from the reviser (empty on the first pass -> seed)
    pending: list  # validated Proposal dumps waiting to be scored
    archive: Annotated[dict, _merge]  # candidate key -> entry (candidate, card, findings, provenance)
    round: int
    best_score: float
    stagnation: int
    decision: str  # "revise" | "finalize"
    stop_reason: str
    trace: Annotated[list, operator.add]
    notes: Annotated[list, operator.add]
    report: dict


def _modules(state: State) -> dict[str, Module]:
    return {k: Module(**v) for k, v in state["registry"].items()}


def _round_robin(props: list[Proposal], cap: int) -> list[Proposal]:
    """Take proposals kind by kind in rotation so one action type cannot use the whole budget."""
    buckets: dict[str, list[Proposal]] = defaultdict(list)
    for pr in props:
        buckets[pr.kind].append(pr)
    out: list[Proposal] = []
    while len(out) < cap and any(buckets.values()):
        for kind in list(buckets):
            if buckets[kind] and len(out) < cap:
                out.append(buckets[kind].pop(0))
    return out


def build_graph(cfg: RunConfig | None = None, llm: LLM | LLMRouter | None = None,
                registry: dict[str, Module] | None = None, checkpointer=None):
    cfg = cfg or RunConfig()
    if cfg.geometry == "calibrated":
        cfg = replace(cfg, physics=calibrated_physics(cfg.physics))
    p: Physics = cfg.physics
    # one LLM object means 'that model for every role'; a router gives each role its own model(s)
    router = llm if isinstance(llm, LLMRouter) else LLMRouter.single(llm) if llm is not None else LLMRouter.from_env(enabled=not cfg.offline)
    base_registry = registry

    # ------------------------------------------------------------------ nodes
    def init(state: State) -> dict:
        reg = base_registry if base_registry is not None else build_registry(extras="auto" if cfg.use_aptagraph else None)
        no_cache = base_registry is None and cfg.use_aptagraph and load_cache() is None
        return {
            "registry": {k: m.model_dump() for k, m in reg.items()},
            "round": 0, "best_score": -1e9, "stagnation": 0, "archive": {}, "proposals": [], "pending": [],
            "notes": [f"pool: {len(reg)} aptamers, {sum(m.usable for m in reg.values())} usable modules; "
                      f"llm={'on' if router.enabled else 'off (deterministic policies)'}"
                      + ("; AptaGraph cache not found, parquet only (run python -m stardesign.aptagraph --refresh)" if no_cache else "")],
        }

    def assemble(state: State) -> dict:
        reg = _modules(state)
        archive, notes, new_mods = state["archive"], [], {}
        props = [Proposal(**x) for x in state.get("proposals", [])]
        cap = cfg.max_new_per_round
        if not archive:  # first pass: the assembler seeds the search
            props = agents.seed_proposals(reg, cfg)
            llm_props, new_mods, rejects = agents.llm_proposals(router.assembler, reg, archive, p, 0)
            props += llm_props
            reg.update(new_mods)
            notes += rejects
            cap = SEED_CAP
        new_registry = {k: m.model_dump() for k, m in new_mods.items()}
        seen, valid = set(archive), []
        for pr in props:
            c = pr.candidate
            if c.first_id not in reg or c.second_id not in reg or c.first_id == c.second_id:
                notes.append(f"dropped {c.key}: unknown or identical modules")
            elif not (reg[c.first_id].usable and reg[c.second_id].usable):
                notes.append(f"dropped {c.key}: unusable module")
            elif len(c.linker) > p.max_linker_nt:
                notes.append(f"dropped {c.key}: linker exceeds {p.max_linker_nt} nt")
            elif c.key in seen:
                continue
            else:
                seen.add(c.key)
                valid.append(pr)
        valid = _round_robin(valid, cap)
        return {"pending": [v.model_dump() for v in valid], "proposals": [],
                "registry": new_registry, "notes": notes}

    def score(state: State) -> dict:
        reg, rnd, out, notes = _modules(state), state["round"], {}, []
        for raw in state["pending"]:
            pr = Proposal(**raw)
            try:
                card = score_candidate(pr.candidate, reg, p)
            except Exception as e:  # keep the loop alive; report the failure
                notes.append(f"scoring failed for {pr.candidate.key}: {type(e).__name__}: {e}")
                continue
            out[pr.candidate.key] = {
                "candidate": pr.candidate.model_dump(), "card": card, "findings": None, "round": rnd,
                "kind": pr.kind, "parent": pr.parent, "source": pr.source, "rationale": pr.rationale,
            }
        return {"archive": out, "pending": [], "notes": notes}

    def diagnose_node(state: State) -> dict:
        reg, rnd = _modules(state), state["round"]
        updated, fresh = {}, []
        for key, e in state["archive"].items():
            if e["findings"] is None:
                c = Candidate(**e["candidate"])
                fnd = diagnose(e["card"], reg[c.first_id], reg[c.second_id], reg, p)
                updated[key] = {**e, "findings": [f.model_dump() for f in fnd]}
                fresh.append(key)
        full = {**state["archive"], **updated}
        confirmed = [e for e in full.values() if e["card"]["exosite_coverage"] == 1.0]
        top = max(confirmed or full.values(), key=lambda e: e["card"]["score"])  # what the trace and explanation describe
        round_best = max((full[k]["card"]["score"] for k in fresh), default=-1e9)
        improved = round_best > state["best_score"] + cfg.improvement_tol
        best_score = max(state["best_score"], round_best)
        stagnation = 0 if improved else state["stagnation"] + 1
        if not fresh:
            decision, why = "finalize", "no new candidates to evaluate"
        elif rnd + 1 >= cfg.max_rounds:
            decision, why = "finalize", f"reached max_rounds={cfg.max_rounds}"
        elif stagnation >= cfg.patience:
            decision, why = "finalize", f"no improvement > {cfg.improvement_tol} for {stagnation} rounds"
        else:
            decision, why = "revise", ""
        top_findings = full[top["card"]["key"]]["findings"] or []
        entry = {
            "round": rnd, "n_scored": len(fresh), "round_best": round_best if fresh else None,
            "best_score": best_score, "best_key": top["card"]["key"],
            "limiting_factor": top_findings[0]["code"] if top_findings else "NONE",
            "findings": top_findings[:4],
            **_explain(top, top_findings),
        }
        return {"archive": updated, "best_score": best_score, "stagnation": stagnation,
                "decision": decision, "stop_reason": why, "trace": [entry]}

    def _explain(top: dict, findings: list[dict]) -> dict:
        hi = max(p.exosite_distance_nm, p.exosite_distance_max_nm)
        gap_text = f"{p.exosite_distance_nm:g} to {hi:g} nm" if hi > p.exosite_distance_nm else f"{p.exosite_distance_nm:g} nm"
        return agents.explain_design(router.diagnostician, top, findings, gap_text)

    def revise_node(state: State) -> dict:
        reg, rnd = _modules(state), state["round"] + 1
        props, trim_mods = agents.revise(state["archive"], reg, cfg, rnd, p)
        llm_props, new_mods, rejects = agents.llm_proposals(router.reviser, reg, state["archive"], p, rnd)
        return {"proposals": [x.model_dump() for x in props + llm_props], "round": rnd,
                "registry": {k: m.model_dump() for k, m in {**trim_mods, **new_mods}.items()}, "notes": rejects}

    def finalize(state: State) -> dict:
        from .report import build_report

        return {"report": build_report(state, cfg, _modules(state), router)}

    # ------------------------------------------------------------------ routing
    def after_assemble(state: State) -> str:
        return "score" if state["pending"] else "finalize"

    def after_diagnose(state: State) -> str:
        return state["decision"]

    g = StateGraph(State)
    g.add_node("init", init)
    g.add_node("assemble", assemble)
    g.add_node("score", score)
    g.add_node("diagnose", diagnose_node)
    g.add_node("revise", revise_node)
    g.add_node("finalize", finalize)
    g.add_edge(START, "init")
    g.add_edge("init", "assemble")
    g.add_conditional_edges("assemble", after_assemble, {"score": "score", "finalize": "finalize"})
    g.add_edge("score", "diagnose")
    g.add_conditional_edges("diagnose", after_diagnose, {"revise": "revise", "finalize": "finalize"})
    g.add_edge("revise", "assemble")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run_graph(cfg: RunConfig | None = None, llm: LLM | LLMRouter | None = None,
              registry: dict[str, Module] | None = None, thread_id: str = "run") -> dict:
    cfg = cfg or RunConfig()
    app = build_graph(cfg, llm, registry)
    limit = 12 + 6 * cfg.max_rounds  # ~5 node steps per round
    return app.invoke({}, {"configurable": {"thread_id": thread_id}, "recursion_limit": limit})
