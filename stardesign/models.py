"""Pydantic models shared by tools, agents and the graph. State stores model_dump() dicts."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Exosite = Literal["I", "II", "unknown"]
DNA = re.compile(r"^[ACGT]*$")


class Module(BaseModel):
    id: str
    name: str
    seq: str  # DNA, ACGT only; trimmed of constant SELEX primer arms
    exosite: Exosite
    exosite_identity: float = 0.0  # best window identity vs the reference aptamer
    kd_nM: float | None = None  # monomer prior: geometric mean of kd_values_nM (heterogeneous assays)
    kd_values_nM: list[float] = Field(default_factory=list)  # every exact/approx Kd on record, one per source record
    kd_spread_log10: float = 0.0  # max - min of log10(kd_values_nM): how much the sources disagree
    construct_kd_nM: float | None = None  # Kd of a multivalent_reference construct (not a monomer value)
    source: str = ""  # DOI, or "agent" for proposed modules
    usable: bool = True
    # "monomer": a single binding module. "multivalent_reference": a construct from a
    # paper on bi/multivalent ligands; its Kd describes the whole construct, so it is
    # kept for comparison but never used as a module or a monomer prior.
    role: Literal["monomer", "multivalent_reference"] = "monomer"
    note: str = ""

    def kd_range_nM(self) -> tuple[float, float] | None:
        """Plausible Kd range: the min/max of the values on record, or +/- half the inferred spread."""
        if self.kd_nM is None:
            return None
        if len(self.kd_values_nM) >= 2:
            return min(self.kd_values_nM), max(self.kd_values_nM)
        half = self.kd_spread_log10 / 2
        return self.kd_nM * 10 ** -half, self.kd_nM * 10 ** half

    @field_validator("seq")
    @classmethod
    def _dna(cls, v: str) -> str:
        v = v.upper().replace("U", "T")
        if not DNA.match(v) or not (8 <= len(v) <= 80):
            raise ValueError("module seq must be 8-80 nt of ACGT")
        return v


class Candidate(BaseModel):
    first_id: str  # 5' module
    second_id: str  # 3' module
    linker: str = ""

    @field_validator("linker")
    @classmethod
    def _linker(cls, v: str) -> str:
        v = v.upper().replace("U", "T")
        if not DNA.match(v) or len(v) > 60:
            raise ValueError("linker must be <=60 nt of ACGT")
        return v

    @property
    def key(self) -> str:
        return f"{self.first_id}|{self.second_id}|{self.linker}"


class Proposal(BaseModel):
    """A candidate plus provenance. Produced by the seeding assembler and the reviser."""

    candidate: Candidate
    kind: str  # seed | linker_length | linker_composition | orientation | swap_module | custom_module
    parent: str | None = None
    source: Literal["heuristic", "llm"] = "heuristic"
    rationale: str = ""


class Finding(BaseModel):
    code: str
    severity: float = Field(ge=0.0, le=1.0)
    detail: str
    suggests: list[str] = Field(default_factory=list)
