"""Constants and tunable parameters. Nothing here reads benchmark measurements."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL_PARQUET = ROOT / "data" / "thrombin_ent_PR_000007299.parquet"
RUNS_DIR = ROOT / "runs"
CALIBRATION_PATH = ROOT / "calibration" / "exosite_gap.json"  # written by stardesign.calibration

# Reference aptamers that define the two exosites. Both are exact hits in the pool.
TBA15_SEQ = "GGTTGGTGTGGTTGG"  # exosite I (fibrinogen-binding), Bock 1992 / HD1
TBA29_SEQ = "AGTCCGTGGTAGGGCAGGTTGGGGTGACT"  # exosite II (heparin-binding), Tasset 1997 / HD22
# G-quadruplex core of the 29-mer (without the terminal AGTC/GACT stem); used for
# classification so stem-less variants such as M04 are still recognised.
TBA29_CORE = "GTGGTAGGGCAGGTTGGGGTG"
SEED_I_ID, SEED_II_ID = "TBA15", "TBA29"


@dataclass(frozen=True)
class Physics:
    """Parameters of the scoring tools.

    The avidity term is an ideal-chain *ranking index*, not a Kd predictor: real
    effective molarities are lower than the Gaussian-chain value because of
    orientation and steric constraints. `orientation_efficiency` multiplies the effective
    concentration, which adds log10(efficiency) to the score. For a fixed module pair it leaves
    the ranking of linker lengths unchanged while efficiency x c_eff is far above the weaker
    aptamer's Kd (efficiency above about 1e-3 here); below that, the ranking starts to change.
    """

    temperature_C: float = 37.0
    salt_M: float = 0.15
    # ssDNA contour length per nucleotide (literature range ~0.55-0.70 nm).
    rise_nm_per_nt: float = 0.60
    # Kuhn length of ssDNA at ~150 mM salt (persistence length ~1.5-2 nm -> 3-4 nm).
    kuhn_nm: float = 3.0
    # Exosite I to exosite II distance the linker must bridge: nominally 5.0 nm, allowed up to 7.0 nm
    # (50-70 A, supplied by the project; not derived here from a 3D structure). The avidity term averages
    # the ideal-chain effective molarity over this range. This is exosite-to-exosite; the distance between
    # the two aptamers' termini in the bound state is what a linker really spans and may differ.
    exosite_distance_nm: float = 5.0
    exosite_distance_max_nm: float = 7.0
    # Flexible unpaired nucleotides contributed by the module termini at the junction.
    junction_slack_nt: float = 2.0
    orientation_efficiency: float = 1.0
    # Kd assumed for a module with no measured prior in the pool (conservative).
    default_kd_nM: float = 1000.0
    # Width (log10) assumed for every Kd prior when drawing the score range: sources rarely agree to better
    # than a factor of a few. An assumption, not a measurement: the pool has only one aptamer with two
    # distinct Kd values (TBA15, x1.34). It sets the width of the reported range, never the ranking.
    kd_noise_floor_log10: float = 0.5
    # Score = pKd_pred - length_penalty * total_length (tie-break toward shorter).
    length_penalty_per_nt: float = 0.002
    integrity_floor: float = 0.05
    # Linker-length search window.
    min_linker_nt: int = 0
    max_linker_nt: int = 40


@dataclass(frozen=True)
class RunConfig:
    max_rounds: int = 6
    patience: int = 2
    improvement_tol: float = 0.02  # score units (log10)
    seed_lengths: tuple[int, ...] = (0, 4, 8, 12, 20, 30)
    seed_linker_unit: str = "T"
    n_alt_modules: int = 3  # per exosite, besides the reference aptamers
    n_unknown_modules: int = 2  # exploratory pool modules with unknown epitope
    top_k_diagnose: int = 4
    shortlist_size: int = 10
    max_new_per_round: int = 24
    offline: bool = False
    # "prior": the project-supplied 5-7 nm exosite gap (default; keeps the hidden-data benchmark a real test).
    # "calibrated": the effective bridging distance fitted to the published linker series (benchmark becomes in-sample).
    geometry: str = "prior"
    use_aptagraph: bool = True  # merge the local AptaGraph cache if present (never fetches)
    physics: Physics = field(default_factory=Physics)
    evidence_table: Path | None = None  # defaults to the local combined S1–S6 table when available
    evidence_policy: Path | None = None  # retained reporter instruction from an evidence run


def load_calibration() -> dict | None:
    """The fitted effective bridging distance (result file only), or None if stardesign.calibration has not been run."""
    import json

    return json.loads(CALIBRATION_PATH.read_text()) if CALIBRATION_PATH.exists() else None


def calibrated_physics(p: Physics) -> Physics:
    """`p` with the exosite gap replaced by the fitted single bridging distance."""
    from dataclasses import replace

    cal = load_calibration()
    if cal is None:
        raise FileNotFoundError("no calibration found; run: uv run python -m stardesign.calibration")
    return replace(p, exosite_distance_nm=cal["effective_gap_nm"], exosite_distance_max_nm=cal["effective_gap_nm"])
