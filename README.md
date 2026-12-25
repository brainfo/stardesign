# Stardesign-hackathon-20261201

## Team

**Team name:** STAR Design

| Name | Affiliation | GitHub |
|------|-------------|--------|
| Laura |      Astrazeneca       |  @lvweesep     |
| Camille |      KTH&Astrazeneca   |  @CamillP      |
| Kinga |      Astrazeneca       |  @jkinga      |
| Arnab  |     Mälardalen        |  @arnabfly      |
| Hong  |     ScilifeLab        |  @arnabfly      |

## Project description

We’re helping aptamer researchers decide which fragment combinations to test in the lab. Linking two fragments can help them bind a target more tightly, but one fragment can also disrupt the fold the other needs.

Our AI agents work in a loop. Assemblers propose combinations, scorers predict folding and binding, and a diagnostic agent explains where fragments interfere. A reviser sends suggested changes back to the assemblers. Researchers get a ranked shortlist of designs and plain-language rules they can test. Our first benchmark is whether the agents can identify the best-performing linker length in published thrombin data with the binding measurements hidden. It can suggest using other aptamers from the pool. We'd give the agents sequence and tools to predict the folds.

## Results / demo

[![Demo: agent graph](https://img.shields.io/badge/demo-agent%20graph-2ea44f?logo=github)](https://brainfo.github.io/stardesign/agent_graph_demo.html)

## Presentation

Put your slides in [`presentation/`](presentation/) — a PDF is preferred. If the slides live online, add the link to [`presentation/README.md`](presentation/README.md).

## How to run the code in this repository

```bash
# install uv: https://docs.astral.sh/uv/getting-started/installation/
uv sync                   # create .venv and install dependencies
cp .env.example .env      # add the API key from the organizers
uv run check_keys.py      # verify the key works
```

### API key

The organizers provide a key for [SciLifeLab Open LLM](https://openllm.scilifelab.se/), an OpenAI-compatible API. Put it in `.env`, which git ignores, so never commit it:

| Variable | What it is |
|----------|------------|
| `OPENLLM_API_KEY` | Your Open LLM API key |
| `OPENLLM_BASE_URL` | Open LLM API address. Keep the default |
| `OPENLLM_MODEL` | Optional. The Open LLM model `check_keys.py` tests with. If empty, it uses the first available model |

`check_keys.py` prints `[OK]` with the available models, or `[FAIL]` with the error.

## Agent graph (assemble → score → diagnose → revise → re-assemble)

```bash
uv run python -m stardesign.run --offline   # deterministic policies, no API key needed; writes runs/<timestamp>/report.html (+ report.json, candidates.csv/.fasta)
uv run python -m stardesign.run             # also uses Open LLM for extra proposals and explanations if OPENLLM_API_KEY is in .env
uv run python -m stardesign.benchmark       # hidden-measurement linker-length benchmark (Hasegawa 2008)
uv run python -m stardesign.llm_compare     # measure every chat model on the project's own LLM prompts (about 12 calls)
uv run python -m stardesign.calibration     # estimate the effective bridging distance from the published linker series
uv run python -m stardesign.run --offline --calibrated   # design with that distance instead of the 5-7 nm prior
uv run python -m stardesign.html_report runs/<dir>   # re-render a run's report.html
uv run python -m stardesign.aptagraph --refresh   # optional: cache the other thrombin records from AptaGraph (read-only GETs)
uv run pytest -q
```

Graph runs only read the cache (`data/aptagraph_cache/`, gitignored: records carry per-source licences) and never touch the network. Without a cache they use the parquet alone.

```mermaid
graph TD;
  START --> init --> assemble;
  assemble -->|candidates| score --> diagnose;
  assemble -->|nothing new| finalize;
  diagnose -->|keep going| revise --> assemble;
  diagnose -->|converged / max rounds| finalize --> END;
```

| Node | Role |
|---|---|
| `init` | Loads the pool (`data/*.parquet`, plus the AptaGraph cache if present: ~36 more aptamers, extra Kd records, exact SELEX primers) into a module registry. Exosite I/II is **inferred** from similarity to TBA15 / TBA29; neither source has epitope labels. |
| `assemble` | Seeds TBA15 + TBA29 (both orders, coarse poly-T scan) plus pool-module combinations; later validates, de-duplicates and caps the reviser's proposals. |
| `score` | The measuring tools; they emit numbers, never verdicts. ViennaRNA ensemble folds (DNA parameters) of each module alone and in the construct, ensemble defect, homodimer energy and longest palindrome, G4Hunter, and an ideal-chain linker-geometry term averaged over the 5-7 nm exosite gap. Only the fold-integrity and geometry terms enter the score. |
| `diagnose` | Applies thresholds to the score node's numbers and emits findings with suggested fixes (span too short/long, cross-pairing, disrupted module core, structured linker, G-run register risk, self-complementarity, weak module), plus a plain-language explanation. Findings flag designs; they do not change a score or remove a design from the shortlist. |
| `revise` | Maps findings to new linker lengths (bracketed refinement), linker composition, orientation, module swaps and **module trims**. A trim that equals a measured truncation uses that module's own Kd; any other trim gets a Kd prior from the median cost per removed nucleotide in the pool's measured truncation series, and never cuts into the G-tract core. |
| `finalize` | Diverse ranked shortlist (designs whose two exosites are both inferred), a separate exploratory list (one module's epitope unknown), testable rules computed from the scored archive, controls, and the multivalent constructs already in the pool. |

### Which model is behind each role

Only four steps can call an LLM, and all of them are optional: without a key every one falls back to a deterministic policy. The scorer never calls an LLM, and an LLM never sets a score or a Kd. Proposals it makes are validated, then scored by the same code as everything else.

| Role (node) | LLM? | What the LLM does | Without it |
|---|---|---|---|
| Assembler (`assemble`, first pass) | optional | Proposes up to 6 extra designs and up to 3 new aptamer sequences (per model). A new sequence's exosite always comes from its similarity to TBA15 / TBA29, never from the LLM's claim (a disagreement is noted on the module), and it gets a pessimistic default Kd of 1000 nM. | Seeds only: TBA15 + TBA29 length scan, pool combinations, exploratory modules |
| Scorer (`score`) | **no** | Nothing. ViennaRNA, G4Hunter and the chain model. | Same |
| Diagnostician (`diagnose`) | optional | Writes the plain-language explanation of the best design each round (at most about 60 words). The findings themselves are deterministic. | Template sentence built from the findings |
| Reviser (`revise`) | optional | Up to 6 extra proposals per round (per model), added to the heuristic ones | Heuristic proposals only |
| Report (`finalize`) | optional | A summary paragraph (at most about 120 words). The shortlist, rules and numbers are deterministic. | No summary paragraph |

**Which model ran each role.**

| Role | All-Qwen runs (nothing set in `.env`) | Per-role run (`runs/llm-roles-20261201-145955`) |
|---|---|---|
| Assembler | `Qwen3-235B-A22B` | `gpt-6-luna` + `gemma3-27b` (proposals merged) |
| Scorer | no LLM | no LLM |
| Diagnostician | `Qwen3-235B-A22B` | `gemma3-27b` |
| Reviser | `Qwen3-235B-A22B` | `gpt-6-luna` + `gemma3-27b` (proposals merged) |
| Reporter | `Qwen3-235B-A22B` | `gpt-6-luna` |

### Testing the existing score against Tables S1–S6

```bash
uv run python -m stardesign.measured_ranks --table data/table_S1_S6_combined.tsv
```

This retrospective benchmark passes each representable printed sequence through the graph's production scorer. It tests the default settings and the saved calibrated settings when available. It matches terminal modules exactly against whole sequences also present as monomers in the local registry, and preserves every intervening printed base. It checks full-sequence equality before comparing scores with assays.

The output gives Spearman rank correlation, concordant and discordant pairs, ties, measured and scored coverage, and a sensitivity check excluding rows with conflicting spacer annotations. Higher PT and aPTT denote longer measured clotting time. Each SPR comparison uses slower dissociation as its direction. Equilibrium affinity is unavailable from these fields alone. The coverage section lists chemistry and module exclusions and gives exact sequence overlap with archived screens. Use `--out FILE` to save a new JSON result.

### Learning an evidence-reporting instruction from Tables S1–S6

When `data/table_S1_S6_combined.tsv` is available, the final report audits PT, aPTT and SPR coverage and checks both length columns against the printed sequence. The JSON report records the source file digest and affected row IDs. The audit runs locally, including in offline mode.

```bash
uv run python -m stardesign.evidence_loop --table data/table_S1_S6_combined.tsv
```

This command runs one generation using the LLM role settings in `.env`. The reporter counts fields in a development subset. The assembler proposes counting instructions, the diagnostician reviews them against local counts, and the reviser supplies a challenger. The reporter then tries both instructions on reserved rows. Prompts contain length and availability metadata. Identical printed sequences stay in the same split.

The loop retains a revision only if it preserves every previously correct field on both splits and corrects at least one held-out field. The run writes `runs/evidence-*/evidence_run.json` with both predictions, the local answers, role calls and the retained instruction. Pass that file to `stardesign.run --evidence-policy FILE` to apply the instruction in a report, or to `stardesign.evidence_loop --policy FILE` as the next incumbent. Repeating the experiment on this TSV reuses its holdout. Testing transfer to another study requires new records.

### How the score is computed

The score is one deterministic formula (`stardesign/scoring.py`, with `avidity.py` and `folding.py`). There are no learned weights, and the LLM never scores anything. For a design (5' aptamer + linker + 3' aptamer):

1. **Monomer Kd priors.** Each aptamer's reported Kd from the pool (geometric mean when several values are on record). An aptamer with no measured Kd gets a default of 1000 nM.
2. **Fold integrity.** ViennaRNA (DNA parameters, 37 °C, 0.15 M Na⁺) folds each aptamer alone and inside the whole construct. Integrity is 1 minus the average change in pairing probability over the aptamer's core positions (its G-tract guanines and the positions it pairs when alone), floored at 0.05. Each aptamer's **effective Kd = prior Kd / integrity**.
3. **Effective molarity of the linker.** An ideal Gaussian chain (0.6 nm per nucleotide, Kuhn length 3 nm, plus 2 nt of junction slack) gives the effective concentration `c_eff` of the second aptamer at the first one's site, averaged over the allowed exosite gap (5 to 7 nm; one fitted value with `--calibrated`). It is multiplied by the linker's **flexibility** (1 minus the fraction of the linker that is base-paired) and an **epitope factor**: 1 when both aptamers are assigned to different exosites, 0.5 when one aptamer's site is unknown, 0 when both sit on the same site.
```
contour length = (linker nucleotides + 2 junction nt) × 0.6 nm per nucleotide
RMS distance   = sqrt(contour × 3.0 nm)
```
`c_eff` is the Gaussian-chain probability that the two linker ends meet at the exosite gap `d`, `(3 / (2π·RMS²))^(3/2) × exp(−3·d² / (2·RMS²))` in molar units, averaged over the allowed gap.
4. **Bivalent Kd.** `Kd_bi = Kd_strong / (1 + c_eff / Kd_weak)`, where strong and weak are the tighter and looser effective Kd.
5. **Score.** `score = 9 − log10(Kd_bi in nM) − 0.002 × length in nt`. The length term only breaks ties toward shorter constructs.

**Computed and shown, but not in the score:** G4Hunter, ensemble defect, longest palindrome, homodimer energy, cross-pairing between the two aptamers and the G-run checks. The `diagnose` node turns them into findings; they do not change a score or remove a design from the shortlist.

| Assumption | Value | Basis |
|---|---|---|
| Exosite gap | 5 to 7 nm | project-supplied (50 to 70 Å); `--calibrated` uses the 3.55 nm fitted to Hasegawa 2008 |
| Linker rise per nucleotide | 0.6 nm | literature range 0.55 to 0.70 nm |
| Kuhn length | 3.0 nm | single-stranded DNA at about 150 mM salt |
| Junction slack | 2 nt | keeps a 0-nt linker's reach finite |
| Orientation efficiency | 1.0 | ideal chain; real effective molarities are lower, so absolute Kd values are not meaningful |
| Default Kd for an unmeasured aptamer | 1000 nM | conservative |
| Integrity floor | 0.05 | caps the Kd penalty from a disrupted fold at 20× |
| Length penalty | 0.002 per nt | tie-break only |
| Kd noise floor | 0.5 log10 | sets the width of the score range, never the ranking |

Things to know before trusting a number:

- Scores are an **ideal-chain ranking index**, not predicted Kd. ViennaRNA cannot fold G-quadruplexes, so "fold interference" means a change in the pairing state of each module's core. Structure prediction is 2D only (ViennaRNA); there is no 3D modelling.
- The exosite gap is a project-supplied 5-7 nm (exosite to exosite), not derived from a structure here. A linker spans the distance between the two aptamers' termini in the bound state, which can differ. Fitting the model to the one published linker series (Hasegawa 2008, four constructs) gives an effective bridging distance of about **2.4 to 3.55 nm**: 2.4 nm fits all four affinities best, 3.55 nm is where the model's preferred length equals the paper's best (5 dT). Every report states this estimate. `--calibrated` designs with the 3.55 nm value; the hidden-data benchmark is then in-sample (it shows consistency, not prediction), so the default stays the 5-7 nm prior and the benchmark's parts A to C stay the held-out test.
- Each run writes `report.html` (the human-readable report, built with the shared html-kit), `candidates.csv` / `candidates.fasta` / `modules.fasta` (the shortlisted designs with part spans, G-tract positions and the 2D structure, for 3D modelling elsewhere), plus `report.json` / `report.md`.
- Only `stardesign/calibration.py` and `stardesign/benchmark.py` may read `benchmarks/hasegawa2008_table2.json`; the design agents read just the fitted result in `calibration/exosite_gap.json` (a test enforces both).
- The pool mixes labs, buffers and assays; module Kd priors are hypotheses. Every score carries a range built from the Kd values on record, widened to an assumed noise floor (`Physics.kd_noise_floor_log10`, an assumption: only one aptamer, TBA15, has two distinct Kd values on record, 84 vs 112.5 nM). Rows from bi/multivalent-ligand papers (e.g. `TBV-08`, `16T`, `cTT-2`, `cUB-1`) and chemically functionalized aptamers (`TBL1-3`, whose non-natural bases were written as plain letters) are excluded from the module pool.
- The pool's `redistributable` column is `False` for every row; check the licence before making the repository public.
