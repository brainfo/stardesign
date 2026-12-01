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

_Screenshot, GIF, or link to a demo video._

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

**Models are set per role.** Each role reads its own variable from `.env`: `OPENLLM_MODEL_ASSEMBLER`, `OPENLLM_MODEL_REVISER`, `OPENLLM_MODEL_DIAGNOSTICIAN`, `OPENLLM_MODEL_REPORTER`. A role left empty uses `OPENLLM_MODEL`; if that is empty too, it uses the first chat-capable model the SciLifeLab Open LLM endpoint lists (embedding models such as `bge-m3` are skipped). The two proposer roles accept a comma-separated list: every listed model proposes, the valid proposals are merged, and each rationale is tagged `[model]`. A model that fails or times out does not affect the others. Sampling is fixed at temperature 0.3 and 1500 tokens. `.env.example` has the variables as commented lines.

**Which model? The automatic default is arbitrary.** "First listed" was never an evaluation. `uv run python -m stardesign.llm_compare` runs every chat model on this project's own two LLM prompts, built from a real two-round search (55 designs, best 14.69), and writes `llm_compare.md`. Result on 2026-12-01, one prompt per model at temperature 0.3, with three calls in parallel. This is an anecdote, not a benchmark:

| Model | Proposal call | Valid / new designs | Best new score | Explanation |
|---|---|---|---|---|
| `Qwen3-235B-A22B` | 181.3 s | HTTP 504 (timed out) | - | correct, 33 words |
| `gemma3-27b` | 12.4 s | 6 / 6 | 13.69 | correct, 37 words |
| `Qwen/Qwen3.8-27B` | 21.7 s | no usable JSON (cause not recorded at the time) | - | correct, 40 words |
| `Mistral-Large-3-675B-Instruct-2512-NVFP4` | 181.2 s | HTTP 504 (timed out) | - | correct, 24 words |
| `gpt-6-luna` | 3.7 s | 6 / 6 | 13.72 | correct, 23 words |
| `gpt-6.1-terra` | 5.9 s | 5 / 5 | 14.71 | correct, 3 words |

- The two largest models timed out on the proposal call. Running three calls at once may have added load, so this rules them out for this endpoint at this moment, not for good.
- Every model explained the best design correctly. The explanation prompt now states which direction of each number is good, because one model had read low cross-pairing as a limitation before that was added.
- A best new score of 14.71 against a search best of 14.69 is a difference of 0.02, well inside the score's own range, so it does not count as an improvement.
- Replies that come back empty or cut off at the token limit are now reported as such in `last_error`.

A run with the models set per role (`OPENLLM_MODEL_ASSEMBLER` and `_REVISER` = `gpt-6-luna,gemma3-27b`, `_DIAGNOSTICIAN` = `gemma3-27b`, `_REPORTER` = `gpt-6-luna`) took 58 s end to end with 10 LLM calls (assembler 2, diagnostician 3, reviser 4, reporter 1). Its LLM-proposed designs did not beat the search's best, so the LLM adds diversity but did not change the top design. That assignment demonstrates the mechanism; it is not a tuned recommendation.

Each report records which model did what: `summary.llm_models` and `summary.llm_calls_by_role` in `report.json`, the models in the subtitle of `report.html`, and `explanation_model` on each round's trace entry. `llm_calls` counts every call, including the report's summary paragraph. LLM-written text is labelled unverified in the report.

### How the score is computed

The score is one deterministic formula (`stardesign/scoring.py`, with `avidity.py` and `folding.py`). There are no learned weights, and the LLM never scores anything. For a design (5' aptamer + linker + 3' aptamer):

1. **Monomer Kd priors.** Each aptamer's reported Kd from the pool (geometric mean when several values are on record). An aptamer with no measured Kd gets a default of 1000 nM.
2. **Fold integrity.** ViennaRNA (DNA parameters, 37 °C, 0.15 M Na⁺) folds each aptamer alone and inside the whole construct. Integrity is 1 minus the average change in pairing probability over the aptamer's core positions (its G-tract guanines and the positions it pairs when alone), floored at 0.05. Each aptamer's **effective Kd = prior Kd / integrity**.
3. **Effective molarity of the linker.** An ideal Gaussian chain (0.6 nm per nucleotide, Kuhn length 3 nm, plus 2 nt of junction slack) gives the effective concentration `c_eff` of the second aptamer at the first one's site, averaged over the allowed exosite gap (5 to 7 nm; one fitted value with `--calibrated`). It is multiplied by the linker's **flexibility** (1 minus the fraction of the linker that is base-paired) and an **epitope factor**: 1 when both aptamers are assigned to different exosites, 0.5 when one aptamer's site is unknown, 0 when both sit on the same site.
4. **Bivalent Kd.** `Kd_bi = Kd_strong / (1 + c_eff / Kd_weak)`, where strong and weak are the tighter and looser effective Kd.
5. **Score.** `score = 9 − log10(Kd_bi in nM) − 0.002 × length in nt`. The length term only breaks ties toward shorter constructs.

```
contour length = (linker nucleotides + 2 junction nt) × 0.6 nm per nucleotide
RMS distance   = sqrt(contour × 3.0 nm)
```

Because `c_eff` is much larger than `Kd_weak`, this is approximately *pKd of each aptamer + log10(c_eff)*, which is the usual avidity picture: affinities multiply, and the linker contributes an effective concentration.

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
