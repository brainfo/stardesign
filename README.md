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
uv run python -m stardesign.run --offline   # deterministic policies, no API key needed; writes runs/<timestamp>/report.md
uv run python -m stardesign.run             # also uses Open LLM for extra proposals and explanations if OPENLLM_API_KEY is in .env
uv run python -m stardesign.benchmark       # hidden-measurement linker-length benchmark (Hasegawa 2008)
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
| `score` | ViennaRNA ensemble folds (DNA parameters) of each module alone and in the construct, G4Hunter, and an ideal-chain linker-geometry term. |
| `diagnose` | Deterministic findings (span too short/long, cross-pairing, disrupted module core, structured linker, G-run register risk, weak module) plus a plain-language explanation. |
| `revise` | Maps findings to new linker lengths (bracketed refinement), linker composition, orientation, module swaps and **module trims**. A trim that equals a measured truncation uses that module's own Kd; any other trim gets a Kd prior from the median cost per removed nucleotide in the pool's measured truncation series, and never cuts into the G-tract core. |
| `finalize` | Diverse ranked shortlist (designs whose two exosites are both inferred), a separate exploratory list (one module's epitope unknown), testable rules computed from the scored archive, controls, and the multivalent constructs already in the pool. |

Things to know before trusting a number:

- Scores are an **ideal-chain ranking index**, not predicted Kd. ViennaRNA cannot fold G-quadruplexes, so "fold interference" means a change in the pairing state of each module's core.
- The pool mixes labs, buffers and assays; module Kd priors are hypotheses. Every score carries a range built from the Kd values on record, widened to an assumed noise floor (`Physics.kd_noise_floor_log10`, an assumption: only one aptamer, TBA15, has two distinct Kd values on record, 84 vs 112.5 nM). Rows from bi/multivalent-ligand papers (e.g. `TBV-08`, `16T`, `cTT-2`, `cUB-1`) and chemically functionalized aptamers (`TBL1-3`, whose non-natural bases were written as plain letters) are excluded from the module pool.
- `benchmarks/hasegawa2008_table2.json` is held-out truth: only `stardesign/benchmark.py` reads it (a test enforces this).
- The pool's `redistributable` column is `False` for every row; check the licence before making the repository public.
