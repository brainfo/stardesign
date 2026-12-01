# Stardesign-hackathon-20261201

## Team

**Team name:** STAR Design

| Name | Affiliation | GitHub |
|------|-------------|--------|
| Laura |      Astrazeneca       |  @lvweesep     |
| Camil |      KTH&Astrazeneca   |  @CamillP      |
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
