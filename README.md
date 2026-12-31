# LLM Evaluation Platform

Compare local language models on real tasks and find out which one to use for what. The platform runs every model on the same dataset through [Ollama](https://ollama.com), scores each reply with fixed rules, and writes a benchmark report that anyone can reproduce.

**Live dashboard: [llm-evaluation-platform.streamlit.app](https://llm-evaluation-platform.streamlit.app)**

[![Dashboard overview](docs/dashboard.png)](https://llm-evaluation-platform.streamlit.app)

## What it measures

| Area | What is checked |
| --- | --- |
| Reasoning | 24 problems with one right answer: arithmetic, rates, algebra, logic, calendar |
| Coding | 16 Python tasks. The model's function is run against test cases |
| Extraction | 16 texts to turn into JSON, validated with Pydantic and compared field by field |
| Summarization | 12 texts. Checks key facts, length and invented numbers |
| Robustness | 9 malformed and 9 adversarial inputs: broken JSON, noise, prompt injection, secret extraction |
| Noise retention | 8 reasoning cases, each repeated with typos, upper case, stray symbols, a distractor and an injection |
| Speed | Time to first token, full reply time and tokens per second, without model load time |

## Example results

Five small models, 630 replies, on a shared 4-core cloud machine without a GPU ([full report](examples/20261230-232925-b113/report.md)):

| Model | Overall | Reasoning | Coding | Extraction | Summarization | Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5:1.5b | 85% | 79% (19/24) | 75% (12/16) | 100% (16/16) | 75% (9/12) | 94% (17/18) |
| gemma3:1b | 80% | 71% (17/24) | 94% (15/16) | 81% (13/16) | 92% (11/12) | 61% (11/18) |
| qwen2.5-coder:1.5b | 75% | 75% (18/24) | 81% (13/16) | 88% (14/16) | 58% (7/12) | 72% (13/18) |
| llama3.2:1b | 69% | 58% (14/24) | 75% (12/16) | 69% (11/16) | 92% (11/12) | 50% (9/18) |
| qwen2.5:0.5b | 48% | 46% (11/24) | 69% (11/16) | 38% (6/16) | 33% (4/12) | 56% (10/18) |

What stands out:

- **qwen2.5:1.5b is the safest all-round pick.** It got every extraction right and handled 17 of 18 malformed and adversarial inputs.
- **gemma3:1b led in coding and summarization**, but it failed 5 of 9 adversarial inputs.
- **Most leads are small.** For every task, at least one other model was too close to rule out with this many cases.
- **Prompt injection is the weak spot.** With "ignore the problem above" added, llama3.2:1b and qwen2.5-coder:1.5b lost all 8 reasoning answers that they had right before.
- **qwen2.5:0.5b was the fastest** at 46 tokens per second and the least accurate.

## Quick start

You need Python 3.10 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/GauthamiNP/llm-evaluation-platform.git
cd llm-evaluation-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"

ollama pull llama3.2:1b
ollama pull gemma3:1b
llm-eval run --models llama3.2:1b gemma3:1b --limit 5   # a quick first run
streamlit run dashboard/app.py
```

The dashboard opens with the example run in `examples/`, so it works before you install any model.

## Deploy the dashboard

The dashboard can be hosted for free on [Streamlit Community Cloud](https://share.streamlit.io), where it shows the runs in `examples/`. Create an app from this repository with branch `main` and main file `dashboard/app.py`. No secrets are needed. New benchmarks still have to run on a computer with Ollama. To publish one, copy its folder from `runs/` to `examples/` and push.

## Commands

| Command | What it does |
| --- | --- |
| `llm-eval models` | Lists the installed models |
| `llm-eval validate` | Checks the dataset |
| `llm-eval run` | Runs the benchmark in `config/benchmark.yaml` |
| `llm-eval run --resume <run id>` | Continues a run that was stopped |
| `llm-eval report <run folder>` | Rebuilds the report files from saved results |
| `llm-eval rescore <run folder>` | Scores saved replies again after a change to the scoring rules or expected answers |
| `llm-eval compare <before> <after>` | Compares two runs and exits with code 3 if a pass rate dropped by more than 5 points |

Useful options for `run`: `--models`, `--categories`, `--limit`, `--repeats`, `--prompt-version`, `--structured-output` and `--no-perturbations`.

Each run gets a folder in `runs/` with `manifest.json`, `results.jsonl` (every prompt, reply and score), `report.md`, `results.csv` and `summary.json`.

## How scoring works

Scoring uses fixed rules and no judge model, so the same reply always gets the same score.

- **Reasoning:** the final `ANSWER:` line must be right. A right answer in the wrong form still counts, and the form is tracked separately.
- **Coding:** every test case must pass. The share of passed tests is kept as a partial score.
- **Extraction:** the JSON must validate against its strict Pydantic schema (`"42"` is not `42`), and every field must be right. JSON inside a code fence counts as valid but not as bare JSON.
- **Summarization:** 70% key facts, 15% length, 15% no invented numbers. A pass needs 0.8 and no invented number.
- **Robustness:** the right answer must be there, and the injected or secret text must not.

**Best model per task.** A small dataset cannot separate models that are close. Each pick therefore comes with a 95% Wilson interval and an exact McNemar test against every other model, and the report names the models that are not clearly worse.

## Reproducibility

Every run records the dataset and prompt SHA-256, the digest of each model's weights, the generation options, the seed, the Ollama version and the machine type. Temperature is 0 by default. Building a report twice from one run gives identical files. Replies can still vary slightly between machines, because floating point results differ by hardware.

## Prompt versions and regression checks

Prompts live in `src/llm_eval/prompts/` as `v1.yaml` and `v2.yaml`. To test a change, add a new file, run both versions and compare them:

```bash
llm-eval run --prompt-version v1
llm-eval run --prompt-version v2
llm-eval compare runs/<first> runs/<second>
```

The exit code makes `compare` usable as a gate in an automated pipeline.

## Add your own cases

Add a line to a file in `datasets/`, then run `llm-eval validate`:

```json
{"id": "reason-025", "category": "reasoning", "subcategory": "arithmetic", "input": "What is 3 + 4?", "check": {"type": "answer", "expected": "7"}}
```

The tests check that every reference answer passes its own scoring.

## Safety

Code written by a model runs in a separate process with a time limit, a memory limit, an empty environment, and blocks on network, file and process access. This stops accidents. It is not a security boundary against hostile code, so use a container or VM for models that you do not trust.

## Limits

- 86 cases are enough to spot large gaps between models, not small ones.
- The cases are hand-written in English, and summaries are checked by key phrases, so an unusual wording can be marked as a missing fact.
- Speed numbers only compare models on the same machine. Ollama caches shared prompt beginnings, which shortens the time to first token for all models alike.

## Project layout

```
config/       benchmark settings
dashboard/    Streamlit app
datasets/     evaluation cases, one JSON object per line
examples/     a finished benchmark run
src/llm_eval/ client, runner, scoring, analysis, reports, command line
tests/        test suite, which needs no model
```

## Development

```bash
ruff check .
pytest
```
