# Campaign allocation agent (HackerRank Orchestrate, December 2026)

Hybrid agent: **models read evidence and make strategic calls; Python rebuilds every metric, enforces every hard constraint and verifies the result.**

## Setup
- Python 3.9+. Core agent, planner and evaluator use only the standard library. Optional extras are in `requirements.txt`
  (`python-dotenv`, `opencv-python-headless` for video frames, `scipy`/`numpy` only for the MILP benchmark).
- Put the dataset in `dataset/` at the repository root (as supplied).
- Free OpenRouter models: copy `code/.env.example` to `.env` at the repo root, or export `OPENROUTER_API_KEY`. No paid API is used.

## Reproduce `output.csv` (one command, from the repo root)
```
python code/main.py
```
The defaults are `--mode agent --investigation triage --batch 4 --workers 4 --tag main`.
Then `python code/evaluation/main.py` writes `code/evaluation/evaluation.md` (one verdict per case) and `usage_report.md`.
`python code/main.py --mode deterministic` runs the rule-based planner alone (no model, no quota) for comparison.

Runs are **resumable**: each finished case is cached in `code/.cache/<tag>/cases`; failed cases are not cached, so rerunning the same
command retries only those. If any case had to fall back to the rule-based planner, the CSV is written to `output.csv.partial`
instead of `output.csv` (override with `--allow-fallback`). Before calling the model the run checks the free-model daily quota and
stops if it reads 0 (override `--ignore-quota`).

## How it works
1. `tools.py` loads every sqlite table once into in-memory indexes (cutoff-aware, memoised; hit rates reported).
2. `planner.py` rebuilds per ad x scope: spend, confirmed outcomes, cost per outcome, secondary rate and limit check, ad-limit and scope-cap
   room, all as of `as_of` (latest settled report; pending/unavailable are never treated as passing). Greedy-by-efficiency allocation is the
   validated baseline; `code/evaluation/moco_benchmark.py` shows it equals the exact MILP optimum on all 490 comparable requests and on
   2,940 adversarial perturbations.
3. `llm_agent.py` (prompts live here): compatible cases (same campaign, `as_of`, objective, event, secondary metric/operator/limit) are
   batched, up to 4 per call; each gets its own decision. The model sees the engine's candidate table, completed comparisons, priced test
   slots and ad terms, and either decides or **requests more evidence** (ad copy, video segments, image/frame inspection, ad limit terms).
   `agent_tools.py` executes requests locally; image/frame descriptions come from a vision model and are cached once per ad/frame.
   Decision calls ask for low reasoning effort and a terse JSON schema; `max_tokens` is a 4096 safety ceiling (reasoning tokens count against it). A reply cut off
   by the ceiling (`finish_reason=length`) or missing JSON is never accepted: affected cases are retried in halves with a higher ceiling, then solo on the second model.
   `--investigation loop` switches to a per-case tool loop (many more model calls).
4. `enforce.py` re-validates the model's allocation (eligible scope, confirmed primary, passing secondary, minimum-outcome rule, scope caps,
   ad limits, budget, whole dollars); anything else is dropped or clamped and noted. A critic round challenges plans that leave a better
   feasible option unfunded. `report.py` builds the eight output columns from records; model text is limited to rationale, creative ideas
   and test design. Creative claims are kept only if their timestamp matches a segment record, the quoted copy exists, or an inspected image/frame backs them.
5. Comparisons: completed A/B tests visible at `as_of` are summarised per arm (spend, outcomes, secondary rate, limit status); proposed tests
   state arms, varied, held-fixed and a decision rule. `deadline.py` prices both arms from signed slot terms and computes
   `result date = start + delivery days + review days` against the request's date (`fits_budget`, `fits_deadline`).

## Evaluator (`code/evaluation/`)
- `validate_output.py`: file contract (header, 500 records in input order, UTF-8/LF, compact JSON arrays of objects, field schemas, budget reconciliation).
- `main.py` (layer 1): citations exist and predate `as_of`; budget/caps/limits/eligibility; recomputed metrics.
- `independent.py` (layer 2, no shared code with the agent): re-derives feasible sets and metrics from raw sqlite, compares the plan with an independent
  optimum, verifies creative timestamps/quotes, comparison IDs, test cost and date arithmetic, rationale figures, and that a model decision was recorded.
- `tests/`: 18 adversarial unit tests (constraint clamping, malformed model output, tool misuse, deadline cases) and 5 mock-model pipeline tests
  (batching, resume with zero calls, quota failure, preflight abort).
PASS means no check found a problem, not that a plan is optimal; WARN/FAIL reasons are listed per case.

## Cost and reproducibility
Models are free OpenRouter variants (reported cost $0); token counts are real `usage` values from each response (`usage_report.md`, `usage_raw.json`).
Model output is non-deterministic and free-tier availability varies, so a rerun can differ; cached decisions replay exactly. Limits: video
audio/motion are never observed (only still frames and segment metrics); peer-benchmark comparability is not modelled.
