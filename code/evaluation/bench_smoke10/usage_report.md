# Token usage and cost

Final full-dataset run (`python code/main.py --mode agent`, 10 requests) that produced the submitted `output.csv`.
Source: `code/evaluation/usage_raw.json` (usage fields returned by OpenRouter per call; nothing estimated by hand).

| Provider | Model | Model calls | Input tokens | Output tokens | Total tokens | Reported cost |
|---|---|---|---|---|---|---|
| OpenRouter | meta/muse-ember-1.1:free | 48 | 134375 | 61955 | 196330 | $0.0000 |
| **Total** | | **48** | **134375** | **61955** | **196330** | **$0.0000** |

- Requests in run: 10
- Average tokens per request: 19633 (average model calls per request: 4.8)
- Estimated total cost: $0.0000 (OpenRouter-reported `usage.cost`; all configured models are `:free` variants, priced at $0)
- Estimated cost per request: $0.0000
- Failed/retried attempts (HTTP or timeout errors, no tokens recorded): 13
- Case outcome modes: {"model": 10}  (`deterministic_fallback` = model unavailable, rule-based planner used, 0 tokens)
- Cached replays: cases re-read from `code/.cache/cases` reuse recorded usage from their original model call, not new spend.
