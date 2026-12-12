# Token usage and cost

Final full-dataset run (`python code/main.py --mode agent`, 28 requests) that produced the submitted `output.csv`.
Source: `code/evaluation/usage_raw.json` (usage fields returned by OpenRouter per call; nothing estimated by hand).

| Provider | Model | Model calls | Input tokens | Output tokens | Total tokens | Reported cost |
|---|---|---|---|---|---|---|
| OpenRouter | meta/muse-ember-1.1:free | 159 | 502600 | 194266 | 696866 | $0.0000 |
| **Total** | | **159** | **502600** | **194266** | **696866** | **$0.0000** |

- Requests in run: 28
- Average tokens per request: 24888 (average model calls per request: 5.7)
- Estimated total cost: $0.0000 (OpenRouter-reported `usage.cost`; all configured models are `:free` variants, priced at $0)
- Estimated cost per request: $0.0000
- Failed/retried attempts (HTTP or timeout errors, no tokens recorded): 28
- Case outcome modes: {"deterministic_fallback": 2, "model": 26}  (`deterministic_fallback` = model unavailable, rule-based planner used, 0 tokens)
- Cached replays: cases re-read from the run cache reuse the usage recorded at their original model call, not new spend.
- Batched decision calls (up to 4 compatible cases per call) are charged to their cases in equal shares (`shared_by` in `usage_raw.json`); totals above are exact.

## Run performance (this invocation of `python code/main.py`)

- Workers: 4, decision batch size: up to 4; elapsed this invocation: 696.1 s (24.86 s per request; cases served from the persistent case cache cost no time)
- Persistent case-cache hit rate: 0.0%; investigation-cache hits: 0
- Decision batches: 8 calls, size histogram {'4': 4, '3': 4}; unusable batch outputs: 3; solo retries: 9
- In-memory data/evidence cache hit rates: ad_limit 34% (49/146), brief 86% (38/44), creative_analysis 78% (14/18), evidence 50% (28/56), outcome 0% (0/100), secondary 0% (0/100)
- Model latency per call (seconds): mean 11.86, sum 1885.6
- Failed attempts retried with backoff or fallback model: 28
