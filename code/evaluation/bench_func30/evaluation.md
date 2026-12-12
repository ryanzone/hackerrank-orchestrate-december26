# Evaluation: one verdict per scored case

Layer 1 (`main.py`): citations exist and are dated on/before `as_of`; budget, scope cap, ad limit, eligibility; funded ads have confirmed primary and passing secondary; comparison/test design complete.
Layer 2 (`independent.py`, no shared code with the agent): re-derives the feasible set and metrics from raw sqlite; compares the plan with an independent optimum (Q1); verifies creative timestamps and quoted copy against records (I13/I14); checks comparison IDs, test-cost arithmetic (T1/T2), rationale dollar figures (R1) and that the model actually investigated with tools (A1-A5).
FAIL = hard-constraint or evidence violation. WARN = soft finding (quality gap, untraceable figure, model fallback). PASS = nothing found. PASS means no check found a problem, not that the plan is optimal.

| case_id | mode | verdict | findings |
|---|---|---|---|
| case_37 | model | PASS | all checks passed |
| case_38 | model | PASS | all checks passed |
| case_41 | model | PASS | all checks passed |
| case_43 | model | PASS | all checks passed |
| case_49 | model | PASS | all checks passed |
| case_52 | deterministic_fallback | WARN | A1 model failed; deterministic fallback used |
| case_94 | model | PASS | all checks passed |
| case_99 | model | PASS | all checks passed |
| case_112 | model | PASS | all checks passed |
| case_117 | model | PASS | all checks passed |
| case_134 | model | PASS | all checks passed |
| case_139 | model | PASS | all checks passed |
| case_214 | model | PASS | all checks passed |
| case_360 | model | PASS | all checks passed |
| case_385 | model | PASS | all checks passed |
| case_411 | model | PASS | all checks passed |
| case_457 | deterministic_fallback | WARN | A1 model failed; deterministic fallback used |
| case_483 | model | PASS | all checks passed |
| case_526 | model | PASS | all checks passed |
| case_533 | model | PASS | all checks passed |
| case_538 | model | PASS | all checks passed |
| case_543 | model | PASS | all checks passed |
| case_618 | model | PASS | all checks passed |
| case_622 | model | PASS | all checks passed |
| case_638 | model | PASS | all checks passed |
| case_639 | model | WARN | Q1 plan expects 0.0 outcomes vs independent reference 35.0 |
| case_640 | model | PASS | all checks passed |
| case_641 | model | PASS | all checks passed |

**Summary:** 28 cases, PASS=25, WARN=3, FAIL=0
