# Evaluation: one verdict per scored case

Layer 1 (`main.py`): citations exist and are dated on/before `as_of`; budget, scope cap, ad limit, eligibility; funded ads have confirmed primary and passing secondary; comparison/test design complete.
Layer 2 (`independent.py`, no shared code with the agent): re-derives the feasible set and metrics from raw sqlite; compares the plan with an independent optimum (Q1); verifies creative timestamps and quoted copy against records (I13/I14); checks comparison IDs, test-cost arithmetic (T1/T2), rationale dollar figures (R1) and that the model actually investigated with tools (A1-A5).
FAIL = hard-constraint or evidence violation. WARN = soft finding (quality gap, untraceable figure, model fallback). PASS = nothing found. PASS means no check found a problem, not that the plan is optimal.

| case_id | mode | verdict | findings |
|---|---|---|---|
| case_36 | model | WARN | R1 rationale dollar figures not traceable to records/plan: ['22', '449.35', '25', '397.14'] |
| case_37 | model | PASS | all checks passed |
| case_38 | model | PASS | all checks passed |
| case_41 | model | PASS | all checks passed |
| case_43 | model | PASS | all checks passed |
| case_44 | model | WARN | R1 rationale dollar figures not traceable to records/plan: ['22', '25', '584.5', '520.1'] |
| case_46 | model | PASS | all checks passed |
| case_47 | model | PASS | all checks passed |
| case_48 | model | PASS | all checks passed |
| case_49 | model | PASS | all checks passed |

**Summary:** 10 cases, PASS=8, WARN=2, FAIL=0
