# Which weeks of reviews can a forecast use?

For a forecast in week `t`, the review window covers exactly four weeks, from `t − d − 4` through `t − d − 1`, inclusive. The delay `d` is zero or one week. With no extra delay, a forecast for week 5 uses weeks 1 through 4. With a one-week delay, it uses weeks 0 through 3.

## Assumptions and scope

The product and delivery features use the same four-week window as all other review features. The `features` function in `study.py` keeps target weeks starting at week 5. Each category has one row per week in Monday order. A week with no orders or reviews has a zero count for that measure. The model assumes that a positive pandas shift retrieves earlier rows and that a trailing sum includes the current row.

Lean proves the window bounds for every input that satisfies these assumptions. The model uses unbounded integers. The observed panel covers weeks 0 through 85, so only those weeks have an interpretation in this study.

## Verification results

- The Lean kernel rechecked 19 declarations against the model of the code at `4a411fa`. The category analysis uses the same forecasts and cutoff. The model used no extra axioms and left no proofs unfinished. A separate finite check covered 720 combinations.
- Each of the six deliberate changes to a copy of the model caused a proof or check to fail. Detecting a change does not by itself prove the altered statement false.
- The Python implementation agreed with the model on 20 boundary cases and 256 generated cases. Eight separate caller examples also matched. These comparisons cover the cases tested. Neither the Python indices nor the model impose a fixed bit width.

The proof covers the week indices. It cannot establish when reviews appeared online, whether pandas implements the assumed operations correctly, whether a score captures sentiment, or whether an estimate is causal. The proof specification received no separate independent review.

## Repeat the checks

The Python study runs without Lean. To repeat the full verification, activate the virtual environment at the repository root. Set `SKILL` to the absolute path of the `formal-verify` directory in your `agent-formal-verify` installation.

```bash
bash "$SKILL/scripts/setup.sh" lean "$PWD/lean"
bash "$SKILL/scripts/lean-check.sh" "$PWD/lean"
python "$SKILL/scripts/complete.py" lean/Model/ReviewWindow.lean --new --no-fixes \
  --contract checks/window_cases.json ce645f61387d89323af5368ee8dcf8e14cdaddcee97f6cbda4cbe86df276d41e \
  -- python -B -m checks.window_probe
python -m pytest -q -W error
```

The original run reported `SUMMARY 6 of 6 mutations detected`, `CONTRACT PASS`, and `COMPLETE`.
