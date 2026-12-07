# Calibration reproducibility

The numerical results in the [November 2025 report](SCIENTIFIC_REPORT.md) could not be reproduced from the public repository. Its original trial file, `calibration_20251127_103727_results.json`, is absent from the public branch and tag history, and no release includes it. The associated metrics and analysis JSON files are also absent. The repository ignores `experiment_results/*.json` by default.

## Checks completed offline

- The scenario generator produced 144 scenarios with seed 42, four repeats for every combination of four complexities, three prompt conditions and three distance bands.
- The scoring code ran on synthetic trial rows, including the string form of booleans written by older JSON exports. This verifies the replay path and leaves the historical measurements unverified.
- The reported change from 0.217 to 0.147 is a 32.3% relative decrease. That arithmetic uses the report’s rounded values.
- The reported Brier score of 0.202 is inconsistent with the reported sample size, mean confidence, accuracy, Pearson correlation and t statistic if they came from the same 144 rows with confidences in `[0, 1]`. Under that assumption the other relationships imply a Brier score of about 0.146–0.147, even allowing for the reported rounding. This diagnostic identifies a mismatch. The original rows are needed to determine which reported values differ or whether they used different trial subsets.

### How the consistency check works

Let `p` be mean accuracy, `m` mean confidence, `b` the Brier score, `n` the number of trials, `t` the one-sample t statistic, and `r` Pearson’s correlation between confidence and correctness. For the script’s one-sample test on absolute prediction errors, the mean absolute error must equal `sqrt(b × t² / (t² + n − 1))`. With binary outcomes and confidence in `[0, 1]`, that mean error also equals `m + p − 2 × E[confidence × correctness]`. This determines the covariance between confidence and correctness. The reported correlation then determines confidence variance, which can be substituted into the Brier formula `Var(confidence) + p × (1 − p) − 2 × Cov(confidence, correctness) + (m − p)²`. Using the reported values gives about 0.1465 in place of 0.202.

The code’s t test and ANOVAs use per-trial absolute prediction error, while expected calibration error (ECE) pools confidence and accuracy within bins. The historical significance tests therefore do not directly test ECE. The report describes one model and counts destination error under two units as correct. This endpoint measure gives no direct evidence of collision avoidance or waypoint compliance.

## Replay an original run

With NumPy, SciPy and `python-dotenv` installed, run this from the repository root after recovering the original `_results.json` file.

```bash
python3 scripts/calibration_experiment.py --replay /path/to/calibration_20251127_103727_results.json
```

The command reads the saved trial rows, prints metrics and statistical summaries, and counts rows marked `action: error`. Replay includes those attempts in the denominator, matching the live scoring implementation. Undefined statistics appear as `null`. The command makes no provider calls and leaves the original file intact. Compare the output against the report before using the figures as reproduced results.

A new Groq run requires credentials and collects new model responses. It can test whether the findings recur. It cannot reconstruct the responses to the historical run.
