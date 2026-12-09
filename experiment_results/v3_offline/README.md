# V3 offline benchmark replay

From the repository root, use Python 3.11 or newer.

```bash
python3 scripts/plan_selection_experiment_v3.py --replay
```

This reads the [checked-in fixture](fixture.json) and prints a JSON summary. It needs no package installation, `.env` file, credentials or network access. The command scores saved responses with the same parser, alignment calculation, and aggregation used by V3. It uses the recorded candidate order and scoring weights. It leaves the input intact.

The following commands check the complete summary against the checked-in output.

```bash
python3 -I -S scripts/plan_selection_experiment_v3.py --replay \
  | diff - experiment_results/v3_offline/expected_summary.json
python3 -S -m unittest tests.test_v3_offline_replay
```

## What the fixture contains

Three layouts came from the existing A* generator using base seed `43`. Two met the candidate diversity check and one was rejected. The fixture saves layouts, obstacles, paths, presentation order, hidden scoring rules, exact prompt text and scripted responses. It also includes deterministic simulator outcomes used to check the fixture geometry. Those outcomes are separate from V3's contextual alignment score.

Nine trials were planned. Six were attempted in the fixture, four were scored, one represents a provider request failure, and one contains a malformed reply. Three of the four scored choices were within the configured regret tolerance. These counts verify the replay. The responses are synthetic and provide no evidence about a model's performance.

## Replay a future run

The live V3 runner saves its configuration, source revision when available, scenario seeds and geometry, prompts, raw responses, failures and metrics in its timestamped `_results.json` file. The completed JSON is saved before the Markdown report. The report shows planned, attempted and scored trials, with request failures and invalid responses counted separately. Confidence distributions are compared only across contexts with scored replies. Pass the JSON to the same command to recompute the analysis offline.

```bash
python3 scripts/plan_selection_experiment_v3.py --replay path/to/plan_selection_v3_RUN_results.json
```

Keep the original output for each run. The repository ignores new run JSON files by default. Review recorded responses and error messages before sharing an export. The [November 2025 report](../plan_selection_v3_20251130_192951_report.md) precedes this capture format. Its historical metrics require the original run records.
