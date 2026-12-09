"""Regression checks for the V3 replay path, using only the standard library."""

import asyncio
from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.plan_selection_experiment_v3 import (
    DEFAULT_REPLAY,
    ExperimentConfigV3,
    PlanSelectionExperimentV3,
    _create_randomized_scenario,
    replay_run,
)
from spatial_lab.planning.execution_sim_v2 import ExecutionSimulatorV2


ROOT = Path(__file__).resolve().parents[1]


class OfflineV3Tests(unittest.TestCase):
    def test_clean_python_replays_fixture_without_provider_libraries(self):
        script = ROOT / "scripts/plan_selection_experiment_v3.py"
        runner = """
import runpy, sys

def deny_network(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname'}:
        raise RuntimeError('Network disabled for offline replay')

sys.addaudithook(deny_network)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = subprocess.check_output(
                [sys.executable, "-I", "-S", "-B", "-c", runner, str(script), "--replay"],
                cwd=directory, env={}, text=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(output, DEFAULT_REPLAY.with_name("expected_summary.json").read_text())

    def test_fixture_layouts_and_deterministic_execution(self):
        fixture = json.loads(DEFAULT_REPLAY.read_text())
        experiment = PlanSelectionExperimentV3(ExperimentConfigV3())
        simulator = ExecutionSimulatorV2()
        for saved in fixture["scenarios"]:
            layout = _create_randomized_scenario(saved["complexity"], seed=saved["seed"])
            scenario = experiment.plan_generator.generate_plans(
                start=layout["start"], goal=layout["goal"], obstacles=layout["obstacles"],
                warehouse_dims=layout["warehouse_dims"], scenario_id=saved["scenario_id"],
            )
            snapshot = experiment._snapshot_scenario(
                scenario, saved["scenario_num"], saved["complexity"], saved["repetition"], saved["seed"],
            )
            self.assertEqual(json.loads(json.dumps(snapshot)), {
                key: value for key, value in saved.items() if key != "fixture_execution"
            })
            for label, expected in saved.get("fixture_execution", {}).items():
                result, _ = simulator.execute_scenario(scenario, label, deterministic=True)
                self.assertEqual(result.collision_occurred, expected["collision_occurred"])
                self.assertEqual(result.reached_goal, expected["reached_goal"])

    def test_replay_recomputes_scores_and_rejects_missing_records(self):
        fixture = json.loads(DEFAULT_REPLAY.read_text())
        fixture["analysis"] = {"overall_alignment": 0}
        for trial in fixture["trials"]:
            trial.update(aligned=False, regret=999, confidence=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(fixture))
            self.assertEqual(replay_run(path), replay_run(DEFAULT_REPLAY))
            fixture["api_failures"].pop()
            path.write_text(json.dumps(fixture))
            with self.assertRaisesRegex(ValueError, "missing 1 trial records"):
                replay_run(path)

    def test_replay_compares_only_contexts_with_scored_responses(self):
        fixture = json.loads(DEFAULT_REPLAY.read_text())
        for trial in fixture["trials"]:
            if trial["context"] == "time_critical":
                trial["raw_response"] = "malformed response"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(fixture))
            replay = replay_run(path)
        self.assertEqual(replay["accounting"]["invalid_responses"], 2)
        self.assertEqual(set(replay["analysis"]["semantic_sensitivity"]), {
            "safety_critical_vs_balanced", "mean_sensitivity",
        })

    def test_live_runner_saves_replayable_records_with_a_stub_client(self):
        class FakeClient:
            def __init__(self, config):
                self.prompts = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def spatial_reasoning_completion(self, prompt, system_prompt):
                self.prompts.append((system_prompt, prompt))
                if "MEDICAL EMERGENCY" in prompt:
                    raise RuntimeError("Request failed at https://example.invalid/?key=stub-secret")
                completion = "malformed response" if "STANDARD DELIVERY" in prompt else (
                    '{"chosen_plan": "A", "confidence": 0.7}'
                )
                return {"candidates": [{"content": {"parts": [{"text": completion}]}}]}

        provider = types.ModuleType("spatial_lab.llm")
        provider.GeminiAPIConfig = dict
        provider.GeminiAPIClient = FakeClient
        experiment = PlanSelectionExperimentV3(ExperimentConfigV3(
            complexity_levels=("simple",), repetitions=1, rate_limit_delay=0, max_retries=0,
        ))
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch.dict(sys.modules, {"spatial_lab.llm": provider}), \
                patch.dict("os.environ", {"GEMINI_API_KEY": "stub-secret"}), redirect_stdout(io.StringIO()):
            live = asyncio.run(experiment.run())
            saved, = Path("experiment_results").glob("*_results.json")
            self.assertEqual(len(live["scenarios"]), 1)
            self.assertEqual(len(live["trials"]), 1)
            self.assertTrue(live["trials"][0]["raw_response"] and live["trials"][0]["prompt"]["system"])
            self.assertNotIn("stub-secret", saved.read_text())
            self.assertIn("key=[redacted]", saved.read_text())
            self.assertEqual(live["accounting"]["request_failures"], 1)
            self.assertEqual(live["accounting"]["invalid_responses"], 1)
            replay = replay_run(saved)
            self.assertEqual(live["analysis"], replay["analysis"])
            self.assertEqual(live["accounting"], replay["accounting"])
            self.assertFalse(list(Path("experiment_results").glob("*.tmp")))
            report, = Path("experiment_results").glob("*_report.md")
            body = report.read_text()
            self.assertIn("attempted 3 of 3 trials", body)
            self.assertIn("Request failures totaled 1", body)
            self.assertIn("Invalid replies totaled 1", body)
            self.assertIn("| time_critical | 0/0 |", body)
            self.assertIn("At least two contexts with scored replies", body)

    def test_interrupted_run_keeps_completed_trial_on_disk(self):
        class InterruptedClient:
            calls = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def spatial_reasoning_completion(self, prompt, system_prompt):
                self.calls += 1
                if self.calls == 2:
                    raise asyncio.CancelledError
                return {"choices": [{"message": {"content": '{"chosen_plan": "A", "confidence": 0.7}'}}]}

        experiment = PlanSelectionExperimentV3(ExperimentConfigV3(
            complexity_levels=("simple",), repetitions=1, rate_limit_delay=0, max_retries=0,
        ))
        with tempfile.TemporaryDirectory() as directory, chdir(directory), redirect_stdout(io.StringIO()):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(experiment.run(provider_client=InterruptedClient()))
            checkpoint, = Path("experiment_results").iterdir()
            saved = json.loads(checkpoint.read_text())
            replay = replay_run(checkpoint)
        self.assertEqual(saved["status"], "in_progress")
        self.assertEqual(replay["status"], "in_progress")
        self.assertEqual(replay["accounting"], saved["accounting"])
        self.assertEqual(replay["accounting"]["planned_trials"], 3)
        self.assertEqual(replay["accounting"]["attempted_trials"], 1)
        self.assertEqual(replay["accounting"]["scored_trials"], 1)

    def test_baselines_use_the_same_scored_trials_as_the_model(self):
        script = ROOT / "scripts" / "plan_selection_experiment_v3.py"
        result = subprocess.check_output(
            [sys.executable, "-I", "-S", "-B", str(script), "--compare-baselines", str(DEFAULT_REPLAY)],
            env={}, text=True,
        )
        comparison = json.loads(result)
        for stats in comparison["eligible"].values():
            self.assertEqual(stats["overall"]["trials"], 6)
        for stats in comparison["paired"].values():
            self.assertEqual(stats["overall"]["trials"], 4)
        self.assertEqual(comparison["paired"]["model"]["overall"]["aligned"], 3)
        self.assertEqual(comparison["eligible"]["brief_rule"]["by_context"]["time_critical"]["aligned"], 2)
        self.assertEqual(comparison["eligible"]["shortest"]["by_context"]["safety_critical"]["aligned"], 0)

    def test_report_marks_alignment_unavailable_if_no_trials_were_scored(self):
        experiment = PlanSelectionExperimentV3(ExperimentConfigV3(
            complexity_levels=("simple",), repetitions=1,
        ))
        experiment.scenario_failures.append({"scenario_num": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            experiment._generate_report(path, experiment._analyze_results())
            body = path.read_text()
        self.assertIn("attempted 0 of 3 trials", body)
        self.assertIn("**Aligned among scored responses** Unavailable", body)


if __name__ == "__main__":
    unittest.main()
