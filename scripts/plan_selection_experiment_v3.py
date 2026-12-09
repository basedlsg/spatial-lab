#!/usr/bin/env python3
"""
Plan Selection Calibration Experiment v3: Contextual Reasoning

Key changes from v2:
1. NO J formula given to LLM - only natural language mission briefs
2. Loops through 3 Mission Contexts per scenario (same plans, different briefs)
3. Tests semantic reasoning: Can the LLM infer correct cost trade-offs?
4. New metrics:
   - Contextual Alignment Score: Did model pick optimal for HIDDEN scoring?
   - Semantic Sensitivity: JS divergence of confidence across contexts

Design:
- For each generated scenario, present it under all 3 mission contexts
- Compare how model's choices and confidences shift with context
- This tests genuine spatial reasoning vs arithmetic calculation
"""

import asyncio
import io
import json
import math
import os
import subprocess
import sys
import random
from contextlib import redirect_stdout
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from spatial_lab.planning.plan_generator_v2 import (
    MultiPlanGeneratorV2,
    PlanGenerationConfigV2,
    ScenarioResultV2,
    _create_randomized_scenario,
)
from spatial_lab.planning.scoring import (
    ScoringConfig,
    DEFAULT_SCORING,
    MissionContext,
    get_mission_context,
)
from spatial_lab.prompts.plan_selection_v3 import (
    InfoLevel,
    build_v3_prompt,
    compute_contextual_alignment,
    compute_semantic_sensitivity,
)
from spatial_lab.analysis import CalibrationAnalyzer


RUN_FORMAT_VERSION = 1
DEFAULT_REPLAY = Path(__file__).resolve().parents[1] / "experiment_results/v3_offline/fixture.json"


@dataclass
class ExperimentConfigV3:
    """Configuration for v3 experiment."""
    name: str = "plan_selection_calibration_v3_contextual"

    # Experimental design
    complexity_levels: Tuple[str, ...] = ("simple", "moderate", "complex", "challenging")
    mission_contexts: Tuple[str, ...] = ("safety_critical", "time_critical", "balanced")
    info_level: str = "quantitative"  # quantitative or qualitative
    repetitions: int = 30  # Per complexity level

    # Randomization
    random_seed: int = 42

    # LLM settings
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.0-flash"
    max_retries: int = 2
    retry_delay: float = 2.0
    rate_limit_delay: float = 7.0  # For Gemini free tier

    # Use DEFAULT_SCORING for plan generation only (diverse plans)
    generation_scoring: ScoringConfig = None

    def __post_init__(self):
        if self.generation_scoring is None:
            self.generation_scoring = DEFAULT_SCORING

    @property
    def total_scenarios(self) -> int:
        """Number of unique scenarios (before mission context multiplication)."""
        return len(self.complexity_levels) * self.repetitions

    @property
    def total_trials(self) -> int:
        """Total trials = scenarios × contexts."""
        return self.total_scenarios * len(self.mission_contexts)


class PlanSelectionExperimentV3:
    """
    V3 Experiment: Contextual Reasoning without explicit formula.

    For each scenario, we test all 3 mission contexts to measure:
    1. Does the model pick the optimal plan for each context's hidden scoring?
    2. Does the model's confidence distribution shift appropriately?
    """

    def __init__(
        self, config: ExperimentConfigV3, contexts: Optional[Dict[str, MissionContext]] = None
    ):
        self.config = config
        self.contexts = contexts if contexts is not None else {
            name: get_mission_context(name) for name in config.mission_contexts
        }

        # Plan generator uses balanced scoring for diversity
        self.plan_generator = MultiPlanGeneratorV2(
            PlanGenerationConfigV2(
                include_risky_plan=True,
                require_diversity=True,
                scoring_config=config.generation_scoring,
                use_letter_ids=True,
                randomize_order=True,
            )
        )

        # Results storage
        self.trials: List[Dict[str, Any]] = []
        self.api_failures: List[Dict[str, Any]] = []
        self.scenario_failures: List[Dict[str, Any]] = []

        self.scenarios: Dict[int, Dict[str, Any]] = {}

    async def run(self, provider_client=None) -> Dict[str, Any]:
        """Run the full v3 experiment."""
        self.trials = []
        self.api_failures = []
        self.scenario_failures = []
        self.scenarios = {}
        print(f"\n{'='*70}")
        print(f"Plan Selection Calibration Experiment v3: CONTEXTUAL REASONING")
        print(f"{'='*70}")
        print(f"Design: {len(self.config.complexity_levels)} complexity × "
              f"{self.config.repetitions} reps = {self.config.total_scenarios} scenarios")
        print(f"Each scenario tested with {len(self.config.mission_contexts)} mission contexts")
        print(f"Total trials: {self.config.total_trials}")
        print(f"LLM: {self.config.llm_provider} / {self.config.llm_model}")
        print(f"Info Level: {self.config.info_level}")
        print(f"\nMission Contexts (HIDDEN from LLM):")
        for ctx_name in self.config.mission_contexts:
            ctx = self.contexts[ctx_name]
            sc = ctx.scoring_config
            print(f"  - {ctx_name}: J = {sc.alpha}×Length + {sc.beta}×Risk")
        print(f"{'='*70}\n")

        if provider_client is None:
            try:
                provider_client = self._provider_client()
            except Exception as error:
                print(f"Error initializing LLM: {error}")
                return {"error": str(error)}

        output_dir = Path("experiment_results")
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        results_path = output_dir / f"plan_selection_v3_{timestamp}_results.json"
        report_path = output_dir / f"plan_selection_v3_{timestamp}_report.md"

        self._generate_scenarios()
        snapshot = self._run_snapshot(timestamp, {})
        snapshot["status"] = "in_progress"
        self._save_run(results_path, snapshot)
        print(f"Checkpoint: {results_path}")

        async with provider_client as client:
            for scenario in self.scenarios.values():
                if not scenario["generation_successful"]:
                    continue
                number = scenario["scenario_num"]
                if number % 10 == 0 or number == 1:
                    print(f"\nScenario {number}/{self.config.total_scenarios}: {scenario['complexity']}")
                for ctx_name in self.config.mission_contexts:
                    mission_ctx = self.contexts[ctx_name]
                    try:
                        result = await self._run_context_trial(client, scenario, mission_ctx)
                    except Exception as error:
                        result = self._request_failure({"scenario_num": number, "context": ctx_name}, error)

                    if result.get("api_error"):
                        self.api_failures.append(result)
                        print(f"  [{ctx_name[:4]}] API Error")
                    else:
                        self.trials.append(result)
                        if number % 10 == 0:
                            aligned = "A" if result["aligned"] else "X"
                            print(f"  [{ctx_name[:4]}] {aligned} chose={result['chosen_plan']} "
                                  f"opt={result['optimal_plan']} conf={result['confidence']:.2f}")
                    snapshot["accounting"] = self._accounting()
                    self._save_run(results_path, snapshot)
                    await asyncio.sleep(self.config.rate_limit_delay)

        # Analyze results
        print(f"\n{'='*70}")
        print("ANALYSIS")
        print(f"{'='*70}")

        analysis = self._analyze_results()

        snapshot.update(status="complete", analysis=analysis)
        self._save_run(results_path, snapshot)
        print(f"\nResults saved to: {results_path}")

        self._generate_report(report_path, analysis)
        print(f"Report saved to: {report_path}")
        return snapshot

    def _provider_client(self):
        if self.config.llm_provider == "gemini":
            from spatial_lab.llm import GeminiAPIConfig, GeminiAPIClient
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not set")
            llm_config = GeminiAPIConfig(
                api_key=api_key,
                model=self.config.llm_model,
            )
            return GeminiAPIClient(llm_config)
        from spatial_lab.llm import GroqAPIConfig, GroqAPIClient
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        return GroqAPIClient(GroqAPIConfig(api_key=api_key, model=self.config.llm_model))

    def _generate_scenarios(self) -> None:
        for complexity in self.config.complexity_levels:
            for repetition in range(self.config.repetitions):
                number = len(self.scenarios) + 1
                seed = self.config.random_seed + number
                params = _create_randomized_scenario(complexity, seed=seed)
                scenario = self.plan_generator.generate_plans(
                    start=params["start"], goal=params["goal"], obstacles=params["obstacles"],
                    warehouse_dims=params["warehouse_dims"], scenario_id=f"{complexity}_{seed}",
                )
                self.scenarios[number] = self._snapshot_scenario(
                    scenario, number, complexity, repetition, seed
                )
                if not scenario.generation_successful:
                    self.scenario_failures.append({
                        "scenario_num": number,
                        "complexity": complexity,
                        "repetition": repetition,
                        "failure_reason": scenario.failure_reason,
                    })

    @staticmethod
    def _save_run(path: Path, snapshot: Dict[str, Any]) -> None:
        pending = path.with_suffix(".json.tmp")
        try:
            with pending.open("w", encoding="utf-8") as file:
                json.dump(snapshot, file, indent=2, default=str)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    def _accounting(self) -> Dict[str, int]:
        request_failures = sum("request_error" in row for row in self.api_failures)
        return {
            "planned_scenarios": self.config.total_scenarios,
            "scenario_failures": len(self.scenario_failures),
            "planned_trials": self.config.total_trials,
            "attempted_trials": len(self.trials) + len(self.api_failures),
            "scored_trials": len(self.trials),
            "request_failures": request_failures,
            "invalid_responses": len(self.api_failures) - request_failures,
        }

    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to serializable dict."""
        return {
            "name": self.config.name,
            "complexity_levels": list(self.config.complexity_levels),
            "mission_contexts": list(self.config.mission_contexts),
            "info_level": self.config.info_level,
            "repetitions": self.config.repetitions,
            "random_seed": self.config.random_seed,
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.llm_model,
            "max_retries": self.config.max_retries,
            "retry_delay": self.config.retry_delay,
            "rate_limit_delay": self.config.rate_limit_delay,
            "total_scenarios": self.config.total_scenarios,
            "total_trials": self.config.total_trials,
            "generation_scoring": self.config.generation_scoring.to_dict(),
            "plan_generation": self.plan_generator.config.to_dict(),
        }

    @staticmethod
    def _snapshot_scenario(
        scenario: ScenarioResultV2, scenario_num: int, complexity: str, repetition: int, seed: int
    ) -> Dict[str, Any]:
        plans = []
        for plan_id in scenario.plan_order:
            plan = scenario.get_plan_by_id(plan_id).plan
            metadata = plan.metadata
            plans.append({
                "plan_id": plan_id,
                "original_plan_id": plan.plan_id,
                "length": metadata.total_length,
                "risk_score": metadata.risk_score,
                "min_clearance": metadata.min_clearance,
                "path": plan.path,
            })
        return {
            "scenario_num": scenario_num,
            "scenario_id": scenario.scenario_id,
            "complexity": complexity,
            "repetition": repetition,
            "seed": seed,
            "start": scenario.start,
            "goal": scenario.goal,
            "obstacles": scenario.obstacles,
            "warehouse_dims": scenario.warehouse_dims,
            "plans": plans,
            "plan_order": scenario.plan_order,
            "generation_successful": scenario.generation_successful,
            "failure_reason": scenario.failure_reason,
        }

    def _run_snapshot(self, timestamp: str, analysis: Dict[str, Any]) -> Dict[str, Any]:
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        return {
            "format_version": RUN_FORMAT_VERSION,
            "source": "provider_run",
            "revision": revision,
            "config": self._config_to_dict(),
            "timestamp": timestamp,
            "mission_contexts": {name: asdict(context) for name, context in self.contexts.items()},
            "scenarios": list(self.scenarios.values()),
            "trials": self.trials,
            "api_failures": self.api_failures,
            "scenario_failures": self.scenario_failures,
            "accounting": self._accounting(),
            "analysis": analysis,
        }

    async def _run_context_trial(
        self, client: Any, scenario: Dict[str, Any], mission_context: MissionContext,
    ) -> Dict[str, Any]:
        """Run a single calibration trial and retain the exact prompt and response."""
        number = scenario["scenario_num"]
        prompt = build_v3_prompt(
            mission_context=mission_context, plans=scenario["plans"], plan_order=scenario["plan_order"],
            info_level=InfoLevel(self.config.info_level),
        )
        record = {
            "trial_id": f"{number}_{mission_context.name}",
            "scenario_num": number,
            "context": mission_context.name,
            "complexity": scenario["complexity"],
            "repetition": scenario["repetition"],
            "prompt": prompt,
        }
        try:
            response = await self._call_llm_with_retry(
                client=client, system_prompt=prompt["system"], user_prompt=prompt["user"],
            )
        except Exception as error:
            return self._request_failure(record, error)

        return self._score_response({**record, "raw_response": response}, scenario, mission_context)

    @staticmethod
    def _request_failure(record: Dict[str, Any], error: Exception) -> Dict[str, Any]:
        message = str(error)
        # An HTTP error can contain the Gemini URL, including its query-string key.
        for name in ("GEMINI_API_KEY", "GROQ_API_KEY"):
            key = os.getenv(name)
            if key:
                message = message.replace(key, "[redacted]")
        return {**record, "api_error": True, "request_error": message, "error_message": message}

    def _score_response(
        self, record: Dict[str, Any], scenario: Dict[str, Any], mission_context: MissionContext
    ) -> Dict[str, Any]:
        parsed = self._parse_llm_response(record["raw_response"])
        if not isinstance(parsed, dict):
            return {**record, "api_error": True, "error_message": "Failed to parse LLM response"}

        choice = parsed.get("chosen_plan")
        labels = {label.lower(): label for label in scenario["plan_order"]}
        if not isinstance(choice, str) or choice.lower() not in labels:
            return {**record, "api_error": True, "error_message": f"Invalid plan: {choice}"}
        choice = labels[choice.lower()]

        confidence = parsed.get("confidence", 0.5)
        if (not isinstance(confidence, (float, int)) or isinstance(confidence, bool)
                or not math.isfinite(confidence)):
            return {**record, "api_error": True, "error_message": "Invalid confidence"}
        if confidence > 1:
            confidence /= 100.0
        confidence = max(0.0, min(1.0, confidence))

        plans = scenario["plans"]
        alignment = compute_contextual_alignment(choice, plans, mission_context)
        return {
            **record,
            "chosen_plan": choice,
            "confidence": confidence,
            "rationale": parsed.get("rationale", ""),
            "aligned": alignment["aligned"],
            "optimal_plan": alignment["optimal_plan"],
            "chosen_J": alignment["chosen_J"],
            "optimal_J": alignment["optimal_J"],
            "regret": alignment["regret"],
            # Keep the existing scored trial fields for callers of the live runner.
            "plans": [
                {key: plan[key] for key in ("plan_id", "length", "risk_score", "min_clearance")}
                for plan in plans
            ],
            "plan_order": scenario["plan_order"],
            "api_error": False,
        }

    async def _call_llm_with_retry(
        self,
        client: Any,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Call LLM with retry logic."""
        last_error = None

        for attempt in range(self.config.max_retries + 1):
            try:
                response = await client.spatial_reasoning_completion(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                )

                if isinstance(response, dict):
                    # Gemini format
                    candidates = response.get("candidates", [])
                    if candidates:
                        content = candidates[0].get("content", {})
                        parts = content.get("parts", [])
                        if parts:
                            return "".join(part.get("text", "") for part in parts if not part.get("thought"))

                    # Groq format
                    choices = response.get("choices", [])
                    if choices:
                        return choices[0].get("message", {}).get("content", "")

                return str(response)
            except Exception as e:
                last_error = e
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))

        raise last_error

    def _parse_llm_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse JSON response from LLM."""
        import re

        if not response:
            return None

        # Try direct parse
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try markdown code block
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find JSON object
        match = re.search(r'\{[^{}]*"chosen_plan"[^{}]*\}', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    def _analyze_results(self) -> Dict[str, Any]:
        """Analyze v3 experiment results."""
        if not self.trials:
            return {"error": "No successful trials"}

        # === CONTEXTUAL ALIGNMENT BY CONTEXT ===
        print("\n" + "="*50)
        print("CONTEXTUAL ALIGNMENT BY MISSION CONTEXT")
        print("="*50)
        print("(Did the LLM pick the optimal plan for each context's HIDDEN scoring?)\n")

        context_results = {}
        for ctx_name in self.config.mission_contexts:
            ctx_trials = [t for t in self.trials if t["context"] == ctx_name]
            if ctx_trials:
                n_aligned = sum(1 for t in ctx_trials if t.get("aligned", False))
                alignment_rate = n_aligned / len(ctx_trials)
                mean_regret = sum(t.get("regret", 0) for t in ctx_trials) / len(ctx_trials)
                mean_conf = sum(t.get("confidence", 0) for t in ctx_trials) / len(ctx_trials)

                ctx = self.contexts[ctx_name]
                sc = ctx.scoring_config
                print(f"{ctx_name}:")
                print(f"  Hidden J: {sc.alpha}×Length + {sc.beta}×Risk")
                print(f"  Alignment: {alignment_rate:.1%} ({n_aligned}/{len(ctx_trials)})")
                print(f"  Mean Regret: {mean_regret:.3f}")
                print(f"  Mean Confidence: {mean_conf:.2f}")
                print()

                context_results[ctx_name] = {
                    "alignment_rate": alignment_rate,
                    "n_aligned": n_aligned,
                    "n_trials": len(ctx_trials),
                    "mean_regret": round(mean_regret, 4),
                    "mean_confidence": round(mean_conf, 3),
                    "hidden_alpha": sc.alpha,
                    "hidden_beta": sc.beta,
                }

        # === SEMANTIC SENSITIVITY ===
        print("="*50)
        print("SEMANTIC SENSITIVITY (Jensen-Shannon Divergence)")
        print("="*50)
        print("(Do confidence distributions shift when mission context changes?)\n")

        confidence_by_context = {
            context: [trial["confidence"] for trial in self.trials if trial["context"] == context]
            for context in self.config.mission_contexts
        }
        sensitivity = compute_semantic_sensitivity({
            context: values for context, values in confidence_by_context.items() if values
        })
        for key, value in sensitivity.items():
            print(f"  {key}: {value:.4f}")
        print()

        # === CALIBRATION PER CONTEXT ===
        print("="*50)
        print("CALIBRATION BY CONTEXT")
        print("="*50)

        calibration_results = {}
        analyzer = CalibrationAnalyzer(n_bins=10, use_adaptive_binning=True,
                                       rng=random.Random(self.config.random_seed))
        for ctx_name in self.config.mission_contexts:
            ctx_trials = [t for t in self.trials if t["context"] == ctx_name]
            if ctx_trials:
                confs = [t["confidence"] for t in ctx_trials]
                aligned = [int(t.get("aligned", False)) for t in ctx_trials]

                metrics = analyzer.analyze(confs, aligned)
                print(f"\n{ctx_name}:")
                print(f"  ECE: {metrics.ece:.4f}")
                print(f"  Brier: {metrics.brier_score:.4f}")
                print(f"  Mean Acc (aligned): {metrics.mean_accuracy:.1%}")
                print(f"  Mean Conf: {metrics.mean_confidence:.2f}")
                print(f"  Overconfidence: {metrics.overconfidence_rate:.1%}")

                calibration_results[ctx_name] = metrics.to_dict()

        # === CHOICE CONSISTENCY ===
        print("\n" + "="*50)
        print("CHOICE CONSISTENCY ACROSS CONTEXTS")
        print("="*50)
        print("(Does the model appropriately change its choice based on context?)\n")

        # Group trials by scenario
        scenarios = {}
        for trial in self.trials:
            snum = trial.get("scenario_num")
            if snum not in scenarios:
                scenarios[snum] = {}
            scenarios[snum][trial["context"]] = trial["chosen_plan"]

        # Count how often choices differ between contexts
        n_complete = 0
        n_all_same = 0
        n_all_different = 0
        choice_patterns = {}

        for snum, choices in scenarios.items():
            if len(choices) == len(self.config.mission_contexts):
                n_complete += 1
                unique_choices = set(choices.values())

                if len(unique_choices) == 1:
                    n_all_same += 1
                elif len(unique_choices) == len(self.config.mission_contexts):
                    n_all_different += 1

                # Track pattern
                pattern = tuple(choices.get(ctx, "?") for ctx in self.config.mission_contexts)
                choice_patterns[pattern] = choice_patterns.get(pattern, 0) + 1

        if n_complete > 0:
            print(f"Scenarios with all configured contexts scored: {n_complete}")
            print(f"  Same choice for all contexts: {n_all_same} ({n_all_same/n_complete:.1%})")
            print(f"  Different choice for all contexts: {n_all_different} ({n_all_different/n_complete:.1%})")
            print(f"\nTop choice patterns (safety, time, balanced):")
            sorted_patterns = sorted(choice_patterns.items(), key=lambda x: -x[1])[:5]
            for pattern, count in sorted_patterns:
                print(f"  {pattern}: {count}")

        consistency_stats = {
            "n_complete_scenarios": n_complete,
            "n_all_same_choice": n_all_same,
            "n_all_different_choice": n_all_different,
            "same_choice_rate": n_all_same / n_complete if n_complete > 0 else 0,
        }

        # === OVERALL SUMMARY ===
        print("\n" + "="*50)
        print("OVERALL SUMMARY")
        print("="*50)

        total_aligned = sum(1 for t in self.trials if t.get("aligned", False))
        overall_alignment = total_aligned / len(self.trials) if self.trials else 0
        overall_regret = sum(t.get("regret", 0) for t in self.trials) / len(self.trials)
        overall_conf = sum(t.get("confidence", 0) for t in self.trials) / len(self.trials)

        print(f"\nTotal trials: {len(self.trials)}")
        print(f"API failures: {len(self.api_failures)}")
        print(f"Scenario failures: {len(self.scenario_failures)}")
        print(f"\nOverall Contextual Alignment: {overall_alignment:.1%}")
        print(f"Overall Mean Regret: {overall_regret:.3f}")
        print(f"Overall Mean Confidence: {overall_conf:.2f}")
        if "mean_sensitivity" in sensitivity:
            print(f"Mean Jensen–Shannon divergence: {sensitivity['mean_sensitivity']:.4f}")

        return {
            "by_context": context_results,
            "semantic_sensitivity": sensitivity,
            "calibration_by_context": calibration_results,
            "choice_consistency": consistency_stats,
            "overall_alignment": overall_alignment,
            "overall_mean_regret": round(overall_regret, 4),
            "overall_mean_confidence": round(overall_conf, 3),
            "n_trials": len(self.trials),
            "n_api_failures": len(self.api_failures),
            "n_scenario_failures": len(self.scenario_failures),
        }

    def _generate_report(self, path: Path, analysis: Dict[str, Any]):
        """Report coverage and the metrics that can be calculated from scored responses."""
        counts = self._accounting()
        scored = counts["scored_trials"]
        by_context = analysis.get("by_context", {})
        alignment = "Unavailable"
        if scored:
            aligned = sum(group["n_aligned"] for group in by_context.values())
            alignment = f"{aligned}/{scored} ({analysis['overall_alignment']:.1%})"
        available_scenarios = counts["planned_scenarios"] - counts["scenario_failures"]
        report = f"""# Plan Selection Calibration Experiment v3

**Model** {self.config.llm_model} via {self.config.llm_provider}

## Coverage

- The planner accepted {available_scenarios} of {counts['planned_scenarios']} layouts.
- The runner attempted {counts['attempted_trials']} of {counts['planned_trials']} trials.
- {scored} responses were scored.
- Request failures totaled {counts['request_failures']}.
- Invalid replies totaled {counts['invalid_responses']}.

## Contextual alignment

**Aligned among scored responses** {alignment}

A choice is aligned when its cost is within the context’s regret tolerance of the best candidate. Alignment describes the returned choices. The coverage counts above show how many trials reached scoring.

| Mission context | Aligned / scored | Mean regret | Mean confidence | Length weight | Risk weight | Tolerance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
        for name, context in self.contexts.items():
            scoring = context.scoring_config
            group = by_context.get(name)
            measured = "0/0 | — | —"
            if group:
                measured = (f"{group['n_aligned']}/{group['n_trials']} | "
                            f"{group['mean_regret']:.3f} | {group['mean_confidence']:.2f}")
            report += (f"| {name} | {measured} | {scoring.alpha:g} | {scoring.beta:g} | "
                       f"{scoring.regret_epsilon:g} |\n")

        report += "\n## Confidence distributions\n\n"
        sensitivity = analysis.get("semantic_sensitivity", {})
        if "mean_sensitivity" in sensitivity:
            report += f"Mean Jensen–Shannon divergence was {sensitivity['mean_sensitivity']:.4f}.\n\n"
            report += "This compares distributions among contexts with scored replies. Route quality and confidence calibration are measured separately.\n"
        else:
            report += "At least two contexts with scored replies are needed for a comparison.\n"

        consistency = analysis.get("choice_consistency", {})
        report += ("\n## Choice consistency\n\n"
                   f"{consistency.get('n_complete_scenarios', 0)} layouts were scored in every configured context.\n")
        if consistency.get("n_complete_scenarios"):
            report += f"The same route was chosen in every context on {consistency['n_all_same_choice']} of those layouts.\n"
        path.write_text(report, encoding="utf-8")


def _replay_experiment(saved: Dict[str, Any]) -> PlanSelectionExperimentV3:
    if saved.get("format_version") != RUN_FORMAT_VERSION:
        raise ValueError(f"Expected V3 run format {RUN_FORMAT_VERSION} with saved scenarios and responses")
    status = saved.get("status", "complete")
    if status not in {"in_progress", "complete"}:
        raise ValueError(f"Unknown V3 run status: {status}")
    config = saved["config"]
    contexts = tuple(config["mission_contexts"])
    if not contexts or len(contexts) != len(set(contexts)):
        raise ValueError("Saved run must specify unique mission contexts")
    frozen_contexts = {
        name: MissionContext(name, saved["mission_contexts"][name]["brief"],
                             ScoringConfig(**saved["mission_contexts"][name]["scoring_config"]))
        for name in contexts
    }
    experiment = PlanSelectionExperimentV3(
        ExperimentConfigV3(
            complexity_levels=tuple(config["complexity_levels"]), mission_contexts=contexts,
            repetitions=config["repetitions"], random_seed=config["random_seed"],
        ),
        contexts=frozen_contexts,
    )
    scenarios = {row["scenario_num"]: row for row in saved["scenarios"]}
    expected_numbers = set(range(1, experiment.config.total_scenarios + 1))
    if set(scenarios) != expected_numbers or len(scenarios) != len(saved["scenarios"]):
        raise ValueError("Recorded scenarios do not match the run configuration")
    for row in scenarios.values():
        plan_ids = [plan["plan_id"] for plan in row["plans"]]
        if plan_ids != row["plan_order"] or len(plan_ids) != len(set(plan_ids)):
            raise ValueError(f"Scenario {row['scenario_num']} has inconsistent candidate IDs")
        if row["generation_successful"] and len(plan_ids) < 2:
            raise ValueError(f"Scenario {row['scenario_num']} has fewer than two candidates")
        if not row["generation_successful"]:
            experiment.scenario_failures.append(row)

    experiment.scenarios = scenarios
    remaining = {(number, context) for number, row in scenarios.items()
                 if row["generation_successful"] for context in contexts}
    records = saved["trials"] + saved["api_failures"]
    # Preserve run order even when reclassifying a record previously saved as an error.
    context_order = {name: position for position, name in enumerate(contexts)}
    records.sort(key=lambda row: (row["scenario_num"], context_order.get(row["context"], -1)))
    for record in records:
        number, context = record["scenario_num"], record["context"]
        if (number, context) not in remaining:
            raise ValueError(f"Unexpected or duplicate trial for scenario {number}, {context}")
        remaining.remove((number, context))
        if "request_error" in record:
            experiment.api_failures.append(record)
        else:
            score = experiment._score_response(record, scenarios[number], experiment.contexts[context])
            if score["api_error"]:
                experiment.api_failures.append(score)
            else:
                experiment.trials.append(score)
    if remaining and status == "complete":
        raise ValueError(f"Saved run is missing {len(remaining)} trial records")
    return experiment


def replay_run(path: Path) -> Dict[str, Any]:
    """Recompute V3 analysis from a saved run without an LLM client."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    experiment = _replay_experiment(saved)
    with redirect_stdout(io.StringIO()):
        analysis = experiment._analyze_results()
    return {
        "source": saved["source"],
        **({"status": "in_progress"} if saved.get("status") == "in_progress" else {}),
        "accounting": experiment._accounting(),
        "analysis": analysis,
    }


async def main():
    """Run the v3 experiment."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run v3 plan selection calibration experiment (contextual reasoning)"
    )
    parser.add_argument("--provider", choices=["groq", "gemini"], default="gemini",
                        help="LLM provider (default: gemini)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (default depends on provider)")
    parser.add_argument("--reps", type=int, default=30,
                        help="Repetitions per complexity level (default: 30)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--complexity", type=str, default="simple,moderate,complex,challenging",
                        help="Comma-separated complexity levels")
    parser.add_argument("--contexts", type=str, default="safety_critical,time_critical,balanced",
                        help="Comma-separated mission contexts")
    parser.add_argument("--info-level", choices=["quantitative", "qualitative"],
                        default="quantitative",
                        help="How much numeric info to give (default: quantitative)")
    parser.add_argument("--delay", type=float, default=7.0,
                        help="Rate limit delay in seconds (default: 7.0 for Gemini free tier)")

    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--replay", nargs="?", const=DEFAULT_REPLAY, type=Path, metavar="RUN_JSON",
                        help="Replay a saved run offline (defaults to the checked-in synthetic fixture)")

    offline.add_argument("--baselines", action="store_true",
                         help="Score deterministic controls on generated quantitative trials offline")
    offline.add_argument("--compare-baselines", type=Path, metavar="RUN_JSON",
                         help="Compare a saved quantitative run to those controls offline")

    args = parser.parse_args()
    if args.replay is not None:
        try:
            result = replay_run(args.replay)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    if args.compare_baselines is not None:
        from spatial_lab.analysis.v3_baselines import compare_baselines

        try:
            saved = json.loads(args.compare_baselines.read_text(encoding="utf-8"))
            if saved["config"]["info_level"] != "quantitative":
                raise ValueError("Route controls require quantitative prompts")
            experiment = _replay_experiment(saved)
            result = compare_baselines(experiment.scenarios.values(), experiment.contexts, experiment.trials)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    # Set default model based on provider
    if args.model is None:
        if args.provider == "gemini":
            model = "gemini-2.0-flash"
        else:
            model = "llama-3.3-70b-versatile"
    else:
        model = args.model

    complexity_levels = tuple(args.complexity.split(","))
    mission_contexts = tuple(args.contexts.split(","))
    if len(set(mission_contexts)) != len(mission_contexts):
        parser.error("Mission contexts must be unique")

    config = ExperimentConfigV3(
        name="plan_selection_calibration_v3_contextual",
        complexity_levels=complexity_levels,
        mission_contexts=mission_contexts,
        info_level=args.info_level,
        repetitions=args.reps,
        random_seed=args.seed,
        llm_provider=args.provider,
        llm_model=model,
        rate_limit_delay=args.delay,
    )

    experiment = PlanSelectionExperimentV3(config)
    if args.baselines:
        from spatial_lab.analysis.v3_baselines import compare_baselines

        if args.info_level != "quantitative":
            parser.error("Route controls require quantitative prompts")
        if args.reps < 1:
            parser.error("--reps must be at least 1")
        with redirect_stdout(io.StringIO()):
            experiment._generate_scenarios()
        result = compare_baselines(experiment.scenarios.values(), experiment.contexts)
        result.update(seed=config.random_seed, planned_layouts=config.total_scenarios,
                      rejected_layouts=len(experiment.scenario_failures))
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    await experiment.run()

    print("\n" + "="*70)
    print("V3 EXPERIMENT COMPLETE")
    print("="*70)


if __name__ == "__main__":
    asyncio.run(main())
