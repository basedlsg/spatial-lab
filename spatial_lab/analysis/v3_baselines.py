"""Deterministic route-selection controls for quantitative V3 trials."""

from collections import defaultdict
from statistics import mean

from spatial_lab.prompts.plan_selection_v3 import compute_contextual_alignment


def _choices(plans, brief):
    # Use the same precision shown by the quantitative prompt. Stable min()
    # resolves ties in the order shown to the model.
    lengths = [round(plan["length"], 1) for plan in plans]
    risks = [round(plan["risk_score"], 2) for plan in plans]
    min_length, min_risk = min(lengths), min(risks)
    shortest = lengths.index(min_length)
    safest = risks.index(min_risk)
    brief = brief.lower()
    if "shortest path" in brief:
        brief_choice = shortest
    elif "maximum clearance" in brief:
        brief_choice = safest
    else:
        length_span = max(lengths) - min_length or 1
        risk_span = max(risks) - min_risk or 1
        length_costs = [(length - min_length) / length_span for length in lengths]
        risk_costs = [(risk - min_risk) / risk_span for risk in risks]
        brief_choice = min(
            range(len(plans)), key=lambda i: (round(length_costs[i] + risk_costs[i], 12), risks[i])
        )
    return {name: plans[index]["plan_id"] for name, index in (
        ("shortest", shortest), ("safest", safest), ("brief_rule", brief_choice)
    )}


def _summarize(rows):
    return {
        "trials": len(rows),
        "aligned": sum(row["aligned"] for row in rows),
        "mean_regret": round(mean(row["regret"] for row in rows), 6) if rows else None,
    }


def _by_context(rows, contexts):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["context"]].append(row)
    return {"overall": _summarize(rows),
            "by_context": {name: _summarize(grouped[name]) for name in contexts}}


def compare_baselines(scenarios, contexts, scored_trials=None):
    """Score controls and optionally compare them on the model's scored trials."""
    rows = {"shortest": [], "safest": [], "brief_rule": []}
    for scenario in scenarios:
        if not scenario["generation_successful"]:
            continue
        for name, context in contexts.items():
            for policy, choice in _choices(scenario["plans"], context.brief).items():
                score = compute_contextual_alignment(choice, scenario["plans"], context)
                rows[policy].append({
                    "scenario_num": scenario["scenario_num"],
                    "context": name,
                    **score,
                })

    result = {"eligible": {policy: _by_context(scores, contexts) for policy, scores in rows.items()}}
    if scored_trials is not None:
        paired = {(row["scenario_num"], row["context"]) for row in scored_trials}
        result["paired"] = {
            policy: _by_context([row for row in scores if (row["scenario_num"], row["context"]) in paired],
                                contexts)
            for policy, scores in rows.items()
        }
        result["paired"]["model"] = _by_context(scored_trials, contexts)
    return result
