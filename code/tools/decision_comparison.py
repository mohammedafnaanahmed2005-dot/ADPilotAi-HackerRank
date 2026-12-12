"""Tool D: Decision and Comparison Analysis."""

from __future__ import annotations

from typing import Any


def analyze_decisions_and_comparisons(
    brief_data: dict[str, Any],
    perf_data: dict[str, Any],
    creative_data: dict[str, Any],
) -> dict[str, Any]:
    """Rank candidates against objective, filter ineligible/failing options, and summarize A/B tests."""
    req = brief_data["request"]
    objective = req["objective"]
    candidates = perf_data["candidates"]

    eligible_passing: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for c in candidates:
        reasons: list[str] = []
        if not c["eligible"]:
            reasons.append("ineligible scope")
        if c["is_peer"]:
            reasons.append("peer benchmark ad (not client campaign)")
        if c["effective_max_spend_usd"] is not None and c["effective_max_spend_usd"] <= 0:
            reasons.append("spend cap is $0")
        if c["secondary"]["status"] == "pending":
            reasons.append("secondary metric pending at cutoff")
        elif c["secondary"]["status"] == "unavailable":
            reasons.append("secondary metric unavailable at cutoff")
        elif c["secondary"]["meets_limit"] is False:
            reasons.append(
                f"failed secondary limit ({c['secondary']['value']}% vs {c['secondary']['operator']} {c['secondary']['limit']}%)"
            )
        if c["primary"]["status"] != "confirmed" or c["primary"]["value"] is None:
            reasons.append(f"primary metric {c['primary']['status']}")
        elif objective == "net_value" and c["primary"]["value"] <= 0:
            reasons.append(f"non-positive net_value ({c['primary']['value']})")

        if reasons:
            rejected.append({**c, "rejection_reasons": reasons})
        else:
            eligible_passing.append(c)

    # Sort eligible_passing by objective
    if objective == "cost_per_outcome":
        eligible_passing.sort(key=lambda x: (x["primary"]["value"], -(x["qualifying_outcomes"] or 0)))
    elif objective == "net_value":
        # Rank by net_value per dollar of observed spend, then total net_value
        eligible_passing.sort(
            key=lambda x: (
                -(x["primary"]["value"] / max(1.0, x["spend_usd"])),
                -x["primary"]["value"],
            )
        )
    elif objective == "max_confirmed_outcomes":
        eligible_passing.sort(
            key=lambda x: (-x["primary"]["value"], x["spend_usd"])
        )

    # Summarize completed A/B tests
    cand_by_deliv: dict[str, dict[str, Any]] = {}
    for c in candidates:
        for did in c["delivery_ids"]:
            cand_by_deliv[did] = c

    analyzed_tests: list[dict[str, Any]] = []
    for t in perf_data.get("ab_tests", []):
        arm_summaries = []
        for arm in t["arms"]:
            c = cand_by_deliv.get(arm["delivery_id"])
            arm_summaries.append(
                {
                    "arm_id": arm["arm_id"],
                    "delivery_id": arm["delivery_id"],
                    "ad_id": c["ad_variant_id"] if c else None,
                    "primary_value": c["primary"]["value"] if c else None,
                    "secondary_value": c["secondary"]["value"] if c else None,
                    "meets_limit": c["secondary"]["meets_limit"] if c else None,
                    "changed_element": arm["changed_element"],
                    "held_fixed": arm["held_fixed"],
                }
            )
        analyzed_tests.append(
            {
                "comparison_id": t["comparison_id"],
                "arms": arm_summaries,
            }
        )

    return {
        "eligible_passing": eligible_passing,
        "rejected": rejected,
        "analyzed_tests": analyzed_tests,
        "has_video_segments": len(creative_data.get("video_segment_insights", [])) > 0,
    }
