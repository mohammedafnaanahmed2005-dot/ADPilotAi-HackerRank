"""Tool E: Deterministic Budget Optimizer respecting all client, scope, and ad limits."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from schemas.models import AllocationItem, ScopeRef


def optimize_budget(
    budget_usd: float,
    eligible_passing: list[dict[str, Any]],
    one_ad_per_scope: bool = False,
) -> tuple[list[AllocationItem], float]:
    """Allocate budget across ranked eligible passing candidates without violating caps."""
    remaining_budget = round(float(budget_usd), 2)
    scope_remaining: dict[str, float] = {}
    allocated_scopes: set[str] = set()
    allocations: list[AllocationItem] = []

    for c in eligible_passing:
        if remaining_budget <= 1e-6:
            break
        sid = c["scope_id"]
        aid = c["ad_variant_id"]
        if one_ad_per_scope and sid in allocated_scopes:
            continue

        scope_cap = c["scope_max_spend_usd"]
        if sid not in scope_remaining:
            scope_remaining[sid] = scope_cap if scope_cap is not None else remaining_budget

        avail_in_scope = scope_remaining[sid]
        ad_cap = c["ad_max_spend_usd"]
        max_for_candidate = min(remaining_budget, avail_in_scope)
        if ad_cap is not None:
            max_for_candidate = min(max_for_candidate, ad_cap)

        if max_for_candidate <= 1e-6:
            continue

        alloc_amt = round(max_for_candidate, 2)
        if abs(alloc_amt - round(alloc_amt)) < 1e-9:
            alloc_amt = float(int(round(alloc_amt)))

        allocations.append(
            AllocationItem(
                ad_variant_id=aid,
                scope=ScopeRef(scope_id=sid),
                allocation_usd=alloc_amt,
            )
        )
        remaining_budget = round(remaining_budget - alloc_amt, 2)
        scope_remaining[sid] = round(scope_remaining[sid] - alloc_amt, 2)
        allocated_scopes.add(sid)

    if abs(remaining_budget - round(remaining_budget)) < 1e-9:
        remaining_budget = float(int(round(remaining_budget)))

    return allocations, max(0.0, remaining_budget)
