"""Tool B: Performance Retrieval with strict as_of cutoff enforcement."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from data.loader import DatasetRepository
from schemas.models import MarketingRequest


def _check_secondary_limit(
    value: Optional[float], operator: str, limit_pct: float
) -> Optional[bool]:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit_pct + 1e-9
    if operator == ">=":
        return value >= limit_pct - 1e-9
    return None


def retrieve_performance(
    repo: DatasetRepository,
    case_id: str,
    override_outcome_values: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Retrieve and aggregate delivery, outcome, secondary, and A/B test metrics as of cutoff."""
    req: Optional[MarketingRequest] = repo.requests_by_id.get(case_id)
    if req is None:
        for sr in repo.sample_requests:
            if sr.case_id == case_id:
                req = sr
                break
    if req is None:
        raise ValueError(f"Unknown case_id: {case_id}")

    as_of = req.as_of
    scopes = repo.scopes_by_case.get(case_id, [])
    scope_map = {s.scope_id: s for s in scopes}

    # Group deliveries by (ad_id, scope_id) respecting delivery_date <= as_of
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    all_case_delivery_ids: set[str] = set()

    for sc in scopes:
        for d in repo.deliveries_by_scope.get(sc.scope_id, []):
            if d.delivery_date <= as_of:
                grouped[(d.ad_id, sc.scope_id)].append(d)
                all_case_delivery_ids.add(d.delivery_id)

    candidates: list[dict[str, Any]] = []
    evidence_notes: list[dict[str, str]] = []

    for (ad_id, scope_id), delivs in sorted(grouped.items()):
        sc = scope_map[scope_id]
        ad = repo.ads_by_id.get(ad_id)
        is_peer = (ad.ad_source == "peer") if ad else False

        total_spend = sum(d.spend_usd for d in delivs)
        total_impr = sum(d.impressions for d in delivs)
        total_clicks = sum(d.clicks for d in delivs)
        ctr_pct = round((total_clicks / total_impr) * 100.0, 2) if total_impr > 0 else None
        cpc_usd = round(total_spend / total_clicks, 2) if total_clicks > 0 else None

        # Outcomes matching req.success_event and reported_on <= as_of
        total_outcomes = 0
        outcome_pending = False
        outcome_found = False
        outcome_report_ids: list[str] = []

        for d in delivs:
            for o in repo.outcomes_by_delivery.get(d.delivery_id, []):
                if o.stage == "outcome" and o.event == req.success_event:
                    if o.reported_on and o.reported_on > as_of:
                        outcome_pending = True
                        continue
                    if o.settles_on and o.settles_on > as_of:
                        outcome_pending = True
                        continue
                    if o.count is None:
                        outcome_pending = True
                        continue
                    total_outcomes += o.count
                    outcome_found = True
                    outcome_report_ids.append(o.report_id)
                    evidence_notes.append(
                        {
                            "source_id": o.report_id,
                            "detail": f"{sc.region or scope_id} qualifying outcome report for {ad_id} ({o.count} outcomes)",
                        }
                    )

        # Secondary metric matching req.secondary_metric
        sec_num = 0
        sec_den = 0
        sec_pending = False
        sec_found = False
        sec_report_ids: list[str] = []

        for d in delivs:
            for sr in repo.secondary_by_delivery.get(d.delivery_id, []):
                if sr.metric == req.secondary_metric:
                    if sr.reported_on and sr.reported_on > as_of:
                        sec_pending = True
                        continue
                    if sr.settles_on and sr.settles_on > as_of:
                        sec_pending = True
                        continue
                    if sr.numerator is None or sr.denominator is None:
                        sec_pending = True
                        continue
                    sec_num += sr.numerator
                    sec_den += sr.denominator
                    sec_found = True
                    sec_report_ids.append(sr.report_id)
                    evidence_notes.append(
                        {
                            "source_id": sr.report_id,
                            "detail": f"{req.secondary_metric} was {sr.numerator} of {sr.denominator} over {sr.window_days} days.",
                        }
                    )

        if sec_found and sec_den > 0 and not sec_pending:
            sec_val: Optional[float] = round((sec_num / sec_den) * 100.0, 2)
            sec_status = "confirmed"
        elif sec_pending:
            sec_val = None
            sec_status = "pending"
        else:
            sec_val = None
            sec_status = "unavailable"

        meets_limit = (
            _check_secondary_limit(sec_val, req.secondary_operator, req.secondary_limit_pct)
            if sec_status == "confirmed"
            else None
        )

        # Primary metric calculation
        prim_val: Optional[float] = None
        prim_unit = "USD"
        prim_status = "confirmed" if (outcome_found and not outcome_pending) else ("pending" if outcome_pending else "unavailable")

        if req.objective == "cost_per_outcome":
            prim_unit = "USD"
            if prim_status == "confirmed" and total_outcomes > 0:
                prim_val = round(total_spend / total_outcomes, 2)
            elif prim_status == "confirmed" and total_outcomes == 0:
                prim_val = None
                prim_status = "unavailable"
        elif req.objective == "max_confirmed_outcomes":
            prim_unit = "count"
            if prim_status == "confirmed":
                prim_val = float(total_outcomes)
        elif req.objective == "net_value":
            prim_unit = "USD"
            unit_val = req.outcome_value_usd
            if override_outcome_values and ad_id in override_outcome_values:
                unit_val = override_outcome_values[ad_id]
            inc_cost = req.incentive_cost_usd or 0.0
            if prim_status == "confirmed" and unit_val is not None:
                prim_val = round(
                    (total_outcomes * unit_val) - total_spend - (total_outcomes * inc_cost),
                    2,
                )
            elif unit_val is None:
                prim_status = "unavailable"

        # Effective spend cap from scope + ad_limits
        scope_cap = sc.max_spend_usd
        ad_cap: Optional[float] = None
        limit_reasons: list[str] = []
        for lim in repo.ad_limits_by_key.get((scope_id, ad_id), []):
            if lim.reported_on and lim.reported_on > as_of:
                continue
            if lim.effective_on and lim.effective_on > as_of:
                continue
            if lim.max_spend_usd is not None:
                ad_cap = lim.max_spend_usd if ad_cap is None else min(ad_cap, lim.max_spend_usd)
                if lim.reason:
                    limit_reasons.append(f"{lim.limit_id}: {lim.reason}")

        effective_cap: Optional[float] = scope_cap
        if ad_cap is not None:
            effective_cap = ad_cap if effective_cap is None else min(effective_cap, ad_cap)

        candidates.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "region": sc.region,
                "country": sc.country,
                "eligible": (sc.eligible or 0) == 1,
                "is_peer": is_peer,
                "delivery_ids": [d.delivery_id for d in delivs],
                "spend_usd": round(total_spend, 2),
                "impressions": total_impr,
                "clicks": total_clicks,
                "ctr_pct": ctr_pct,
                "cpc_usd": cpc_usd,
                "qualifying_outcomes": total_outcomes if outcome_found else None,
                "primary": {
                    "name": req.objective,
                    "value": prim_val,
                    "unit": prim_unit,
                    "status": prim_status,
                },
                "secondary": {
                    "name": req.secondary_metric,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": req.secondary_operator,
                    "limit": req.secondary_limit_pct,
                    "meets_limit": meets_limit,
                    "numerator": sec_num if sec_found else None,
                    "denominator": sec_den if sec_found else None,
                },
                "scope_max_spend_usd": scope_cap,
                "ad_max_spend_usd": ad_cap,
                "effective_max_spend_usd": effective_cap,
                "limit_reasons": limit_reasons,
                "outcome_report_ids": outcome_report_ids,
                "secondary_report_ids": sec_report_ids,
            }
        )

    # Retrieve completed A/B tests touching any delivery in this case (reported_on <= as_of)
    seen_comparisons: set[str] = set()
    ab_tests: list[dict[str, Any]] = []
    for did in all_case_delivery_ids:
        for arm in repo.ab_tests_by_delivery.get(did, []):
            if arm.reported_on <= as_of and arm.comparison_id not in seen_comparisons:
                seen_comparisons.add(arm.comparison_id)
                arms = repo.ab_tests_by_comparison.get(arm.comparison_id, [])
                ab_tests.append(
                    {
                        "comparison_id": arm.comparison_id,
                        "reported_on": arm.reported_on,
                        "arms": [a.model_dump() for a in arms],
                    }
                )

    return {
        "case_id": case_id,
        "as_of": as_of,
        "candidates": candidates,
        "ab_tests": ab_tests,
        "evidence_notes": evidence_notes,
    }
