"""Tool A: Client Brief Retrieval."""

from __future__ import annotations

from typing import Any

from data.loader import DatasetRepository


def retrieve_client_brief(repo: DatasetRepository, case_id: str) -> dict[str, Any]:
    """Retrieve the marketing request, campaign brief, scopes, and active ad limits."""
    req = repo.requests_by_id.get(case_id)
    if req is None:
        # Fallback to sample requests if queried from dashboard/tests
        for sr in repo.sample_requests:
            if sr.case_id == case_id:
                req = sr
                break
    if req is None:
        raise ValueError(f"Unknown case_id: {case_id}")

    brief = repo.briefs_by_campaign.get(req.campaign_id)
    scopes = repo.scopes_by_case.get(case_id, [])

    eligible_scopes = [s for s in scopes if (s.eligible or 0) == 1]
    ineligible_scopes = [s for s in scopes if (s.eligible or 0) != 1]

    # Collect ad limits relevant to these scopes on or before as_of
    active_limits = []
    for sc in scopes:
        for (sid, aid), lims in repo.ad_limits_by_key.items():
            if sid == sc.scope_id:
                for lim in lims:
                    if lim.reported_on and lim.reported_on > req.as_of:
                        continue
                    if lim.effective_on and lim.effective_on > req.as_of:
                        continue
                    active_limits.append(lim.model_dump())

    return {
        "request": req.model_dump(),
        "brief": brief.model_dump() if brief else None,
        "eligible_scopes": [s.model_dump() for s in eligible_scopes],
        "ineligible_scopes": [s.model_dump() for s in ineligible_scopes],
        "active_ad_limits": active_limits,
    }
