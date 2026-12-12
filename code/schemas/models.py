"""Structured Pydantic models for AdPilot AI inputs, outputs, and evaluation."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Input / Domain Data Models
# ---------------------------------------------------------------------------

class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    campaign_id: str
    title: str
    brand_slug: str
    raw_markdown: str


class CaseScope(BaseModel):
    scope_id: str
    case_id: Optional[str] = None
    country: Optional[str] = None
    region: Optional[str] = None
    audience: Optional[str] = None
    platform: Optional[str] = None
    channel: Optional[str] = None
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[int] = 0
    max_spend_usd: Optional[float] = None


class AdRecord(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: str = ""
    cta: str = ""
    media_path: Optional[str] = None
    ad_source: str  # 'campaign' or 'peer'
    brand: str = ""


class AdLimit(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    effective_on: Optional[str] = None
    reported_on: Optional[str] = None
    reason: Optional[str] = None


class DeliveryRecord(BaseModel):
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str  # 'funnel' or 'outcome'
    count: Optional[int] = None
    reported_on: Optional[str] = None
    settles_on: Optional[str] = None
    measurement_definition: Optional[str] = None


class SecondaryReport(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: Optional[int] = None
    reported_on: Optional[str] = None
    settles_on: Optional[str] = None


class ABTestArm(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentMetric(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: str


# ---------------------------------------------------------------------------
# Output CSV Schema Models (matching dataset/output_json.md)
# ---------------------------------------------------------------------------

class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetricValue(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetricValue(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricValue
    secondary: SecondaryMetricValue


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class CampaignPlanOutput(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


# ---------------------------------------------------------------------------
# Evaluation Models
# ---------------------------------------------------------------------------

class CaseEvaluationResult(BaseModel):
    case_id: str
    passed: bool
    evidence_score: float = Field(ge=0.0, le=1.0)
    reasoning_score: float = Field(ge=0.0, le=1.0)
    decision_score: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    deterministic_checks: dict[str, bool] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    judge_notes: str = ""
    verdict: Literal["PASS", "FAIL"] = "PASS"


class EvaluationSummary(BaseModel):
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate_pct: float
    avg_evidence_score: float
    avg_reasoning_score: float
    avg_decision_score: float
    avg_overall_score: float
    results: list[CaseEvaluationResult] = Field(default_factory=list)
