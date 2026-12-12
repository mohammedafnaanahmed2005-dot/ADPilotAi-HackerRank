"""LangGraph Multi-Step Marketing Decision Agent (AdPilot AI)."""

from __future__ import annotations

import re
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from data.loader import DatasetRepository
from optimization.budget_optimizer import optimize_budget
from schemas.models import (
    AllocationItem,
    CampaignPlanOutput,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetricValue,
    ScopeRef,
    SecondaryMetricValue,
)
from tools.brief_retrieval import retrieve_client_brief
from tools.creative_inspection import CreativeInspector
from tools.decision_comparison import analyze_decisions_and_comparisons
from tools.performance_retrieval import retrieve_performance
from utils.llm import GeminiClient
from utils.logger import save_case_trace


class ExtractedConstraints(BaseModel):
    per_ad_outcome_value_usd: dict[str, float] = Field(default_factory=dict)
    min_confirmed_outcomes: Optional[int] = None
    allow_multiple_ads_per_scope: bool = False


class LLMSynthesisPayload(BaseModel):
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


class AgentState(TypedDict, total=False):
    case_id: str
    brief_data: dict[str, Any]
    constraints: dict[str, Any]
    perf_data: dict[str, Any]
    creative_data: dict[str, Any]
    analysis_data: dict[str, Any]
    allocations: list[AllocationItem]
    unallocated_budget_usd: float
    plan: CampaignPlanOutput
    trace_steps: list[dict[str, Any]]


def _extract_constraints_deterministic(question: str) -> ExtractedConstraints:
    """Parse explicit per-ad signed contribution values and min outcome thresholds from question text."""
    per_ad: dict[str, float] = {}
    # Match patterns like "$22 per qualifying unit for ad_09" or "ad_09: $22"
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[\w\s]+?for\s+)?(ad_\d+)", question, re.I):
        per_ad[m.group(2)] = float(m.group(1))
    for m in re.finditer(r"(ad_\d+)[^.\n]{0,30}?\$(\d+(?:\.\d+)?)", question, re.I):
        if m.group(1) not in per_ad:
            per_ad[m.group(1)] = float(m.group(2))

    min_outcomes: Optional[int] = None
    m_min = re.search(r"at least\s+(\d+)\s+(?:confirmed\s+)?outcomes", question, re.I)
    if m_min:
        min_outcomes = int(m_min.group(1))

    return ExtractedConstraints(
        per_ad_outcome_value_usd=per_ad,
        min_confirmed_outcomes=min_outcomes,
    )


class MarketingDecisionAgent:
    """LangGraph-orchestrated marketing budget optimization agent."""

    def __init__(
        self,
        repo: DatasetRepository,
        llm: Optional[GeminiClient] = None,
        inspect_images: bool = False,
    ) -> None:
        self.repo = repo
        self.llm = llm or GeminiClient()
        self.inspector = CreativeInspector(repo, self.llm)
        self.inspect_images = inspect_images
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("retrieve_brief", self._node_retrieve_brief)
        builder.add_node("retrieve_performance", self._node_retrieve_performance)
        builder.add_node("inspect_creatives", self._node_inspect_creatives)
        builder.add_node("analyze_and_optimize", self._node_analyze_and_optimize)
        builder.add_node("synthesize_plan", self._node_synthesize_plan)

        builder.add_edge(START, "retrieve_brief")
        builder.add_edge("retrieve_brief", "retrieve_performance")
        builder.add_edge("retrieve_performance", "inspect_creatives")
        builder.add_edge("inspect_creatives", "analyze_and_optimize")
        builder.add_edge("analyze_and_optimize", "synthesize_plan")
        builder.add_edge("synthesize_plan", END)
        return builder.compile()

    def _node_retrieve_brief(self, state: AgentState) -> dict[str, Any]:
        case_id = state["case_id"]
        brief_data = retrieve_client_brief(self.repo, case_id)
        constraints = _extract_constraints_deterministic(brief_data["request"]["question"])
        steps = list(state.get("trace_steps", []))
        steps.append(
            {
                "tool": "Tool A - Client Brief Retrieval",
                "eligible_scopes": len(brief_data["eligible_scopes"]),
                "ineligible_scopes": len(brief_data["ineligible_scopes"]),
                "active_ad_limits": len(brief_data["active_ad_limits"]),
                "extracted_constraints": constraints.model_dump(),
            }
        )
        return {
            "brief_data": brief_data,
            "constraints": constraints.model_dump(),
            "trace_steps": steps,
        }

    def _node_retrieve_performance(self, state: AgentState) -> dict[str, Any]:
        case_id = state["case_id"]
        per_ad_vals = state["constraints"].get("per_ad_outcome_value_usd") or None
        perf_data = retrieve_performance(self.repo, case_id, override_outcome_values=per_ad_vals)
        steps = list(state.get("trace_steps", []))
        steps.append(
            {
                "tool": "Tool B - Performance Retrieval",
                "candidates_found": len(perf_data["candidates"]),
                "ab_tests_found": len(perf_data["ab_tests"]),
            }
        )
        return {"perf_data": perf_data, "trace_steps": steps}

    def _node_inspect_creatives(self, state: AgentState) -> dict[str, Any]:
        case_id = state["case_id"]
        as_of = state["brief_data"]["request"]["as_of"]
        creative_data = self.inspector.inspect_case_creatives(
            case_id, as_of, inspect_images=self.inspect_images
        )
        steps = list(state.get("trace_steps", []))
        steps.append(
            {
                "tool": "Tool C - Creative Inspection",
                "ads_inspected": len(creative_data["ads"]),
                "video_segment_deliveries": len(creative_data["video_segment_insights"]),
            }
        )
        return {"creative_data": creative_data, "trace_steps": steps}

    def _node_analyze_and_optimize(self, state: AgentState) -> dict[str, Any]:
        brief_data = state["brief_data"]
        perf_data = state["perf_data"]
        creative_data = state["creative_data"]
        constraints = state["constraints"]

        analysis_data = analyze_decisions_and_comparisons(brief_data, perf_data, creative_data)

        # Apply min_confirmed_outcomes filter if present in request
        min_out = constraints.get("min_confirmed_outcomes")
        eligible_passing = analysis_data["eligible_passing"]
        if min_out is not None:
            filtered = []
            for c in eligible_passing:
                if (c.get("qualifying_outcomes") or 0) >= min_out:
                    filtered.append(c)
                else:
                    analysis_data["rejected"].append(
                        {**c, "rejection_reasons": [f"below minimum {min_out} confirmed outcomes"]}
                    )
            eligible_passing = filtered
            analysis_data["eligible_passing"] = eligible_passing

        allocations, unallocated = optimize_budget(
            brief_data["request"]["budget_usd"],
            eligible_passing,
        )

        steps = list(state.get("trace_steps", []))
        steps.append(
            {
                "tool": "Tool D & E - Decision & Budget Optimization",
                "eligible_passing": len(eligible_passing),
                "rejected": len(analysis_data["rejected"]),
                "allocations_count": len(allocations),
                "unallocated_budget_usd": unallocated,
            }
        )
        return {
            "analysis_data": analysis_data,
            "allocations": allocations,
            "unallocated_budget_usd": unallocated,
            "trace_steps": steps,
        }

    def _node_synthesize_plan(self, state: AgentState) -> dict[str, Any]:
        brief_data = state["brief_data"]
        req = brief_data["request"]
        perf_data = state["perf_data"]
        creative_data = state["creative_data"]
        analysis_data = state["analysis_data"]
        allocations: list[AllocationItem] = state["allocations"]
        unallocated: float = state["unallocated_budget_usd"]

        # Build decision_metrics_json deterministically from Tool B candidates
        decision_metrics: list[DecisionMetricItem] = []
        for c in perf_data["candidates"]:
            if not c["eligible"] or c["is_peer"]:
                continue
            decision_metrics.append(
                DecisionMetricItem(
                    ad_variant_id=c["ad_variant_id"],
                    scope=ScopeRef(scope_id=c["scope_id"]),
                    spend_usd=c["spend_usd"],
                    qualifying_outcomes=c["qualifying_outcomes"],
                    primary=PrimaryMetricValue(**c["primary"]),
                    secondary=SecondaryMetricValue(**c["secondary"]),
                )
            )

        # Build deterministic baseline for creative_recs, comparisons, evidence_refs, rationale
        creative_recs, comparisons, evidence_refs, rationale = self._build_deterministic_synthesis(
            brief_data, perf_data, creative_data, analysis_data, allocations, unallocated
        )

        # If Gemini API is configured, use LLM reasoning to enrich qualitative synthesis
        if self.llm.available:
            llm_payload = self._run_llm_synthesis(
                brief_data, perf_data, creative_data, analysis_data, allocations, unallocated
            )
            if llm_payload is not None:
                if llm_payload.creative_recommendations:
                    creative_recs = llm_payload.creative_recommendations
                if llm_payload.comparisons:
                    comparisons = llm_payload.comparisons
                if llm_payload.evidence_refs:
                    evidence_refs = llm_payload.evidence_refs
                if llm_payload.rationale:
                    rationale = llm_payload.rationale

        plan = CampaignPlanOutput(
            case_id=req["case_id"],
            allocations_json=allocations,
            unallocated_budget_usd=unallocated,
            decision_metrics_json=decision_metrics,
            creative_recommendations_json=creative_recs,
            comparisons_json=comparisons,
            evidence_refs_json=evidence_refs,
            rationale=rationale,
        )
        steps = list(state.get("trace_steps", []))
        steps.append(
            {
                "tool": "Plan Synthesis",
                "llm_used": self.llm.available,
                "decision_metrics_count": len(decision_metrics),
                "evidence_refs_count": len(evidence_refs),
            }
        )
        return {"plan": plan, "trace_steps": steps}

    def _build_deterministic_synthesis(
        self,
        brief_data: dict[str, Any],
        perf_data: dict[str, Any],
        creative_data: dict[str, Any],
        analysis_data: dict[str, Any],
        allocations: list[AllocationItem],
        unallocated: float,
    ) -> tuple[
        list[CreativeRecommendationItem],
        list[ComparisonItem],
        list[EvidenceRefItem],
        str,
    ]:
        req = brief_data["request"]
        creative_recs: list[CreativeRecommendationItem] = []
        for vs in creative_data.get("video_segment_insights", [])[:2]:
            creative_recs.append(
                CreativeRecommendationItem(
                    ad_variant_id=vs["ad_id"],
                    element="video opening",
                    proposed_change=f"Test opening with the high-engagement segment ({vs['peak_timestamp']}, {vs['peak_cta_clicks']} CTA clicks).",
                    reference=vs["peak_timestamp"],
                    reason=f"Peak CTA engagement observed in {vs['peak_segment_id']}.",
                    source_id=vs["peak_segment_id"],
                )
            )

        comparisons: list[ComparisonItem] = []
        for t in analysis_data.get("analyzed_tests", []):
            arms = [a["arm_id"] for a in t["arms"]]
            finding_parts = []
            for a in t["arms"]:
                finding_parts.append(
                    f"{a['arm_id']} ({a['ad_id']}): primary={a['primary_value']}, secondary={a['secondary_value']}%, meets_limit={a['meets_limit']}"
                )
            comparisons.append(
                ComparisonItem(
                    status="analyzed",
                    comparison_id=t["comparison_id"],
                    arms=arms,
                    varied=[t["arms"][0]["changed_element"][:120]] if t["arms"] else ["variant"],
                    held_fixed=[t["arms"][0]["held_fixed"][:120]] if t["arms"] else ["audience", "placement"],
                    finding="; ".join(finding_parts),
                )
            )

        evidence_refs: list[EvidenceRefItem] = [
            EvidenceRefItem(
                source_id=req["case_id"],
                detail=f"Optimize {req['objective']} for {req['success_event']} with budget ${req['budget_usd']} and {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% as of {req['as_of']}.",
            )
        ]
        for sc in brief_data["eligible_scopes"]:
            evidence_refs.append(
                EvidenceRefItem(
                    source_id=sc["scope_id"],
                    detail=f"Eligible placement in {sc['region'] or sc['country']}. Spend cap ${sc['max_spend_usd']}.",
                )
            )
        seen_ids = {e.source_id for e in evidence_refs}
        for note in perf_data.get("evidence_notes", []):
            if note["source_id"] not in seen_ids:
                evidence_refs.append(EvidenceRefItem(source_id=note["source_id"], detail=note["detail"]))
                seen_ids.add(note["source_id"])

        if allocations:
            alloc_desc = ", ".join(
                f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd:g})"
                for a in allocations
            )
            rationale = (
                f"Allocate to {alloc_desc}, leaving ${unallocated:g} unallocated due to scope/ad caps or unsupported/ineligible options. "
                f"All funded placements meet {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% as of {req['as_of']}."
            )
        else:
            rationale = (
                f"Leave all ${req['budget_usd']:g} unallocated as of {req['as_of']} because no eligible placement has confirmed results meeting "
                f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
            )

        return creative_recs, comparisons, evidence_refs, rationale

    def _run_llm_synthesis(
        self,
        brief_data: dict[str, Any],
        perf_data: dict[str, Any],
        creative_data: dict[str, Any],
        analysis_data: dict[str, Any],
        allocations: list[AllocationItem],
        unallocated: float,
    ) -> Optional[LLMSynthesisPayload]:
        req = brief_data["request"]
        prompt = (
            "You are a senior performance marketing strategist. Produce structured JSON for "
            "creative_recommendations, comparisons, evidence_refs, and a concise rationale (<= 3 sentences).\n"
            f"Request: {req['question']}\n"
            f"Objective: {req['objective']}, Budget: ${req['budget_usd']}, Cutoff: {req['as_of']}, "
            f"Secondary: {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%\n"
            f"Verified Allocations: {[a.model_dump() for a in allocations]}, Unallocated: ${unallocated}\n"
            f"Eligible Passing Candidates: {analysis_data['eligible_passing'][:6]}\n"
            f"Rejected Candidates: {analysis_data['rejected'][:6]}\n"
            f"Analyzed A/B Tests: {analysis_data['analyzed_tests']}\n"
            f"Video Segments: {creative_data['video_segment_insights'][:3]}\n"
            f"Ads Copy/Media: {creative_data['ads'][:6]}\n"
            "Rules: Cite only real source_ids, ad_ids, and scope_ids from the data above. Never invent metrics."
        )
        return self.llm.generate_structured(prompt, LLMSynthesisPayload)

    def run_case(self, case_id: str, save_trace: bool = True) -> CampaignPlanOutput:
        initial_state: AgentState = {"case_id": case_id, "trace_steps": []}
        final_state = self.graph.invoke(initial_state)
        plan: CampaignPlanOutput = final_state["plan"]
        if save_trace:
            save_case_trace(
                case_id,
                {
                    "case_id": case_id,
                    "trace_steps": final_state.get("trace_steps", []),
                    "plan": plan.model_dump(),
                },
            )
        return plan
