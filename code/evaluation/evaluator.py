"""Independent Evaluation Agent: audits decision agent outputs against raw source data."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from data.loader import DatasetRepository
from schemas.models import (
    CampaignPlanOutput,
    CaseEvaluationResult,
    EvaluationSummary,
    MarketingRequest,
)
from tools.performance_retrieval import retrieve_performance
from utils.config import EVALUATION_DIR
from utils.llm import GeminiClient


class LLMJudgeVerdict(BaseModel):
    reasoning_quality_score: float = Field(ge=0.0, le=1.0)
    notes: str


class IndependentEvaluator:
    """Independently verifies evidence, metrics, constraints, and reasoning."""

    def __init__(
        self,
        repo: DatasetRepository,
        llm: Optional[GeminiClient] = None,
        use_llm_judge: bool = False,
    ) -> None:
        self.repo = repo
        self.llm = llm or GeminiClient()
        self.use_llm_judge = use_llm_judge and self.llm.available
        self._valid_source_ids = self._build_valid_source_id_set()

    def _build_valid_source_id_set(self) -> set[str]:
        ids: set[str] = set(self.repo.requests_by_id.keys())
        ids.update(r.case_id for r in self.repo.sample_requests)
        ids.update(self.repo.scopes_by_id.keys())
        ids.update(self.repo.ads_by_id.keys())
        ids.update(self.repo.deliveries_by_id.keys())
        ids.update(self.repo.ab_tests_by_comparison.keys())
        for lst in self.repo.outcomes_by_delivery.values():
            ids.update(o.report_id for o in lst)
        for lst in self.repo.secondary_by_delivery.values():
            ids.update(s.report_id for s in lst)
        for lst in self.repo.ad_limits_by_key.values():
            ids.update(l.limit_id for l in lst)
        for lst in self.repo.video_segments_by_delivery.values():
            ids.update(v.segment_report_id for v in lst)
        return ids

    def evaluate_plan(self, plan: CampaignPlanOutput) -> CaseEvaluationResult:
        req: Optional[MarketingRequest] = self.repo.requests_by_id.get(plan.case_id)
        if req is None:
            for sr in self.repo.sample_requests:
                if sr.case_id == plan.case_id:
                    req = sr
                    break
        if req is None:
            return CaseEvaluationResult(
                case_id=plan.case_id,
                passed=False,
                evidence_score=0.0,
                reasoning_score=0.0,
                decision_score=0.0,
                overall_score=0.0,
                violations=["Unknown case_id"],
                verdict="FAIL",
            )

        # Independently retrieve ground-truth performance as of req.as_of
        truth = retrieve_performance(self.repo, plan.case_id)
        truth_by_key = {
            (c["ad_variant_id"], c["scope_id"]): c for c in truth["candidates"]
        }
        scopes_for_case = {s.scope_id: s for s in self.repo.scopes_by_case.get(plan.case_id, [])}

        checks: dict[str, bool] = {}
        violations: list[str] = []

        # 1. Budget reconciliation
        total_alloc = sum(a.allocation_usd for a in plan.allocations_json)
        budget_ok = abs((total_alloc + plan.unallocated_budget_usd) - req.budget_usd) <= 0.05
        checks["budget_reconciles"] = budget_ok
        if not budget_ok:
            violations.append(
                f"Budget mismatch: alloc={total_alloc} + unalloc={plan.unallocated_budget_usd} != {req.budget_usd}"
            )

        # 2. Scope eligibility, peer exclusion, caps, and secondary limit compliance
        elig_ok = True
        caps_ok = True
        sec_ok = True
        scope_spend: dict[str, float] = defaultdict(float)

        for a in plan.allocations_json:
            sid = a.scope.scope_id
            aid = a.ad_variant_id
            sc = scopes_for_case.get(sid)
            if sc is None or (sc.eligible or 0) != 1:
                elig_ok = False
                violations.append(f"Funded ineligible or foreign scope {sid}")
            ad = self.repo.ads_by_id.get(aid)
            if ad is None or ad.ad_source == "peer":
                elig_ok = False
                violations.append(f"Funded peer or unknown ad {aid}")
            if a.allocation_usd <= 0:
                caps_ok = False
                violations.append(f"Non-positive allocation {a.allocation_usd} for {aid} in {sid}")

            scope_spend[sid] += a.allocation_usd
            cand = truth_by_key.get((aid, sid))
            if cand:
                if cand["ad_max_spend_usd"] is not None and a.allocation_usd > cand["ad_max_spend_usd"] + 0.05:
                    caps_ok = False
                    violations.append(f"Exceeded ad cap for {aid} in {sid}")
                if cand["secondary"]["meets_limit"] is not True:
                    sec_ok = False
                    violations.append(
                        f"Funded {aid} in {sid} without confirmed passing secondary limit (meets_limit={cand['secondary']['meets_limit']})"
                    )
            else:
                sec_ok = False
                violations.append(f"Funded ({aid}, {sid}) with no delivery/performance record")

        for sid, sp in scope_spend.items():
            sc = scopes_for_case.get(sid)
            if sc and sc.max_spend_usd is not None and sp > sc.max_spend_usd + 0.05:
                caps_ok = False
                violations.append(f"Exceeded scope cap for {sid}: {sp} > {sc.max_spend_usd}")

        checks["eligibility_ok"] = elig_ok
        checks["caps_respected"] = caps_ok
        checks["secondary_limit_respected"] = sec_ok

        # 3. Evidence traceability
        refs_ok = len(plan.evidence_refs_json) > 0
        invalid_refs = [
            r.source_id for r in plan.evidence_refs_json if r.source_id not in self._valid_source_ids
        ]
        if invalid_refs:
            refs_ok = False
            violations.append(f"Invalid source_ids cited: {invalid_refs[:3]}")
        checks["evidence_traceable"] = refs_ok

        # 4. Metric accuracy spot-check
        metrics_ok = True
        for dm in plan.decision_metrics_json:
            cand = truth_by_key.get((dm.ad_variant_id, dm.scope.scope_id))
            if cand is None:
                metrics_ok = False
                violations.append(f"Decision metric for unknown pair ({dm.ad_variant_id}, {dm.scope.scope_id})")
                break
            if dm.secondary.meets_limit != cand["secondary"]["meets_limit"]:
                metrics_ok = False
                violations.append(
                    f"Secondary meets_limit mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id})"
                )
        checks["metrics_verified"] = metrics_ok

        # 5. Reasoning & rationale check
        rationale_ok = len(plan.rationale.strip()) >= 20
        checks["rationale_present"] = rationale_ok
        if not rationale_ok:
            violations.append("Rationale is missing or too short")

        # Scores
        evidence_score = 1.0 if (refs_ok and metrics_ok) else (0.5 if (refs_ok or metrics_ok) else 0.0)
        decision_score = sum([budget_ok, elig_ok, caps_ok, sec_ok]) / 4.0
        reasoning_score = 1.0 if rationale_ok else 0.3
        judge_notes = "Deterministic verification passed." if not violations else "; ".join(violations)

        if self.use_llm_judge:
            verdict_obj = self._run_llm_judge(req, plan, truth)
            if verdict_obj is not None:
                reasoning_score = round(0.5 * reasoning_score + 0.5 * verdict_obj.reasoning_quality_score, 3)
                judge_notes = verdict_obj.notes

        overall_score = round((evidence_score + reasoning_score + decision_score) / 3.0, 3)
        passed = len(violations) == 0

        return CaseEvaluationResult(
            case_id=plan.case_id,
            passed=passed,
            evidence_score=round(evidence_score, 3),
            reasoning_score=round(reasoning_score, 3),
            decision_score=round(decision_score, 3),
            overall_score=overall_score,
            deterministic_checks=checks,
            violations=violations,
            judge_notes=judge_notes,
            verdict="PASS" if passed else "FAIL",
        )

    def _run_llm_judge(
        self, req: MarketingRequest, plan: CampaignPlanOutput, truth: dict[str, Any]
    ) -> Optional[LLMJudgeVerdict]:
        prompt = (
            "Audit this marketing budget plan for evidence grounding, comparison logic, and rationale clarity.\n"
            f"Question: {req.question}\n"
            f"Objective: {req.objective}, Secondary: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%\n"
            f"Plan Allocations: {[a.model_dump() for a in plan.allocations_json]}, Unallocated: {plan.unallocated_budget_usd}\n"
            f"Rationale: {plan.rationale}\n"
            f"Ground Truth Candidates Count: {len(truth['candidates'])}, AB Tests: {len(truth['ab_tests'])}\n"
            "Return a score from 0.0 to 1.0 and concise audit notes."
        )
        return self.llm.generate_structured(prompt, LLMJudgeVerdict)

    def evaluate_all(self, plans: list[CampaignPlanOutput]) -> EvaluationSummary:
        results = [self.evaluate_plan(p) for p in plans]
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        return EvaluationSummary(
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            pass_rate_pct=round((passed / total) * 100.0, 2) if total else 0.0,
            avg_evidence_score=round(sum(r.evidence_score for r in results) / total, 3) if total else 0.0,
            avg_reasoning_score=round(sum(r.reasoning_score for r in results) / total, 3) if total else 0.0,
            avg_decision_score=round(sum(r.decision_score for r in results) / total, 3) if total else 0.0,
            avg_overall_score=round(sum(r.overall_score for r in results) / total, 3) if total else 0.0,
            results=results,
        )


def write_evaluation_reports(
    summary: EvaluationSummary,
    evaluation_dir: Path = EVALUATION_DIR,
) -> tuple[Path, Path]:
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    json_path = evaluation_dir / "evaluation_results.json"
    md_path = evaluation_dir / "evaluation.md"

    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    lines = [
        "# AdPilot AI – Independent Evaluation Report",
        "",
        f"- **Total Scored Cases:** {summary.total_cases}",
        f"- **Passed:** {summary.passed_cases} ({summary.pass_rate_pct}%)",
        f"- **Failed:** {summary.failed_cases}",
        f"- **Avg Evidence Score:** {summary.avg_evidence_score}",
        f"- **Avg Reasoning Score:** {summary.avg_reasoning_score}",
        f"- **Avg Decision Score:** {summary.avg_decision_score}",
        f"- **Avg Overall Score:** {summary.avg_overall_score}",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | verdict | overall | evidence | reasoning | decision | notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary.results:
        notes = r.judge_notes.replace("|", "/").replace("\n", " ")[:180]
        lines.append(
            f"| {r.case_id} | {r.verdict} | {r.overall_score} | {r.evidence_score} | {r.reasoning_score} | {r.decision_score} | {notes} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path


def load_plans_from_csv(csv_path: Path) -> list[CampaignPlanOutput]:
    plans: list[CampaignPlanOutput] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            plans.append(
                CampaignPlanOutput(
                    case_id=row["case_id"],
                    allocations_json=json.loads(row["allocations_json"]),
                    unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                    decision_metrics_json=json.loads(row["decision_metrics_json"]),
                    creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                    comparisons_json=json.loads(row["comparisons_json"]),
                    evidence_refs_json=json.loads(row["evidence_refs_json"]),
                    rationale=row["rationale"],
                )
            )
    return plans
