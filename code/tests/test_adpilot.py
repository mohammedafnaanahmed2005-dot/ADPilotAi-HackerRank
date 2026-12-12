"""Automated unit and integration tests for AdPilot AI."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import pytest

from agent.decision_agent import MarketingDecisionAgent
from data.loader import DatasetRepository
from evaluation.evaluator import IndependentEvaluator
from optimization.budget_optimizer import optimize_budget
from schemas.models import AllocationItem, ScopeRef
from tools.brief_retrieval import retrieve_client_brief
from tools.performance_retrieval import retrieve_performance


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture(scope="module")
def agent(repo: DatasetRepository) -> MarketingDecisionAgent:
    return MarketingDecisionAgent(repo, inspect_images=False)


@pytest.fixture(scope="module")
def evaluator(repo: DatasetRepository) -> IndependentEvaluator:
    return IndependentEvaluator(repo, use_llm_judge=False)


def test_dataset_loaded(repo: DatasetRepository) -> None:
    assert len(repo.requests) == 500
    assert len(repo.sample_requests) == 37
    assert len(repo.briefs_by_campaign) == 30


def test_cutoff_pending_secondary_case_01(repo: DatasetRepository) -> None:
    perf = retrieve_performance(repo, "case_01")
    seattle_text = [
        c for c in perf["candidates"] if c["ad_variant_id"] == "ad_12" and c["scope_id"] == "scope_29"
    ]
    assert len(seattle_text) == 1
    assert seattle_text[0]["secondary"]["status"] == "pending"
    assert seattle_text[0]["secondary"]["meets_limit"] is None


def test_exact_boundary_gte_case_25(agent: MarketingDecisionAgent) -> None:
    plan = agent.run_case("case_25", save_trace=False)
    assert len(plan.allocations_json) == 1
    assert plan.allocations_json[0].ad_variant_id == "ad_113"
    assert plan.allocations_json[0].allocation_usd == 65.0
    assert plan.unallocated_budget_usd == 106.0


def test_per_ad_net_value_override_case_36(agent: MarketingDecisionAgent) -> None:
    plan = agent.run_case("case_36", save_trace=False)
    total = sum(a.allocation_usd for a in plan.allocations_json) + plan.unallocated_budget_usd
    assert abs(total - 125.0) < 1e-6


def test_min_outcomes_threshold_case_43(agent: MarketingDecisionAgent) -> None:
    plan = agent.run_case("case_43", save_trace=False)
    total = sum(a.allocation_usd for a in plan.allocations_json) + plan.unallocated_budget_usd
    assert abs(total - 160.0) < 1e-6


def test_budget_optimizer_respects_caps() -> None:
    cands = [
        {
            "ad_variant_id": "ad_1",
            "scope_id": "sc_1",
            "scope_max_spend_usd": 60.0,
            "ad_max_spend_usd": 25.0,
        },
        {
            "ad_variant_id": "ad_2",
            "scope_id": "sc_1",
            "scope_max_spend_usd": 60.0,
            "ad_max_spend_usd": None,
        },
    ]
    allocs, unalloc = optimize_budget(100.0, cands, one_ad_per_scope=False)
    assert len(allocs) == 2
    assert allocs[0].allocation_usd == 25.0
    assert allocs[1].allocation_usd == 35.0
    assert unalloc == 40.0


def test_evaluator_passes_valid_sample_plans(
    agent: MarketingDecisionAgent, evaluator: IndependentEvaluator
) -> None:
    for cid in ["case_01", "case_02", "case_03", "case_11", "case_12", "case_16", "case_25", "case_26"]:
        plan = agent.run_case(cid, save_trace=False)
        res = evaluator.evaluate_plan(plan)
        assert res.passed, f"{cid} failed: {res.violations}"


def test_evaluator_catches_budget_and_eligibility_violations(
    agent: MarketingDecisionAgent, evaluator: IndependentEvaluator
) -> None:
    plan = agent.run_case("case_01", save_trace=False)
    bad_plan = plan.model_copy(deep=True)
    bad_plan.unallocated_budget_usd = 999.0
    bad_plan.allocations_json.append(
        AllocationItem(ad_variant_id="ad_999", scope=ScopeRef(scope_id="scope_bad"), allocation_usd=10.0)
    )
    res = evaluator.evaluate_plan(bad_plan)
    assert not res.passed
    assert not res.deterministic_checks["budget_reconciles"]
    assert not res.deterministic_checks["eligibility_ok"]
