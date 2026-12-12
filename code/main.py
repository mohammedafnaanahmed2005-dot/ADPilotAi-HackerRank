"""Official challenge entry point: runs AdPilot AI across all 500 requests, evaluates, and generates reports."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.decision_agent import MarketingDecisionAgent
from data.loader import DatasetRepository
from evaluation.evaluator import IndependentEvaluator, write_evaluation_reports
from schemas.models import CampaignPlanOutput
from utils.config import EVALUATION_DIR, REPO_ROOT, settings
from utils.llm import GeminiClient, UsageTracker
from utils.logger import write_output_csv


def write_usage_report(tracker: UsageTracker, total_requests: int, out_path: Path) -> None:
    snap = tracker.snapshot()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# AdPilot AI – Token Usage and Cost Report",
        "",
        f"- **Total Scored Requests:** {total_requests}",
        f"- **Gemini API Enabled:** {settings.has_api_key}",
        "",
    ]
    if not snap:
        lines.extend(
            [
                "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
                f"| google-genai | {settings.gemini_model} | 0 | 0 | 0 | 0 | $0.0000 |",
                "",
                "- **Total Tokens:** 0 (0.00 avg/request)",
                "- **Estimated Total Cost:** $0.0000 ($0.000000 avg/request)",
                "- **Note:** Executed in deterministic offline mode because `GEMINI_API_KEY` was not set in the environment. Set `GEMINI_API_KEY` in `.env` to enable live Gemini reasoning and multimodal vision calls.",
            ]
        )
    else:
        lines.extend(
            [
                "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        tot_tokens = 0
        tot_cost = 0.0
        for st in snap.values():
            tot_tokens += st.total_tokens
            tot_cost += st.estimated_cost_usd
            lines.append(
                f"| {st.provider} | {st.model_name} | {st.calls} | {st.input_tokens} | {st.output_tokens} | {st.total_tokens} | ${st.estimated_cost_usd:.4f} |"
            )
        avg_tok = tot_tokens / max(1, total_requests)
        avg_cost = tot_cost / max(1, total_requests)
        lines.extend(
            [
                "",
                f"- **Total Tokens:** {tot_tokens} ({avg_tok:.2f} avg/request)",
                f"- **Estimated Total Cost:** ${tot_cost:.4f} (${avg_cost:.6f} avg/request)",
            ]
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    repo = DatasetRepository()
    tracker = UsageTracker()
    llm = GeminiClient(tracker=tracker)
    agent = MarketingDecisionAgent(repo, llm=llm, inspect_images=llm.available)

    requests = repo.requests
    plans_by_id: dict[str, CampaignPlanOutput] = {}

    if llm.available and settings.max_workers > 1:
        with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
            futs = {pool.submit(agent.run_case, req.case_id, True): req.case_id for req in requests}
            for fut in as_completed(futs):
                cid = futs[fut]
                plans_by_id[cid] = fut.result()
    else:
        for req in requests:
            plans_by_id[req.case_id] = agent.run_case(req.case_id, save_trace=True)

    ordered_plans = [plans_by_id[req.case_id] for req in requests]
    output_csv = REPO_ROOT / "output.csv"
    write_output_csv(ordered_plans, output_csv)

    evaluator = IndependentEvaluator(repo, llm=llm, use_llm_judge=False)
    summary = evaluator.evaluate_all(ordered_plans)
    eval_md, eval_json = write_evaluation_reports(summary)
    usage_md = EVALUATION_DIR / "usage_report.md"
    write_usage_report(tracker, len(ordered_plans), usage_md)

    elapsed = time.time() - t0
    print(
        f"AdPilot AI complete in {elapsed:.1f}s | "
        f"Output: {output_csv} ({len(ordered_plans)} rows) | "
        f"Eval: {summary.passed_cases}/{summary.total_cases} passed ({summary.pass_rate_pct}%) | "
        f"Reports: {eval_md}, {usage_md}"
    )


if __name__ == "__main__":
    main()
