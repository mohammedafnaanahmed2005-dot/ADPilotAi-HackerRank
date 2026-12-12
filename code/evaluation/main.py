"""CLI entry point for the Independent Evaluation Agent."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.loader import DatasetRepository
from evaluation.evaluator import (
    IndependentEvaluator,
    load_plans_from_csv,
    write_evaluation_reports,
)
from utils.config import REPO_ROOT


def main() -> None:
    output_csv = REPO_ROOT / "output.csv"
    if not output_csv.exists():
        raise FileNotFoundError(f"Expected generated output.csv at {output_csv}")

    repo = DatasetRepository()
    plans = load_plans_from_csv(output_csv)
    evaluator = IndependentEvaluator(repo, use_llm_judge=False)
    summary = evaluator.evaluate_all(plans)
    md_path, json_path = write_evaluation_reports(summary)
    print(
        f"Evaluation complete: {summary.passed_cases}/{summary.total_cases} passed "
        f"({summary.pass_rate_pct}%). Reports written to {md_path} and {json_path}."
    )


if __name__ == "__main__":
    main()
