"""Trace logging and CSV validation utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from schemas.models import CampaignPlanOutput
from utils.config import TRACES_DIR

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def save_case_trace(case_id: str, trace_data: dict[str, Any], traces_dir: Path = TRACES_DIR) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    out_path = traces_dir / f"{case_id}.json"
    out_path.write_text(json.dumps(trace_data, indent=2, default=str), encoding="utf-8")
    return out_path


def _compact_json(items: list[Any]) -> str:
    return json.dumps(
        [item.model_dump() if hasattr(item, "model_dump") else item for item in items],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.2f}"


def write_output_csv(plans: list[CampaignPlanOutput], output_path: Path) -> None:
    """Write validated CampaignPlanOutput list to UTF-8 LF CSV matching output_json.md."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_CSV_COLUMNS)
        for p in plans:
            writer.writerow(
                [
                    p.case_id,
                    _compact_json(p.allocations_json),
                    _format_num(p.unallocated_budget_usd),
                    _compact_json(p.decision_metrics_json),
                    _compact_json(p.creative_recommendations_json),
                    _compact_json(p.comparisons_json),
                    _compact_json(p.evidence_refs_json),
                    p.rationale.replace("\r", " ").replace("\n", " ").strip(),
                ]
            )
