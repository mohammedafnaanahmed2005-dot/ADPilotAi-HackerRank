"""Dataset loader and indexed repository for all CSVs, briefs, and SQLite tables."""

from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Optional

from schemas.models import (
    ABTestArm,
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)
from utils.config import DATASET_DIR


def _opt_float(val: object) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _opt_int(val: object) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


class DatasetRepository:
    """In-memory indexed repository over the challenge dataset."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.requests: list[MarketingRequest] = []
        self.requests_by_id: dict[str, MarketingRequest] = {}
        self.sample_requests: list[MarketingRequest] = []
        self.briefs_by_campaign: dict[str, CampaignBrief] = {}
        self.scopes_by_case: dict[str, list[CaseScope]] = defaultdict(list)
        self.scopes_by_id: dict[str, CaseScope] = {}
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = defaultdict(list)
        self.ad_limits_by_key: dict[tuple[str, str], list[AdLimit]] = defaultdict(list)
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self.deliveries_by_id: dict[str, DeliveryRecord] = {}
        self.outcomes_by_delivery: dict[str, list[OutcomeReport]] = defaultdict(list)
        self.secondary_by_delivery: dict[str, list[SecondaryReport]] = defaultdict(list)
        self.ab_tests_by_comparison: dict[str, list[ABTestArm]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[ABTestArm]] = defaultdict(list)
        self.video_segments_by_delivery: dict[str, list[VideoSegmentMetric]] = defaultdict(list)

        self._load_all()

    def _load_all(self) -> None:
        self._load_requests(self.dataset_dir / "marketing_requests.csv", target="main")
        sample_path = self.dataset_dir / "sample_marketing_requests.csv"
        if sample_path.exists():
            self._load_requests(sample_path, target="sample")
        self._load_briefs()
        self._load_scopes()
        self._load_ads()
        self._load_ad_limits()
        self._load_deliveries()
        self._load_outcomes()
        self._load_secondary()
        self._load_ab_tests()
        self._load_video_segments()

    def _load_requests(self, path: Path, target: str) -> None:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                req = MarketingRequest(
                    case_id=row["case_id"],
                    campaign_id=row["campaign_id"],
                    question=row["question"],
                    as_of=row["as_of"],
                    decision_deadline=row["decision_deadline"],
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"],  # type: ignore[arg-type]
                    success_event=row["success_event"],
                    outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"],
                    secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
                if target == "main":
                    self.requests.append(req)
                    self.requests_by_id[req.case_id] = req
                else:
                    self.sample_requests.append(req)

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`?(campaign_\d+)`?", text)
            if not m:
                continue
            cid = m.group(1)
            title = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else cid
            self.briefs_by_campaign[cid] = CampaignBrief(
                campaign_id=cid,
                title=title,
                brand_slug=md_path.stem,
                raw_markdown=text,
            )

    def _query(self, db_name: str, sql: str) -> list[sqlite3.Row]:
        conn = sqlite3.connect(self.dataset_dir / db_name)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def _load_scopes(self) -> None:
        for r in self._query("case_scopes.sqlite", "SELECT * FROM case_scopes"):
            sc = CaseScope(
                scope_id=r["scope_id"],
                case_id=r["case_id"],
                country=r["country"],
                region=r["region"],
                audience=r["audience"],
                platform=r["platform"],
                channel=r["channel"],
                device=r["device"],
                os=r["os"],
                language=r["language"],
                age_band=r["age_band"],
                eligible=_opt_int(r["eligible"]),
                max_spend_usd=_opt_float(r["max_spend_usd"]),
            )
            if sc.case_id:
                self.scopes_by_case[sc.case_id].append(sc)
            self.scopes_by_id[sc.scope_id] = sc

    def _load_ads(self) -> None:
        for r in self._query("ads.sqlite", "SELECT * FROM ads"):
            ad = AdRecord(
                ad_id=r["ad_id"],
                campaign_id=r["campaign_id"],
                ad_copy=r["ad_copy"] or "",
                cta=r["cta"] or "",
                media_path=r["media_path"],
                ad_source=r["ad_source"] or "campaign",
                brand=r["brand"] or "",
            )
            self.ads_by_id[ad.ad_id] = ad
            self.ads_by_campaign[ad.campaign_id].append(ad)

    def _load_ad_limits(self) -> None:
        for r in self._query("ad_limits.sqlite", "SELECT * FROM ad_limits"):
            lim = AdLimit(
                limit_id=r["limit_id"],
                scope_id=r["scope_id"],
                ad_id=r["ad_id"],
                max_spend_usd=_opt_float(r["max_spend_usd"]),
                remaining_capacity=_opt_int(r["remaining_capacity"]),
                effective_on=r["effective_on"],
                reported_on=r["reported_on"],
                reason=r["reason"],
            )
            self.ad_limits_by_key[(lim.scope_id, lim.ad_id)].append(lim)

    def _load_deliveries(self) -> None:
        for r in self._query("delivery_report.sqlite", "SELECT * FROM delivery_report"):
            d = DeliveryRecord(
                delivery_id=r["delivery_id"],
                scope_id=r["scope_id"],
                delivery_date=r["delivery_date"],
                impressions=_opt_int(r["impressions"]) or 0,
                clicks=_opt_int(r["clicks"]) or 0,
                interactions=_opt_int(r["interactions"]),
                video_starts=_opt_int(r["video_starts"]),
                spend_usd=_opt_float(r["spend_usd"]) or 0.0,
                ad_id=r["ad_id"],
            )
            self.deliveries_by_scope[d.scope_id].append(d)
            self.deliveries_by_id[d.delivery_id] = d

    def _load_outcomes(self) -> None:
        for r in self._query("outcome_reports.sqlite", "SELECT * FROM outcome_reports"):
            o = OutcomeReport(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                event=r["event"],
                stage=r["stage"],
                count=_opt_int(r["count"]),
                reported_on=r["reported_on"],
                settles_on=r["settles_on"],
                measurement_definition=r["measurement_definition"],
            )
            self.outcomes_by_delivery[o.delivery_id].append(o)

    def _load_secondary(self) -> None:
        for r in self._query("secondary_reports.sqlite", "SELECT * FROM secondary_reports"):
            s = SecondaryReport(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                metric=r["metric"],
                numerator=_opt_int(r["numerator"]),
                denominator=_opt_int(r["denominator"]),
                window_days=_opt_int(r["window_days"]),
                reported_on=r["reported_on"],
                settles_on=r["settles_on"],
            )
            self.secondary_by_delivery[s.delivery_id].append(s)

    def _load_ab_tests(self) -> None:
        for r in self._query("ab_tests.sqlite", "SELECT * FROM ab_tests"):
            arm = ABTestArm(
                comparison_id=r["comparison_id"],
                arm_id=r["arm_id"],
                delivery_id=r["delivery_id"],
                assignment_method=r["assignment_method"],
                changed_element=r["changed_element"],
                held_fixed=r["held_fixed"],
                reported_on=r["reported_on"],
            )
            self.ab_tests_by_comparison[arm.comparison_id].append(arm)
            self.ab_tests_by_delivery[arm.delivery_id].append(arm)

    def _load_video_segments(self) -> None:
        for r in self._query("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics"):
            vs = VideoSegmentMetric(
                segment_report_id=r["segment_report_id"],
                delivery_id=r["delivery_id"],
                segment_start_ms=int(r["segment_start_ms"]),
                segment_end_ms=int(r["segment_end_ms"]),
                playbacks_at_start=int(r["playbacks_at_start"]),
                playbacks_at_end=int(r["playbacks_at_end"]),
                cta_clicks=int(r["cta_clicks"]),
                reported_on=r["reported_on"],
            )
            self.video_segments_by_delivery[vs.delivery_id].append(vs)

    def resolve_media_path(self, rel_path: Optional[str]) -> Optional[Path]:
        if not rel_path:
            return None
        p = self.dataset_dir / rel_path
        return p if p.exists() else None
