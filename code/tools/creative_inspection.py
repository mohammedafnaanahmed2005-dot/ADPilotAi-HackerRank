"""Tool C: Creative Inspection (copy, metadata, video segments, and Gemini Vision)."""

from __future__ import annotations

import threading
from typing import Any, Optional

from data.loader import DatasetRepository
from utils.config import settings
from utils.llm import GeminiClient


def _ms_to_mmss(ms: int) -> str:
    secs = ms // 1000
    mins, rem = divmod(secs, 60)
    return f"{mins:02d}:{rem:02d}"


class CreativeInspector:
    """Inspects ad copy, media metadata, video segments, and image assets (with caching)."""

    def __init__(self, repo: DatasetRepository, llm: Optional[GeminiClient] = None) -> None:
        self.repo = repo
        self.llm = llm
        self._vision_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def inspect_case_creatives(
        self,
        case_id: str,
        as_of: str,
        inspect_images: bool = False,
    ) -> dict[str, Any]:
        req = self.repo.requests_by_id.get(case_id)
        if req is None:
            for sr in self.repo.sample_requests:
                if sr.case_id == case_id:
                    req = sr
                    break
        if req is None:
            raise ValueError(f"Unknown case_id: {case_id}")

        campaign_ads = self.repo.ads_by_campaign.get(req.campaign_id, [])
        scopes = self.repo.scopes_by_case.get(case_id, [])

        # Gather video segment metrics for deliveries in this case
        video_insights: list[dict[str, Any]] = []
        for sc in scopes:
            for d in self.repo.deliveries_by_scope.get(sc.scope_id, []):
                if d.delivery_date > as_of:
                    continue
                segs = [
                    s
                    for s in self.repo.video_segments_by_delivery.get(d.delivery_id, [])
                    if s.reported_on <= as_of
                ]
                if segs:
                    segs_sorted = sorted(segs, key=lambda x: x.segment_start_ms)
                    best_seg = max(
                        segs_sorted,
                        key=lambda x: (x.cta_clicks / max(1, x.playbacks_at_start), x.cta_clicks),
                    )
                    video_insights.append(
                        {
                            "ad_id": d.ad_id,
                            "scope_id": sc.scope_id,
                            "delivery_id": d.delivery_id,
                            "segments": [
                                {
                                    "segment_report_id": s.segment_report_id,
                                    "timestamp_range": f"{_ms_to_mmss(s.segment_start_ms)}–{_ms_to_mmss(s.segment_end_ms)}",
                                    "playbacks_at_start": s.playbacks_at_start,
                                    "playbacks_at_end": s.playbacks_at_end,
                                    "cta_clicks": s.cta_clicks,
                                }
                                for s in segs_sorted
                            ],
                            "peak_segment_id": best_seg.segment_report_id,
                            "peak_timestamp": f"{_ms_to_mmss(best_seg.segment_start_ms)}–{_ms_to_mmss(best_seg.segment_end_ms)}",
                            "peak_cta_clicks": best_seg.cta_clicks,
                        }
                    )

        ads_summary: list[dict[str, Any]] = []
        for ad in campaign_ads:
            media_file = self.repo.resolve_media_path(ad.media_path)
            media_type = "none"
            vision_desc: Optional[str] = None
            if media_file:
                ext = media_file.suffix.lower()
                if ext in {".jpg", ".jpeg", ".png"}:
                    media_type = "image"
                    if inspect_images and self.llm and self.llm.available and settings.enable_vision:
                        vision_desc = self._inspect_image_cached(ad.media_path or "", media_file)
                elif ext in {".mp4", ".mov"}:
                    media_type = "video"

            ads_summary.append(
                {
                    "ad_id": ad.ad_id,
                    "ad_source": ad.ad_source,
                    "brand": ad.brand,
                    "ad_copy": ad.ad_copy,
                    "cta": ad.cta,
                    "media_path": ad.media_path,
                    "media_type": media_type,
                    "media_exists": media_file is not None,
                    "vision_summary": vision_desc,
                }
            )

        return {
            "campaign_id": req.campaign_id,
            "ads": ads_summary,
            "video_segment_insights": video_insights,
        }

    def _inspect_image_cached(self, key: str, image_path: Any) -> Optional[str]:
        with self._lock:
            if key in self._vision_cache:
                return self._vision_cache[key]
        desc = self.llm.inspect_image(  # type: ignore[union-attr]
            image_path,
            "Describe the main visual subject, any visible text/offer/CTA, background setting, and product focus in 2 concise sentences for a marketing analyst.",
        )
        if desc:
            with self._lock:
                self._vision_cache[key] = desc.strip()
        return desc
