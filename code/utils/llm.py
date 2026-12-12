"""Modular Gemini LLM & Vision client with token usage and cost tracking."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from utils.config import settings

T = TypeVar("T", bound=BaseModel)

# Approximate Gemini pricing per 1M tokens (USD) for usage reporting
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


@dataclass
class ModelUsageStats:
    provider: str = "google-genai"
    model_name: str = ""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(self.model_name, (0.15, 0.60))
        return (self.input_tokens / 1_000_000.0) * in_rate + (
            self.output_tokens / 1_000_000.0
        ) * out_rate


class UsageTracker:
    """Thread-safe token and call tracker across all model invocations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_model: dict[str, ModelUsageStats] = {}

    def record(self, model_name: str, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            if model_name not in self._by_model:
                self._by_model[model_name] = ModelUsageStats(model_name=model_name)
            st = self._by_model[model_name]
            st.calls += 1
            st.input_tokens += max(0, input_tokens)
            st.output_tokens += max(0, output_tokens)

    def snapshot(self) -> dict[str, ModelUsageStats]:
        with self._lock:
            return {
                k: ModelUsageStats(
                    provider=v.provider,
                    model_name=v.model_name,
                    calls=v.calls,
                    input_tokens=v.input_tokens,
                    output_tokens=v.output_tokens,
                )
                for k, v in self._by_model.items()
            }


class GeminiClient:
    """Wrapper over google.genai.Client supporting structured JSON and vision."""

    def __init__(self, tracker: Optional[UsageTracker] = None) -> None:
        self.tracker = tracker or UsageTracker()
        self._client: Any = None
        if settings.has_api_key:
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=settings.gemini_api_key)

    @property
    def available(self) -> bool:
        return self._client is not None

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        model_name: Optional[str] = None,
        system_instruction: Optional[str] = None,
    ) -> Optional[T]:
        if not self._client:
            return None
        from google.genai import types  # type: ignore

        model = model_name or settings.gemini_model
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            system_instruction=system_instruction,
        )
        resp = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=cfg,
        )
        usage = getattr(resp, "usage_metadata", None)
        if usage:
            self.tracker.record(
                model,
                getattr(usage, "prompt_token_count", 0) or 0,
                getattr(usage, "candidates_token_count", 0) or 0,
            )
        if getattr(resp, "parsed", None) is not None:
            return resp.parsed  # type: ignore[return-value]
        if getattr(resp, "text", None):
            return schema.model_validate_json(resp.text)
        return None

    def inspect_image(
        self,
        image_path: Path,
        prompt: str,
        model_name: Optional[str] = None,
    ) -> Optional[str]:
        if not self._client or not image_path.exists():
            return None
        from google.genai import types  # type: ignore

        model = model_name or settings.gemini_vision_model
        mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        img_bytes = image_path.read_bytes()
        resp = self._client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.1),
        )
        usage = getattr(resp, "usage_metadata", None)
        if usage:
            self.tracker.record(
                model,
                getattr(usage, "prompt_token_count", 0) or 0,
                getattr(usage, "candidates_token_count", 0) or 0,
            )
        return getattr(resp, "text", None)
