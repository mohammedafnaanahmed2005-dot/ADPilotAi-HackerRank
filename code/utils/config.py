"""Configuration and environment management for AdPilot AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve paths relative to repository root
CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = CODE_DIR / "traces"
EVALUATION_DIR = CODE_DIR / "evaluation"

# Load .env from code/ or repo root if present
load_dotenv(CODE_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self) -> None:
        self.gemini_api_key: str = (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        self.gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.gemini_vision_model: str = os.environ.get(
            "GEMINI_VISION_MODEL", self.gemini_model
        )
        self.gemini_judge_model: str = os.environ.get(
            "GEMINI_JUDGE_MODEL", self.gemini_model
        )
        self.max_workers: int = int(os.environ.get("ADPILOT_MAX_WORKERS", "4"))
        self.enable_vision: bool = (
            os.environ.get("ADPILOT_ENABLE_VISION", "true").lower() == "true"
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key.strip())


settings = Settings()
