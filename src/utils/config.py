"""Config and environment helpers."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def resolve_path(path: str | Path) -> Path:
    """Turn a repo-relative path into an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_app_token() -> str | None:
    """Socrata app token from the environment (.env). Returns None if missing."""
    return os.getenv("SOCRATA_APP_TOKEN") or None