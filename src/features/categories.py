"""Group raw 311 complaint types into a small set of categories.

Rules live in configs/categories.yaml (first match wins).
"""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd
import yaml

from src.utils.config import resolve_path


def load_rules(path: str = "configs/categories.yaml") -> tuple[list[tuple[str, list[re.Pattern]]], str]:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rules = [
        (c["name"], [re.compile(p, flags=re.IGNORECASE) for p in c["patterns"]])
        for c in cfg["categories"]
    ]
    return rules, cfg.get("default", "other")


def categorize(complaint_type: str, rules, default: str = "other") -> str:
    text = str(complaint_type)
    for name, patterns in rules:
        if any(p.search(text) for p in patterns):
            return name
    return default


def build_mapping(complaint_types: Iterable[str], path: str = "configs/categories.yaml") -> dict[str, str]:
    """Map each unique complaint type to a category. Cheap: only a few hundred unique types."""
    rules, default = load_rules(path)
    return {ct: categorize(ct, rules, default) for ct in set(complaint_types)}


def coverage_report(df: pd.DataFrame, mapping: dict[str, str], type_col: str = "complaint_type",
                    count_col: str = "n") -> pd.DataFrame:
    """Requests and share per category, plus how many distinct complaint types it contains."""
    tmp = df[[type_col, count_col]].copy()
    tmp["category"] = tmp[type_col].map(mapping)
    out = tmp.groupby("category").agg(requests=(count_col, "sum"), complaint_types=(type_col, "nunique"))
    out["share_pct"] = (100 * out["requests"] / out["requests"].sum()).round(2)
    return out.sort_values("requests", ascending=False)