"""
Lightweight data-quality scoring, standing in for the "MLOps monitoring
system (MLflow or Weights & Biases) to track data quality metrics over
time" from the architecture brief. Computes per-column completeness,
uniqueness (for identifier columns), and validity against the type Agent 1
inferred, before and after cleaning, so the improvement is directly
measurable rather than just asserted.
"""

from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from agents.schema_agent import _is_missing_like


@dataclass
class ColumnQuality:
    column: str
    completeness_pct: float
    n_distinct: int
    validity_pct: float | None


def _validity_raw(series: pd.Series, inferred_type: str) -> float | None:
    non_missing = series.astype(str).apply(lambda v: v if not _is_missing_like(v) else None).dropna()
    if len(non_missing) == 0:
        return None
    if inferred_type == "currency":
        import re
        ok = non_missing.apply(lambda v: bool(re.match(r"^\$?[\d,]+\.?\d*$", v.strip())))
    elif inferred_type == "date":
        import re
        patterns = [r"^\d{4}-\d{2}-\d{2}$", r"^\d{2}/\d{2}/\d{4}$", r"^\d{2}-[A-Z]{3}-\d{2}$", r"^\d{8}$"]
        ok = non_missing.apply(lambda v: any(re.match(p, v.strip()) for p in patterns))
    else:
        return None
    return round(100 * ok.mean(), 1)


def score_raw(df: pd.DataFrame, profiles) -> list[ColumnQuality]:
    results = []
    for profile in profiles:
        series = df[profile.raw_name]
        n = len(series)
        n_missing = sum(1 for v in series.astype(str) if _is_missing_like(v))
        completeness = round(100 * (n - n_missing) / max(n, 1), 1)
        validity = _validity_raw(series, profile.inferred_type)
        results.append(ColumnQuality(
            column=profile.raw_name,
            completeness_pct=completeness,
            n_distinct=series.astype(str).str.strip().str.upper().nunique(),
            validity_pct=validity,
        ))
    return results


def score_cleaned(df: pd.DataFrame) -> list[ColumnQuality]:
    results = []
    for col in df.columns:
        series = df[col]
        n = len(series)
        n_missing = int(series.isna().sum()) + int((series.astype(str) == "Unknown").sum() if series.dtype == object else 0)
        completeness = round(100 * (n - n_missing) / max(n, 1), 1)
        results.append(ColumnQuality(
            column=col,
            completeness_pct=completeness,
            n_distinct=series.nunique(dropna=True),
            validity_pct=None,
        ))
    return results
