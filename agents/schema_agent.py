"""
Agent 1: Schema Scanner.

Scans an undocumented legacy table (garbled mainframe-style column names,
no schema, no data dictionary) and infers, for each column: a canonical
semantic name, a likely data type, and the specific quality issues present
in the sampled values. This is the "map data relationships" role from the
architecture brief's multi-agent design (LangGraph/CrewAI in production;
plain sequential Python objects here to keep the demo dependency-free while
preserving the same two-agent handoff).
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field

import pandas as pd

MISSING_SENTINELS = {"", "NULL", "N/A", "-999", "UNK", "9999-99-99", "9999", "9"}

CANONICAL_NAME_HINTS = {
    "patient_id": ["pt_id", "mbr_id"],
    "patient_name": ["pt_nm", "patient_name"],
    "date_of_birth": ["dob"],
    "gender": ["gndr", "gender_cd", "sex_cd"],
    "policy_status": ["plcy_st", "plcy_status"],
    "claim_date": ["clm_dt", "claim_date"],
    "claim_amount": ["clm_amt", "claim_amount"],
    "diagnosis_code": ["diag_cd", "diagnosis"],
    "provider_name": ["prov_nm", "provider_name"],
    "region": ["region_cd", "rgn_cd"],
}

DATE_PATTERNS = [
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d{2}/\d{2}/\d{4}$"),
    re.compile(r"^\d{2}-[A-Z]{3}-\d{2}$"),
    re.compile(r"^\d{8}$"),
]
CURRENCY_PATTERN = re.compile(r"^\$?[\d,]+\.?\d*$")


@dataclass
class ColumnProfile:
    raw_name: str
    canonical_name: str
    inferred_type: str
    n_distinct: int
    n_missing_like: int
    sample_values: list = field(default_factory=list)
    issues: list = field(default_factory=list)


def _infer_canonical_name(col: str) -> str:
    col_lower = col.lower()
    for canonical, hints in CANONICAL_NAME_HINTS.items():
        if any(h in col_lower for h in hints):
            return canonical
    return col_lower


def _looks_like_date(values: list) -> float:
    hits = sum(1 for v in values if any(p.match(str(v).strip()) for p in DATE_PATTERNS))
    return hits / max(len(values), 1)


def _looks_like_currency(values: list) -> float:
    hits = sum(1 for v in values if CURRENCY_PATTERN.match(str(v).strip()))
    return hits / max(len(values), 1)


def _is_missing_like(v) -> bool:
    return str(v).strip().upper() in {s.upper() for s in MISSING_SENTINELS} or str(v).strip() == ""


def profile_column(df: pd.DataFrame, col: str) -> ColumnProfile:
    values = df[col].astype(str).tolist()
    non_missing = [v for v in values if not _is_missing_like(v)]
    canonical = _infer_canonical_name(col)

    date_score = _looks_like_date(non_missing)
    currency_score = _looks_like_currency(non_missing)
    n_distinct = df[col].astype(str).str.strip().str.upper().nunique()

    if canonical in ("date_of_birth", "claim_date") or date_score > 0.7:
        inferred_type = "date"
    elif canonical == "claim_amount" or currency_score > 0.7:
        inferred_type = "currency"
    elif n_distinct <= 12 and canonical in ("gender", "policy_status", "region"):
        inferred_type = "categorical"
    elif canonical == "patient_id":
        inferred_type = "identifier"
    else:
        inferred_type = "text"

    issues = []
    n_missing = sum(1 for v in values if _is_missing_like(v))
    if n_missing:
        issues.append(f"{n_missing} missing/sentinel values across {len(MISSING_SENTINELS)} different missing-value conventions")
    if inferred_type == "date" and 0 < date_score < 1:
        issues.append("multiple date formats mixed within the same column")
    if inferred_type == "categorical":
        issues.append(f"{n_distinct} distinct raw spellings/codes representing what is likely a small controlled vocabulary")
    if inferred_type in ("text", "identifier"):
        has_case_variation = len(set(v.strip() for v in non_missing)) != len(set(v.strip().upper() for v in non_missing))
        if has_case_variation:
            issues.append("inconsistent casing")
        has_whitespace = any(v != v.strip() for v in non_missing)
        if has_whitespace:
            issues.append("leading/trailing whitespace")

    return ColumnProfile(
        raw_name=col,
        canonical_name=canonical,
        inferred_type=inferred_type,
        n_distinct=n_distinct,
        n_missing_like=n_missing,
        sample_values=non_missing[:5],
        issues=issues,
    )


def scan_schema(df: pd.DataFrame) -> list[ColumnProfile]:
    return [profile_column(df, col) for col in df.columns]
