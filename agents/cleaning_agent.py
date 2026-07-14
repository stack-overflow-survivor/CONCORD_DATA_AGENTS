"""
Agent 2: Cleaning Agent.

Consumes the schema profile produced by Agent 1 (schema_agent.py) and
generates + executes the actual pandas cleaning operations per column --
the "dynamically generate, validate, and execute Python/SQL data-cleaning
scripts" role from the architecture brief. Each column's cleaning function
is chosen based on Agent 1's inferred type, so this agent never needs to be
hand-configured for a new legacy table with a similar shape.

(In production, this dispatch table is where a fine-tuned 7B/8B model would
generate the transform code per column, validated before execution. Here
the transforms are deterministic Python functions -- same architecture,
zero GPU required to run the demo.)
"""

from __future__ import annotations
import re
from dataclasses import dataclass

import pandas as pd

from agents.schema_agent import ColumnProfile, MISSING_SENTINELS, _is_missing_like

GENDER_MAP = {
    "M": "Male", "F": "Female", "MALE": "Male", "FEMALE": "Female",
    "1": "Male", "2": "Female",
}
STATUS_MAP = {
    "A": "Active", "ACTIVE": "Active",
    "I": "Inactive", "INACTV": "Inactive", "INACTIVE": "Inactive",
    "TERM'D": "Terminated", "TERM": "Terminated",
}
REGION_MAP = {
    "NE": "Northeast", "NORTH EAST": "Northeast",
    "SW": "Southwest", "SOUTH-WEST": "Southwest",
    "MW": "Midwest", "MIDWEST": "Midwest",
    "SE": "Southeast", "SOUTH EAST": "Southeast",
    "W": "West", "WEST": "West",
}


@dataclass
class CleaningLogEntry:
    column: str
    canonical_name: str
    action: str


def _clean_date(series: pd.Series) -> tuple[pd.Series, int]:
    def parse(v):
        if _is_missing_like(v):
            return pd.NaT
        v = str(v).strip()
        # "%d-%b-%y" is a classic legacy Y2K trap: a bare 2-digit year is
        # ambiguous. We apply an explicit pivot (>30 -> 19xx, else 20xx)
        # rather than trusting strptime's default (which pivots at 69 and
        # would silently put some birth years in the future).
        try:
            return _parse_dd_mon_yy(v)
        except (ValueError, TypeError):
            pass
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
            try:
                return pd.to_datetime(v, format=fmt)
            except (ValueError, TypeError):
                continue
        return pd.NaT

    def _parse_dd_mon_yy(v):
        import re
        m = re.match(r"^(\d{2})-([A-Za-z]{3})-(\d{2})$", v)
        if not m:
            raise ValueError("not dd-mon-yy")
        day, mon, yy = m.groups()
        yy_int = int(yy)
        year = 1900 + yy_int if yy_int > 30 else 2000 + yy_int
        return pd.to_datetime(f"{day}-{mon}-{year}", format="%d-%b-%Y")

    parsed = series.apply(parse)
    n_unparseable = int((parsed.isna() & ~series.apply(_is_missing_like)).sum())
    return parsed.dt.strftime("%Y-%m-%d"), n_unparseable


def _clean_currency(series: pd.Series) -> tuple[pd.Series, int]:
    def parse(v):
        if _is_missing_like(v):
            return None
        v = str(v).strip().replace("$", "").replace(",", "")
        try:
            val = float(v)
            return val if val >= 0 else None
        except ValueError:
            return None

    parsed = series.apply(parse)
    n_bad = int(parsed.isna().sum() - series.apply(_is_missing_like).sum())
    return parsed, max(n_bad, 0)


def _clean_categorical(series: pd.Series, mapping: dict) -> tuple[pd.Series, int]:
    def parse(v):
        if _is_missing_like(v):
            return "Unknown"
        key = str(v).strip().upper()
        return mapping.get(key, "Unknown")

    parsed = series.apply(parse)
    n_unmapped = int((parsed == "Unknown").sum())
    return parsed, n_unmapped


def _clean_identifier(series: pd.Series) -> tuple[pd.Series, int]:
    cleaned = series.astype(str).str.strip().str.upper()
    n_fixed = int((cleaned != series.astype(str)).sum())
    return cleaned, n_fixed


def _clean_name(series: pd.Series) -> tuple[pd.Series, int]:
    def parse(v):
        v = str(v).strip()
        if "," in v:
            last, first = [p.strip() for p in v.split(",", 1)]
            return f"{first.title()} {last.title()}"
        return v.title()

    cleaned = series.apply(parse)
    n_fixed = int((cleaned != series.astype(str)).sum())
    return cleaned, n_fixed


def clean_dataframe(df: pd.DataFrame, profiles: list[ColumnProfile]) -> tuple[pd.DataFrame, list[CleaningLogEntry]]:
    cleaned = pd.DataFrame(index=df.index)
    log: list[CleaningLogEntry] = []

    for profile in profiles:
        col = profile.raw_name
        series = df[col]
        canonical = profile.canonical_name

        if profile.inferred_type == "date":
            result, n_issue = _clean_date(series)
            action = f"parsed {len(DATE_FMT_NOTE)} legacy date formats -> ISO 8601; {n_issue} unparseable set to null"
        elif profile.inferred_type == "currency":
            result, n_issue = _clean_currency(series)
            action = f"stripped $/commas, coerced to float, dropped {n_issue} invalid/negative sentinel values"
        elif canonical == "gender":
            result, n_issue = _clean_categorical(series, GENDER_MAP)
            action = f"normalized {profile.n_distinct} raw spellings to a controlled vocabulary (Male/Female/Unknown); {n_issue} unmapped"
        elif canonical == "policy_status":
            result, n_issue = _clean_categorical(series, STATUS_MAP)
            action = f"normalized {profile.n_distinct} raw spellings to Active/Inactive/Terminated/Unknown; {n_issue} unmapped"
        elif canonical == "region":
            result, n_issue = _clean_categorical(series, REGION_MAP)
            action = f"normalized {profile.n_distinct} raw spellings to standard region names; {n_issue} unmapped"
        elif profile.inferred_type == "identifier":
            result, n_issue = _clean_identifier(series)
            action = f"trimmed whitespace, standardized casing on {n_issue} rows"
        elif canonical == "patient_name":
            result, n_issue = _clean_name(series)
            action = f"normalized name order/casing ('LAST, FIRST' -> 'First Last', Title Case) on {n_issue} rows"
        else:
            result = series.astype(str).str.strip()
            n_issue = int((result != series.astype(str)).sum())
            action = f"trimmed whitespace on {n_issue} rows (no further rule matched, kept as text)"

        cleaned[canonical] = result
        log.append(CleaningLogEntry(column=col, canonical_name=canonical, action=action))

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    n_dupes = before - len(cleaned)
    if n_dupes:
        log.append(CleaningLogEntry(column="(all columns)", canonical_name="(dedup)", action=f"dropped {n_dupes} exact duplicate rows"))

    return cleaned, log


DATE_FMT_NOTE = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%y", "%Y%m%d"]
