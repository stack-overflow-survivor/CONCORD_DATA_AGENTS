"""
Orchestrates the two-agent pipeline:

    legacy CSV (undocumented, garbled, inconsistent)
        |
        v
    Agent 1: schema_agent.scan_schema()     -- infers canonical names, types, issues
        |
        v
    Agent 2: cleaning_agent.clean_dataframe() -- generates + executes cleaning per column
        |
        v
    quality_metrics.score_raw() / score_cleaned()  -- before/after data-quality dashboard
"""

from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from agents.schema_agent import scan_schema, ColumnProfile
from agents.cleaning_agent import clean_dataframe, CleaningLogEntry
from quality_metrics import score_raw, score_cleaned, ColumnQuality


@dataclass
class PipelineOutput:
    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    profiles: list[ColumnProfile]
    cleaning_log: list[CleaningLogEntry]
    raw_quality: list[ColumnQuality]
    cleaned_quality: list[ColumnQuality]


def run(csv_path: str) -> PipelineOutput:
    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    profiles = scan_schema(raw_df)
    cleaned_df, log = clean_dataframe(raw_df, profiles)
    raw_quality = score_raw(raw_df, profiles)
    cleaned_quality = score_cleaned(cleaned_df)
    return PipelineOutput(
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        profiles=profiles,
        cleaning_log=log,
        raw_quality=raw_quality,
        cleaned_quality=cleaned_quality,
    )
