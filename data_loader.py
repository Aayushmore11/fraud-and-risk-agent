"""
Loads internal and external blacklist datasets separately at app startup.
Both are normalized and cached as DataFrames.
Swap read_excel calls for Postgres queries later — matchers.py won't need to change.
"""
import pandas as pd
from pathlib import Path

INTERNAL_PATH = Path(__file__).parent / "data" / "negative_list_internal.xlsx"
RBI_PATH      = Path(__file__).parent / "data" / "negative_list_rbi(updated).xlsx"

_internal_df: pd.DataFrame | None = None
_rbi_df: pd.DataFrame | None = None


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pan_card_number_norm"] = (
        df["pan_card_number"].astype(str).str.strip().str.upper()
    )
    df["aadhaar_number_norm"] = (
        df["aadhaar_number"]
        .astype(str)
        .str.replace(r"\D", "", regex=True)
    )
    df["phone_number_norm"] = (
        df["phone_number"]
        .astype(str)
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )
    df["full_name_norm"] = df["full_name"].astype(str).str.strip().str.lower()
    return df


def get_internal_data() -> pd.DataFrame:
    global _internal_df
    if _internal_df is None:
        _internal_df = _normalize(pd.read_excel(INTERNAL_PATH))
    return _internal_df


def get_rbi_data() -> pd.DataFrame:
    global _rbi_df
    if _rbi_df is None:
        _rbi_df = _normalize(pd.read_excel(RBI_PATH))
    return _rbi_df


def reload_data():
    """Force re-read of both files from disk."""
    global _internal_df, _rbi_df
    _internal_df = None
    _rbi_df = None
    get_internal_data()
    get_rbi_data()