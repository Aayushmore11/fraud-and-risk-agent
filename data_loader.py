"""
Loads the negative-list dataset once at app startup.
Swap this file out for a Postgres query later — everything downstream
just expects a pandas DataFrame, so the matcher code in matchers.py
won't need to change.
"""
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "negative_list.xlsx"

_df: pd.DataFrame | None = None


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # PAN: uppercase, strip whitespace
    df["pan_card_number_norm"] = (
        df["pan_card_number"].astype(str).str.strip().str.upper()
    )

    # Aadhaar: keep digits only, as string (avoid float/precision issues)
    df["aadhaar_number_norm"] = (
        df["aadhaar_number"]
        .astype(str)
        .str.replace(r"\D", "", regex=True)
    )

    # Phone: keep last 10 digits only (drops +91 / leading 0 if present)
    df["phone_number_norm"] = (
        df["phone_number"]
        .astype(str)
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    # Name: lowercase + strip for fuzzy/exact comparisons later
    df["full_name_norm"] = df["full_name"].astype(str).str.strip().str.lower()

    return df


def get_data() -> pd.DataFrame:
    global _df
    if _df is None:
        raw = pd.read_excel(DATA_PATH)
        _df = _normalize(raw)
    return _df


def reload_data() -> pd.DataFrame:
    """Force a re-read from disk (useful after the source file changes)."""
    global _df
    _df = None
    return get_data()
