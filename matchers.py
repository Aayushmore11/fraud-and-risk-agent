

"""
Pure deterministic logic: identity matching, hit classification, risk scoring.
No LLM calls anywhere in this file — that's intentional. This file is the
part of the system that has to be auditable and unit-testable on its own.
"""
import pandas as pd
from schemas import InternalHit, ExternalHit, ScreeningResult

SEVERITY_SCORES = {
    "Critical": 90,
    "High": 70,
    "Medium": 45,
}

REGULATORY_ACTION_SCORES = {
    "cancellation of certificate of registration": 95,
    "prosecution initiated": 92,
    "wilful defaulter tagged": 90,
    "directions issued under section 35a": 88,
    "account freezed by rbi order": 85,
    "business restrictions imposed": 80,
    "prompt corrective action triggered": 75,
    "penalty imposed under rbi act": 65,
    "rbi audit finding - non-compliant": 55,
    "show cause notice issued": 45,
}
INACTIVE_DAMPENER = 0.4   # inactive internal flags count, but much less

# Base score to assign when an external (RBI) hit is present and no
# finer-grained scoring is available. Chosen to reflect generally
# serious regulatory actions reported in the external dataset.
EXTERNAL_BASE_SCORE = 75


def _norm_pan(pan: str) -> str:
    return pan.strip().upper()


def _norm_aadhaar(aadhaar: str) -> str:
    return "".join(ch for ch in aadhaar if ch.isdigit())


def _norm_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return digits[-10:]


def find_matches(internal_df: pd.DataFrame, rbi_df: pd.DataFrame, applicant) -> dict[str, pd.DataFrame]:
    """Run PAN, Aadhaar, and phone lookups across both DataFrames independently."""
    pan = _norm_pan(applicant.pan_card_number)
    aadhaar = _norm_aadhaar(applicant.aadhaar_number)
    phone = _norm_phone(applicant.phone_number)

    def search(df):
        return {
            "pan":     df[df["pan_card_number_norm"] == pan],
            "aadhaar": df[df["aadhaar_number_norm"] == aadhaar],
            "phone":   df[df["phone_number_norm"] == phone],
        }

    internal_matches = search(internal_df)
    rbi_matches      = search(rbi_df)

    # Merge results per field across both sources
    return {
        field: pd.concat([internal_matches[field], rbi_matches[field]]).drop_duplicates()
        for field in ["pan", "aadhaar", "phone"]
    }


def _row_to_internal_hit(row: pd.Series) -> InternalHit | None:
    if str(row.get("negative_flag")) != "Yes":
        return None
    return InternalHit(
        negative_category=row.get("negative_category"),
        negative_reason=row.get("negative_reason"),
        listed_date=str(row.get("listed_date")) if pd.notna(row.get("listed_date")) else None,
        listed_by=row.get("listed_by"),
        severity=row.get("severity"),
        active_flag=row.get("active_flag"),
        remarks=row.get("remarks"),
    )


def _row_to_external_hit(row: pd.Series) -> ExternalHit | None:
    if pd.isna(row.get("organization_type")):
        return None
    return ExternalHit(
        entity_name=row.get("entity_name"),
        organization_type=row.get("organization_type"),
        registration_number=str(row.get("registration_number")) if pd.notna(row.get("registration_number")) else None,
        regulatory_action=row.get("regulatory_action"),
        action_date=str(row.get("action_date")) if pd.notna(row.get("action_date")) else None,
        order_number=str(row.get("order_number")) if pd.notna(row.get("order_number")) else None,
    )


def compute_risk_score(internal_hit: InternalHit | None, external_hit: ExternalHit | None) -> float:
    score = 0.0

    if internal_hit:
        base = SEVERITY_SCORES.get(internal_hit.severity, 30)
        if internal_hit.active_flag == "Inactive":
            base *= INACTIVE_DAMPENER
        score = max(score, base)

    if external_hit:
        score = max(score, EXTERNAL_BASE_SCORE)

    return round(score, 1)


def _first_match(df: pd.DataFrame, applicant) -> pd.Series | None:
    """Return the first matching row from a DataFrame, or None."""
    pan     = _norm_pan(applicant.pan_card_number)
    aadhaar = _norm_aadhaar(applicant.aadhaar_number)
    phone   = _norm_phone(applicant.phone_number)
    for col, val in [("pan_card_number_norm", pan),
                     ("aadhaar_number_norm", aadhaar),
                     ("phone_number_norm", phone)]:
        hits = df[df[col] == val]
        if not hits.empty:
            return hits.iloc[0]
    return None


def screen_applicant(internal_df: pd.DataFrame, rbi_df: pd.DataFrame, applicant) -> ScreeningResult:
    pan     = _norm_pan(applicant.pan_card_number)
    aadhaar = _norm_aadhaar(applicant.aadhaar_number)
    phone   = _norm_phone(applicant.phone_number)

    # Check which fields matched in each source independently
    def matched_fields(df):
        fields = []
        if not df[df["pan_card_number_norm"] == pan].empty:     fields.append("pan")
        if not df[df["aadhaar_number_norm"] == aadhaar].empty:  fields.append("aadhaar")
        if not df[df["phone_number_norm"] == phone].empty:      fields.append("phone")
        return fields

    internal_fields = matched_fields(internal_df)
    rbi_fields      = matched_fields(rbi_df)
    matched_on      = list(set(internal_fields + rbi_fields))

    if not matched_on:
        return ScreeningResult(
            verdict="clear",
            matched_on=[],
            risk_score=0.0,
            notes="No PAN, Aadhaar, or phone match found in negative list dataset.",
        )

    # Name conflict check — use whichever source matched
    internal_row = _first_match(internal_df, applicant) if internal_fields else None
    rbi_row      = _first_match(rbi_df, applicant) if rbi_fields else None
    reference_row = internal_row if internal_row is not None else rbi_row

    applicant_name_norm = applicant.full_name.strip().lower()
    names_on_record = set()
    if internal_row is not None: names_on_record.add(internal_row["full_name_norm"])
    if rbi_row is not None:      names_on_record.add(rbi_row["full_name_norm"])

    if applicant_name_norm not in names_on_record or len(names_on_record) > 1:
        return ScreeningResult(
            verdict="needs_review",
            matched_on=matched_on,
            matched_name_on_record=", ".join(names_on_record),
            risk_score=0.0,
            notes=(
                "Identity field(s) matched but name on record conflicts with "
                "applicant-provided name, or multiple distinct identities were "
                "matched. Flagged for manual review rather than auto hit/clear."
            ),
        )

    # Classify hits from the correct source each time
    internal_hit = _row_to_internal_hit(internal_row) if internal_row is not None else None
    external_hit = _row_to_external_hit(rbi_row) if rbi_row is not None else None

    if internal_hit is None and external_hit is None:
        return ScreeningResult(
            verdict="clear",
            matched_on=matched_on,
            matched_name_on_record=reference_row.get("full_name"),
            risk_score=0.0,
            notes="Identity matched existing records but no active negative flag found.",
        )

    risk_score = compute_risk_score(internal_hit, external_hit)
    return ScreeningResult(
        verdict="hit",
        matched_on=matched_on,
        matched_name_on_record=reference_row.get("full_name"),
        internal_hit=internal_hit,
        external_hit=external_hit,
        risk_score=risk_score,
    )