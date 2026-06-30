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
EXTERNAL_BASE_SCORE = 85  # external regulatory hits are always treated as serious
INACTIVE_DAMPENER = 0.4   # inactive internal flags count, but much less


def _norm_pan(pan: str) -> str:
    return pan.strip().upper()


def _norm_aadhaar(aadhaar: str) -> str:
    return "".join(ch for ch in aadhaar if ch.isdigit())


def _norm_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return digits[-10:]


def find_matches(df: pd.DataFrame, applicant) -> dict[str, pd.DataFrame]:
    """Run PAN, Aadhaar, and phone lookups independently. Returns a dict of
    field_name -> matching rows (may be empty DataFrames)."""
    pan = _norm_pan(applicant.pan_card_number)
    aadhaar = _norm_aadhaar(applicant.aadhaar_number)
    phone = _norm_phone(applicant.phone_number)

    return {
        "pan": df[df["pan_card_number_norm"] == pan],
        "aadhaar": df[df["aadhaar_number_norm"] == aadhaar],
        "phone": df[df["phone_number_norm"] == phone],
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


def screen_applicant(df: pd.DataFrame, applicant) -> ScreeningResult:
    matches = find_matches(df, applicant)
    matched_on = [field for field, rows in matches.items() if not rows.empty]

    if not matched_on:
        return ScreeningResult(
            verdict="clear",
            matched_on=[],
            risk_score=0.0,
            notes="No PAN, Aadhaar, or phone match found in negative list dataset.",
        )

    # Collect all unique rows matched across PAN/Aadhaar/phone
    all_matched_rows = pd.concat([matches[f] for f in matched_on]).drop_duplicates()

    # --- Conflict / uncertainty detection (feeds Step 7 LLM review later) ---
    # e.g. PAN matched but the applicant's name doesn't resemble the name on record,
    # or more than one distinct identity was matched across different fields/rows.
    applicant_name_norm = applicant.full_name.strip().lower()
    distinct_names = set(all_matched_rows["full_name_norm"].unique())
    name_mismatch = applicant_name_norm not in distinct_names
    multiple_identities = len(distinct_names) > 1

    if name_mismatch or multiple_identities:
        return ScreeningResult(
            verdict="needs_review",
            matched_on=matched_on,
            matched_name_on_record=", ".join(distinct_names),
            risk_score=0.0,
            notes=(
                "Identity field(s) matched but name on record conflicts with "
                "applicant-provided name, or multiple distinct identities were "
                "matched. Flagged for manual review rather than auto hit/clear."
            ),
        )

    # Single consistent identity matched — classify it
    row = all_matched_rows.iloc[0]
    internal_hit = _row_to_internal_hit(row)
    external_hit = _row_to_external_hit(row)

    if internal_hit is None and external_hit is None:
        return ScreeningResult(
            verdict="clear",
            matched_on=matched_on,
            matched_name_on_record=row.get("full_name"),
            risk_score=0.0,
            notes="Identity matched an existing record, but it carries no active negative flag.",
        )

    risk_score = compute_risk_score(internal_hit, external_hit)
    return ScreeningResult(
        verdict="hit",
        matched_on=matched_on,
        matched_name_on_record=row.get("full_name"),
        internal_hit=internal_hit,
        external_hit=external_hit,
        risk_score=risk_score,
    )
