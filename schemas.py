from pydantic import BaseModel
from typing import Optional, Literal


class ApplicantInput(BaseModel):
    full_name: str
    pan_card_number: str
    aadhaar_number: str
    phone_number: str


class InternalHit(BaseModel):
    negative_category: Optional[str] = None
    negative_reason: Optional[str] = None
    listed_date: Optional[str] = None
    listed_by: Optional[str] = None
    severity: Optional[str] = None
    active_flag: Optional[str] = None
    remarks: Optional[str] = None


class ExternalHit(BaseModel):
    entity_name: Optional[str] = None
    organization_type: Optional[str] = None
    registration_number: Optional[str] = None
    regulatory_action: Optional[str] = None
    action_date: Optional[str] = None
    order_number: Optional[str] = None


class ScreeningResult(BaseModel):
    verdict: Literal["clear", "hit", "needs_review"]
    matched_on: list[str]
    matched_name_on_record: Optional[str] = None
    internal_hit: Optional[InternalHit] = None
    external_hit: Optional[ExternalHit] = None
    risk_score: float
    notes: Optional[str] = None
    reason: Optional[str] = None        # LLM generated
    next_action: Optional[str] = None   # LLM generated