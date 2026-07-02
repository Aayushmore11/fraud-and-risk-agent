"""
LLM narration layer — Qwen2.5-72B via Hugging Face Inference API.

IMPORTANT: This module only receives an already-computed ScreeningResult.
It never accesses raw applicant data, never makes a risk decision,
and never overrides what Python already determined. It only explains
and recommends next action based on structured input.
"""
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from schemas import ScreeningResult

load_dotenv()

client = InferenceClient(token=os.getenv("HF_TOKEN"))
MODEL = "Qwen/Qwen2.5-72B-Instruct"


def _build_prompt(result: ScreeningResult) -> str:
    lines = []

    lines.append(f"Verdict: {result.verdict.upper()}")
    lines.append(f"Risk Score: {result.risk_score} / 100")
    lines.append(f"Matched On: {', '.join(result.matched_on) if result.matched_on else 'None'}")
    lines.append(f"Name on Record: {result.matched_name_on_record or 'Unknown'}")

    if result.internal_hit:
        h = result.internal_hit
        lines.append("\n--- Internal Blacklist Flag ---")
        lines.append(f"Category: {h.negative_category}")
        lines.append(f"Reason: {h.negative_reason}")
        lines.append(f"Severity: {h.severity}")
        lines.append(f"Status: {h.active_flag}")
        lines.append(f"Listed By: {h.listed_by}")
        lines.append(f"Listed Date: {h.listed_date}")
        lines.append(f"Remarks: {h.remarks}")

    if result.external_hit:
        h = result.external_hit
        lines.append("\n--- External / Regulatory Flag ---")
        lines.append(f"Entity: {h.entity_name}")
        lines.append(f"Organization Type: {h.organization_type}")
        lines.append(f"Regulatory Action: {h.regulatory_action}")
        lines.append(f"Action Date: {h.action_date}")
        lines.append(f"Order Number: {h.order_number}")

    if result.notes:
        lines.append(f"\nAdditional Notes: {result.notes}")

    structured_data = "\n".join(lines)

    prompt = f"""You are a fraud risk analyst assistant at an Indian NBFC (Non-Banking Financial Company).
A negative list screening system has already completed its checks on a loan applicant.
Your job is to write a clear, professional brief for the loan officer reviewing this case.

Use ONLY the information provided below. Do NOT invent any facts, scores, or details not present here.

--- SCREENING RESULT ---
{structured_data}
--- END OF RESULT ---

Write your response in exactly two sections:

REASON:
Explain clearly why this applicant was flagged or cleared. Cover what was found,
which lists they appeared on, how serious the flags are, and what the risk score means.
Be specific — mention actual categories, actions, severity levels from the data above.
Keep it to 4-5 sentences.

NEXT ACTION:
Based strictly on the screening result above, state what the loan officer should do next.
Be direct and specific — for example: reject the application, escalate to legal team,
proceed with caution, or send for manual review. Give a brief reason for the recommended action.
Keep it to 2-3 sentences.

Write in plain professional English. No bullet points. No extra sections."""

    return prompt


def explain_screening_result(result: ScreeningResult) -> dict:
    """
    Calls Qwen2.5-72B via HF Inference API with the structured screening result.
    Returns a dict with 'reason' and 'next_action' keys.
    """
    # Skip LLM call for clean applicants with no flags
    if result.verdict == "clear" and not result.notes:
        return {
            "reason": (
                f"Applicant {result.matched_name_on_record or 'provided'} was screened "
                f"against both the internal blacklist and RBI regulatory databases. "
                f"No negative flags, active blacklist entries, or regulatory actions were found. "
                f"Risk score is 0.0."
            ),
            "next_action": (
                "The applicant is clear to proceed. No further screening action is required "
                "at this stage. Continue with the standard loan appraisal process."
            ),
        }

    prompt = _build_prompt(result)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a fraud risk analyst assistant. You write precise, "
                    "professional screening briefs for loan officers at an Indian NBFC. "
                    "You never invent facts. You only describe what is given to you."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=500,
    )

    raw = response.choices[0].message.content.strip()

    # Parse the two sections out of the LLM response
    reason = ""
    next_action = ""

    if "REASON:" in raw and "NEXT ACTION:" in raw:
        parts = raw.split("NEXT ACTION:")
        reason = parts[0].replace("REASON:", "").strip()
        next_action = parts[1].strip()
    else:
        reason = raw
        next_action = "Please review the full screening result and determine next steps manually."

    return {
        "reason": reason,
        "next_action": next_action,
    }