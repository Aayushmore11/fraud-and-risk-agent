from contextlib import asynccontextmanager
from fastapi import FastAPI
from schemas import ApplicantInput, ScreeningResult
from data_loader import get_internal_data, get_rbi_data, reload_data
from matchers import screen_applicant
from llm.explain import explain_screening_result


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_internal_data()
    get_rbi_data()
    yield


app = FastAPI(title="Negative List Screening Agent", lifespan=lifespan)


@app.get("/")
def home():
    return {
        "message": "Negative List Screening Agent API is running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "internal_rows": len(get_internal_data()),
        "rbi_rows": len(get_rbi_data()),
    }


@app.post("/screen/negative-list", response_model=ScreeningResult)
def screen_negative_list(applicant: ApplicantInput):
    # Step 1 — Python makes the decision
    result = screen_applicant(get_internal_data(), get_rbi_data(), applicant)

    # Step 2 — LLM narrates the decision
    explanation = explain_screening_result(result)
    result.reason = explanation["reason"]
    result.next_action = explanation["next_action"]

    return result


@app.post("/admin/reload-data")
def reload_dataset():
    reload_data()
    return {
        "status": "reloaded",
        "internal_rows": len(get_internal_data()),
        "rbi_rows": len(get_rbi_data()),
    }