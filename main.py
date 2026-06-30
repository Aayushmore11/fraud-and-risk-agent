from fastapi import FastAPI
from schemas import ApplicantInput, ScreeningResult
from data_loader import get_data, reload_data
from matchers import screen_applicant

app = FastAPI(title="Negative List Screening Agent")


@app.get("/health")
def health():
    return {"status": "ok", "rows_loaded": len(get_data())}


@app.post("/screen/negative-list", response_model=ScreeningResult)
def screen_negative_list(applicant: ApplicantInput):
    df = get_data()
    return screen_applicant(df, applicant)


@app.post("/admin/reload-data")
def reload_dataset():
    df = reload_data()
    return {"status": "reloaded", "rows_loaded": len(df)}
