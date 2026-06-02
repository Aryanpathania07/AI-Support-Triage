from fastapi import FastAPI
from pydantic import BaseModel
from classifier import classify_query, get_suggested_response, is_high_priority

app = FastAPI(title="AI Support Triage API", version="1.0")


class QueryRequest(BaseModel):
    query: str
    customer_id: str = "anonymous"


class TriageResponse(BaseModel):
    category: str
    confidence: float
    suggested_response: str
    escalate: bool
    priority: str


@app.post("/triage", response_model=TriageResponse)
def triage_query(request: QueryRequest):
    category, confidence = classify_query(request.query)
    suggested = get_suggested_response(category)
    escalate = is_high_priority(request.query, confidence)
    return TriageResponse(
        category=category,
        confidence=round(confidence, 3),
        suggested_response=suggested,
        escalate=escalate,
        priority="HIGH" if escalate else "NORMAL"
    )


@app.get("/health")
def health():
    return {"status": "ok"}
