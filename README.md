# AI Customer Support Triage System

An AI-powered backend that classifies incoming customer support queries, suggests response templates, and automatically routes high-priority issues to human agents.

## Features
- **Query classification** into 4 categories: billing, refund, technical, general
- **Confidence scoring** via TF-IDF + Logistic Regression
- **Auto-escalation** for urgent queries or low-confidence predictions
- **REST API** built with FastAPI — easy to plug into Intercom, Freshdesk, or Zendesk
- **Documented** for non-technical team members to update response templates

## Tech Stack
- Python 3.10+
- FastAPI + Uvicorn
- Scikit-learn (TF-IDF, Logistic Regression)
- Pydantic v2

## Setup

```bash
pip install fastapi uvicorn scikit-learn pydantic
uvicorn app:app --reload
```

## API Usage

**POST /triage**
```json
{
  "query": "I was charged twice and need an urgent refund",
  "customer_id": "cust_001"
}
```

**Response:**
```json
{
  "category": "refund",
  "confidence": 0.87,
  "suggested_response": "I completely understand your concern...",
  "escalate": true,
  "priority": "HIGH"
}
```

**GET /health** — Returns `{"status": "ok"}`

## How to Add Response Templates
Open `classifier.py` and edit the `RESPONSE_TEMPLATES` dictionary. No coding knowledge needed for this step.

## Project Structure
```
ai-support-triage/
├── app.py           # FastAPI routes
├── classifier.py    # ML model + response templates
├── requirements.txt
└── README.md
```
