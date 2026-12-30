import os
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pymongo import MongoClient
import joblib
import pandas as pd
from xgboost import XGBClassifier
from features import extract_features
from rag import ask_rag
from agent import run_agent

app = FastAPI(
    title="Phishing URL Triage API",
    description="Predicts whether a URL is phishing using a tuned XGBoost model, with RAG cybersecurity guidance, an AI Triage Agent, and MongoDB logging.",
    version="1.3",
)

model = XGBClassifier()
model.load_model("phishing_model.json")
feature_columns = joblib.load("feature_columns.pkl")

# MongoDB connection
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
db = mongo_client["phishing_triage"]
logs_collection = db["triage_logs"]


def log_event(event_type: str, data: dict) -> None:
    """Safely store an event document in MongoDB without crashing the API if DB is down."""
    try:
        doc = {
            "type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **data,
        }
        logs_collection.insert_one(doc)
    except Exception as e:
        print(f"[MongoDB Warning] Failed to log {event_type}: {e}")


class PredictRequest(BaseModel):
    url: str = Field(..., examples=["http://secure-maybank2u-login.verify-account.xyz/update.php?id=88231"])


class PredictResponse(BaseModel):
    url: str
    phishing_probability: float
    prediction: str
    risk_level: str


class AskRequest(BaseModel):
    question: str = Field(..., examples=["What should a bank do when a phishing incident is detected?"])


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


class AgentRequest(BaseModel):
    prompt: str = Field(
        ...,
        examples=[
            "Check if http://secure-maybank2u-login.verify-account.xyz/update.php?id=88231 is phishing, and tell me what our bank should do immediately if a user clicked it."
        ],
    )


class AgentResponse(BaseModel):
    prompt: str
    response: str


def risk_level(prob: float) -> str:
    if prob >= 0.8:
        return "HIGH"
    if prob >= 0.5:
        return "MEDIUM"
    if prob >= 0.2:
        return "LOW"
    return "SAFE"


@app.get("/health")
def health():
    mongo_ok = True
    try:
        mongo_client.admin.command("ping")
    except Exception:
        mongo_ok = False
    return {"status": "ok", "mongodb": "connected" if mongo_ok else "unreachable"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    url = req.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    feats = pd.DataFrame([extract_features(url)])[feature_columns]
    prob = float(model.predict_proba(feats)[0, 1])

    result = PredictResponse(
        url=url,
        phishing_probability=round(prob, 4),
        prediction="phishing" if prob >= 0.5 else "benign",
        risk_level=risk_level(prob),
    )
    log_event("predict", result.model_dump())
    return result


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        res = ask_rag(question)
        result = AskResponse(**res)
        log_event("ask", result.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent", response_model=AgentResponse)
def agent_triage(req: AgentRequest):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    try:
        res = run_agent(prompt)
        result = AgentResponse(**res)
        log_event("agent", result.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
def get_history(limit: int = 20):
    """Return the most recent triage logs stored in MongoDB."""
    try:
        docs = list(
            logs_collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
        )
        return {"count": len(docs), "history": docs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MongoDB error: {e}")