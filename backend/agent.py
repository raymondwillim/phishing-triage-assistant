import joblib
import pandas as pd
from xgboost import XGBClassifier
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import Tool
from haystack_integrations.components.generators.google_genai import (
    GoogleGenAIChatGenerator,
)

from features import extract_features
from rag import ask_rag

# Load ML model once
_model = XGBClassifier()
_model.load_model("phishing_model.json")
_feature_columns = joblib.load("feature_columns.pkl")


def _risk_level(prob: float) -> str:
    if prob >= 0.8:
        return "HIGH"
    if prob >= 0.5:
        return "MEDIUM"
    if prob >= 0.2:
        return "LOW"
    return "SAFE"


def check_url_phishing(url: str) -> dict:
    """Classify a URL as phishing or benign using the tuned XGBoost model."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return {"error": "URL must start with http:// or https://"}

    feats = pd.DataFrame([extract_features(url)])[_feature_columns]
    prob = float(_model.predict_proba(feats)[0, 1])
    return {
        "url": url,
        "phishing_probability": round(prob, 4),
        "prediction": "phishing" if prob >= 0.5 else "benign",
        "risk_level": _risk_level(prob),
    }


def search_security_guidelines(question: str) -> dict:
    """Search NIST SP 800-61r3, CISA Phishing Guidance, and BNM RMiT via RAG."""
    return ask_rag(question)


url_tool = Tool(
    name="check_url_phishing",
    description=(
        "Check whether a given URL (starting with http:// or https://) is phishing or benign. "
        "Returns phishing_probability, prediction, and risk_level."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The full URL to analyze."}
        },
        "required": ["url"],
    },
    function=check_url_phishing,
)

rag_tool = Tool(
    name="search_security_guidelines",
    description=(
        "Search banking cybersecurity guidelines (NIST SP 800-61r3, CISA Phishing Guidance, "
        "and BNM RMiT) for incident response, remediation, MFA, or regulatory compliance."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The cybersecurity or incident-response question to answer.",
            }
        },
        "required": ["question"],
    },
    function=search_security_guidelines,
)

agent = Agent(
    chat_generator=GoogleGenAIChatGenerator(model="gemini-3.5-flash-lite"),
    tools=[url_tool, rag_tool],
    system_prompt=(
        "You are an AI Phishing URL Triage Assistant for a banking security operations team. "
        "Whenever the user provides a URL, call check_url_phishing first. "
        "Whenever the user asks about incident response, remediation, MFA, or regulations "
        "(or when a URL is flagged as phishing/high risk), call search_security_guidelines "
        "and include the cited source filenames in square brackets."
    ),
    max_agent_steps=5,
)


def run_agent(prompt: str) -> dict:
    """Run the triage agent on a user prompt and return the final response."""
    result = agent.run(messages=[ChatMessage.from_user(prompt)])
    last_message = result["last_message"]
    return {
        "prompt": prompt,
        "response": last_message.text,
    }


if __name__ == "__main__":
    sample_prompt = (
        "Check if http://secure-maybank2u-login.verify-account.xyz/update.php?id=88231 "
        "is phishing, and tell me what our bank should do immediately if a user clicked it."
    )
    print(f"Prompt: {sample_prompt}\n")
    out = run_agent(sample_prompt)
    print("Agent Response:\n", out["response"])