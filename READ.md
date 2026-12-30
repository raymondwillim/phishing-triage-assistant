# Phishing URL Triage Assistant (SWE402)

A containerized banking security operations assistant combining a tuned XGBoost phishing URL detector, a Haystack + Gemini regulatory RAG pipeline (grounded on NIST SP 800-61r3, CISA Phishing Guidance, and BNM RMIT), and a multi-tool AI triage agent with MongoDB persistence.

## Docker Hub Images

* **Backend (FastAPI + XGBoost + RAG/Agent):** `https://hub.docker.com/r/rayrrw123/phishing-backend`
* **Frontend (Streamlit):** `https://hub.docker.com/r/rayrrw123/phishing-frontend`
* **Database:** Official `mongo` image

## Prerequisites

* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
* A valid Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

## Quick Start

1. **Create your `.env` file**  
   Copy `.env.example` to `.env` in the project root folder (next to `docker-compose.yml`) and replace the placeholder with your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key_here