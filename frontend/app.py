import os
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Phishing URL Triage Assistant",
    page_icon="🛡️",
    layout="wide",
)

# Sidebar: Backend health check & config
with st.sidebar:
    st.header("⚙️ System Status")
    api_base = st.text_input("Backend API URL", value=API_BASE)
    if st.button("Check Backend Health", use_container_width=True):
        try:
            r = requests.get(f"{api_base}/health", timeout=5)
            if r.status_code == 200:
                st.success("FastAPI backend is online ✅")
            else:
                st.warning(f"Unexpected status: {r.status_code}")
        except requests.RequestException as e:
            st.error(f"Cannot reach backend: {e}")

    st.divider()
    st.markdown(
        """
        **Components**
        - **ML Model:** Tuned XGBoost (`/predict`)
        - **RAG:** Haystack + Gemini (`/ask`)
        - **Agent:** Multi-tool Triage (`/agent`)
        """
    )

st.title("🛡️ Phishing URL Triage Assistant")
st.caption("Banking Security Operations — ML Detection, Regulatory RAG & AI Agent")

tab_url, tab_rag, tab_agent = st.tabs(
    ["🔍 URL Checker (/predict)", "📚 Guideline Q&A (/ask)", "🤖 AI Triage Agent (/agent)"]
)

# ------------------------------------------------------------------
# Tab 1: URL Checker (/predict)
# ------------------------------------------------------------------
with tab_url:
    st.subheader("Analyze a Suspicious URL")
    url_input = st.text_input(
        "Enter full URL (http:// or https://)",
        value="http://secure-maybank2u-login.verify-account.xyz/update.php?id=88231",
    )

    if st.button("Analyze URL", type="primary"):
        if not url_input.strip():
            st.warning("Please enter a URL.")
        else:
            with st.spinner("Extracting features and running XGBoost model..."):
                try:
                    resp = requests.post(
                        f"{api_base}/predict",
                        json={"url": url_input.strip()},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        prob = data["phishing_probability"]
                        pred = data["prediction"].upper()
                        risk = data["risk_level"]

                        c1, c2, c3 = st.columns(3)
                        c1.metric("Prediction", pred)
                        c2.metric("Phishing Probability", f"{prob * 100:.2f}%")
                        c3.metric("Risk Level", risk)

                        st.progress(min(max(prob, 0.0), 1.0))

                        if risk == "HIGH":
                            st.error("🚨 HIGH RISK — Block URL immediately and escalate to SOC.")
                        elif risk == "MEDIUM":
                            st.warning("⚠️ MEDIUM RISK — Treat as suspicious and verify before allowing.")
                        elif risk == "LOW":
                            st.info("ℹ️ LOW RISK — Minor suspicious signals detected.")
                        else:
                            st.success("✅ SAFE — URL appears benign.")
                    else:
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except requests.RequestException as e:
                    st.error(f"Request failed: {e}")

# ------------------------------------------------------------------
# Tab 2: Guideline Q&A (/ask)
# ------------------------------------------------------------------
with tab_rag:
    st.subheader("Ask Cybersecurity & Compliance Guidelines")
    st.caption("Grounded on NIST SP 800-61r3, CISA Phishing Guidance, and BNM RMiT.")
    question = st.text_area(
        "Your question",
        value="What should a bank do when a phishing incident is detected?",
        height=100,
    )

    if st.button("Ask Guidelines", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.status("Searching knowledge base and generating cited answer...", expanded=True) as status:
                try:
                    resp = requests.post(
                        f"{api_base}/ask",
                        json={"question": question.strip()},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        status.update(label="Answer ready", state="complete", expanded=False)
                        st.markdown("### Answer")
                        st.markdown(data["answer"])

                        st.markdown("### Cited Sources")
                        if data["sources"]:
                            for src in data["sources"]:
                                st.code(src, language=None)
                        else:
                            st.write("No sources returned.")
                    else:
                        status.update(label="Request failed", state="error")
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except requests.RequestException as e:
                    status.update(label="Connection error", state="error")
                    st.error(f"Request failed: {e}")

# ------------------------------------------------------------------
# Tab 3: AI Triage Agent (/agent)
# ------------------------------------------------------------------
with tab_agent:
    st.subheader("Multi-Tool AI Triage Agent")
    st.caption(
        "Automatically classifies any URL you include and retrieves cited remediation steps."
    )
    prompt = st.text_area(
        "Ask the Triage Agent",
        value=(
            "Check if http://secure-maybank2u-login.verify-account.xyz/update.php?id=88231 "
            "is phishing, and tell me what our bank should do immediately if a user clicked it."
        ),
        height=110,
    )

    if st.button("Run Agent Triage", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a prompt.")
        else:
            with st.status("Agent is analyzing URL and consulting guidelines...", expanded=True) as status:
                try:
                    resp = requests.post(
                        f"{api_base}/agent",
                        json={"prompt": prompt.strip()},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        status.update(label="Triage complete", state="complete", expanded=False)
                        st.markdown(data["response"])
                    else:
                        status.update(label="Agent failed", state="error")
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except requests.RequestException as e:
                    status.update(label="Connection error", state="error")
                    st.error(f"Request failed: {e}")