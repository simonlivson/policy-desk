"""Streamlit client. It doesn't load models: FastAPI owns retrieval and inference."""
import os

import httpx
import streamlit as st

API = os.environ.get("POLICY_API", "http://127.0.0.1:8000")
CLIENT = httpx.Client(trust_env=False)
DAMAGE = "My parcel arrived damaged. How soon should I report it, and what proof do I need?"

def error_detail(response: httpx.Response, fallback: str) -> str:
    try:
        body = response.json()
    except ValueError:
        return fallback
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, str) and detail.strip() else fallback


st.set_page_config(page_title="Policy Desk", layout="centered", initial_sidebar_state="collapsed")
st.title("Policy Desk")
st.caption("HARBOR & PINE  |  FICTIONAL SUPPORT WORKSPACE")
st.markdown("Find the right policy. Check the source before acting.")
try:
    health = CLIENT.get(API + "/health", timeout=3).raise_for_status().json()
except httpx.HTTPError:
    st.error("The API is unavailable. Start FastAPI first and check POLICY_API.")
    st.stop()

with st.sidebar:
    st.header("Policy library")
    st.caption("Demo data only. Search mode: " + health["mode"])
    file = st.file_uploader("Add a fictional PDF, DOCX or TXT (2 MiB max)", type=["pdf", "docx", "txt"])
    if st.button("Index document", disabled=file is None):
        try:
            result = CLIENT.post(API + "/upload", files={"file": (file.name, file.getvalue())},
                                timeout=45).raise_for_status().json()
            st.success("Already indexed" if result["duplicate"] else f"Indexed {result['passages']} passages.")
        except httpx.HTTPStatusError as exc:
            st.error(error_detail(exc.response, "Upload failed."))
        except httpx.HTTPError:
            st.error("Could not reach the API.")
    try:
        for doc in CLIENT.get(API + "/documents", timeout=5).raise_for_status().json()["documents"]:
            st.write(f"{doc['name']} · {doc['passages']} passages")
    except httpx.HTTPError:
        st.warning("Could not load the library.")

st.subheader("Search the policy library")
prompt = st.text_area("Ask a question", value=DAMAGE, max_chars=350, height=100)
if st.button("Search & summarize", type="primary"):
    try:
        with st.spinner("Searching policy documents…"):
            st.session_state["answer"] = CLIENT.post(API + "/query", json={"question": prompt, "k": 3},
                                                   timeout=180).raise_for_status().json()
    except httpx.HTTPStatusError as exc:
        st.session_state.pop("answer", None)
        st.error(error_detail(exc.response, "Query failed. Check that your question is 3 to 350 characters and try again."))
    except httpx.HTTPError:
        st.session_state.pop("answer", None)
        st.error("Could not reach the API or it timed out while initializing a model.")
if result := st.session_state.get("answer"):
    if result["abstained"]:
        st.subheader("Not enough evidence")
        st.warning(result["answer"])
    else:
        st.subheader("Answer from the policy library")
        st.text(result["answer"])
        st.subheader("Check the sources")
        for s in result["sources"]:
            location = "Section" if s["document"].lower().endswith(".docx") else "Page"
            with st.expander(f"{s['document']} · {location} {s['page']} · Passage {s['number']}"
                             + (" · used" if s["used"] else ""), expanded=s["used"]):
                st.text(s["text"])
    st.caption(f"{result['retrieval']} / {result['synthesis']} · {result['latency_ms']} ms")
