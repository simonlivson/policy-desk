"""FastAPI transport. The local browser demo and Streamlit use the same JSON API."""
from pathlib import Path
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .engine import MAX_BYTES, ROOT, make_desk


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=350)
    k: int = Field(default=3, ge=1, le=5)


def create_app(db_path: str | Path, mode: str, seed: bool = True) -> FastAPI:
    desk = make_desk(db_path, mode, seed)
    app = FastAPI(title="Policy Desk", version="0.1.0", description="Fictional, source-first support policy search.")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (ROOT / "policy_desk" / "index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"ok": True, "mode": desk.mode}

    @app.get("/documents")
    def list_documents():
        return {"documents": desk.store.documents()}

    @app.post("/upload", status_code=201)
    def upload(file: UploadFile = File(...)):
        try:
            return desk.store.ingest(file.filename or "", file.file.read(MAX_BYTES + 1))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/query")
    def query(payload: Question):
        question = payload.question.strip()
        if len(question) < 3:
            raise HTTPException(422, "Enter at least three non-whitespace characters.")
        try:
            result = desk.query(question, payload.k)
            # Raw drafts are evaluation data; the public API only returns the
            # evidence-checked result, not any rejected model text.
            result.pop("generation_draft", None)
            return result
        except (ImportError, OSError) as exc:
            raise HTTPException(503, "ML dependencies or model files unavailable. Check server setup.") from exc

    return app


def app_factory() -> FastAPI:
    return create_app(os.environ.get("POLICY_DB") or ROOT / "state" / "policy.sqlite3",
                      os.environ.get("POLICY_DESK_MODE", "offline"))
