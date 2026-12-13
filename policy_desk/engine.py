"""Search pipeline. SQLite is authoritative; the search index can be rebuilt."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import os
import re
import sqlite3
from threading import RLock
from time import perf_counter

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
ABSTAIN = "I couldn’t find enough evidence in the uploaded policy documents. Check with a human before acting."
SUPPORTED = {"pdf", "txt"}
MAX_BYTES = 2 * 1024 * 1024
MAX_PAGES = 25
MAX_WORDS = 120
OVERLAP = 25


@dataclass(frozen=True)
class Passage:
    id: str
    document: str
    page: int
    number: int
    text: str


def chunk_page(text: str) -> list[str]:
    # Keep all words, with enough overlap to recover sentences at boundaries.
    words = text.split()
    if not words:
        return []
    chunks = []
    for start in range(0, len(words), MAX_WORDS - OVERLAP):
        chunks.append(" ".join(words[start:start + MAX_WORDS]))
        if start + MAX_WORDS >= len(words):
            break
    return chunks


def extract(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Normalize whitespace, preserve source page, and reject unsupported scans."""
    from io import BytesIO
    if len(data) > MAX_BYTES:
        raise ValueError("Upload is larger than 2 MiB.")
    suffix = filename.rsplit(".", 1)[-1].lower()
    if suffix not in SUPPORTED:
        raise ValueError("Use a text-based PDF or a UTF-8 TXT file.")
    try:
        if suffix == "pdf":
            doc = PdfReader(BytesIO(data))
            if doc.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported.")
            if len(doc.pages) > MAX_PAGES:
                raise ValueError("PDF has more than 25 pages.")
            pages = [p.extract_text() or "" for p in doc.pages]
        else:
            # Form feeds let fixture authors express page boundaries in plain text.
            pages = data.decode("utf-8-sig").split("\f")
            if len(pages) > MAX_PAGES:
                raise ValueError("Document has more than 25 sections.")
    except (UnicodeError, OSError) as exc:
        raise ValueError("Could not extract text from this file.") from exc
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("Could not read this PDF.") from exc
    out = [(i, chunk) for i, page in enumerate(pages, 1) for chunk in chunk_page(page)]
    if not out:
        raise ValueError("No machine-readable text found. Scanned PDFs need OCR first.")
    if len(out) > 500:
        raise ValueError("Document produced more than 500 passages.")
    return out


class Store:
    def __init__(self, filename: str | Path):
        self.filename = Path(filename)
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, hash TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS passages (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
                    page INTEGER NOT NULL, number INTEGER NOT NULL, text TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        # A SQLite transaction context does not close the connection itself.
        # Commit or roll back first, then close deterministically on all platforms.
        with closing(sqlite3.connect(self.filename, timeout=10)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def ingest(self, filename: str, data: bytes) -> dict:
        # Do not use a supplied filename as a filesystem path.
        name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()[:160]
        if not name:
            raise ValueError("A filename is required.")
        chunks = extract(name, data)
        digest = hashlib.sha256(data).hexdigest()
        document_id = digest[:16]
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM documents WHERE hash=?", (digest,)).fetchone():
                return {"id": document_id, "duplicate": True, "passages": 0}
            if db.execute("SELECT count(*) FROM documents").fetchone()[0] >= 50:
                raise ValueError("This demo is limited to 50 documents.")
            db.execute("INSERT INTO documents VALUES (?,?,?)", (document_id, name, digest))
            count: Counter[int] = Counter()
            for page, passage in chunks:
                count[page] += 1
                i = count[page]
                db.execute("INSERT INTO passages VALUES (?,?,?,?,?)",
                           (f"{document_id}:{page}:{i}", document_id, page, i, passage))
        return {"id": document_id, "duplicate": False, "passages": len(chunks)}

    def passages(self) -> list[Passage]:
        with self.connect() as db:
            return [Passage(*row) for row in db.execute("""
                SELECT p.id,d.name,p.page,p.number,p.text FROM passages p
                JOIN documents d ON p.document_id=d.id ORDER BY d.name,d.id,p.page,p.number
            """)]

    def documents(self) -> list[dict]:
        with self.connect() as db:
            return [dict(zip(("id", "name", "passages"), row)) for row in db.execute("""
                SELECT d.id,d.name,count(p.id) FROM documents d
                JOIN passages p ON p.document_id=d.id GROUP BY d.id ORDER BY d.name
            """)]


def sentences(text: str) -> list[str]:
    safe = re.sub(r"\b[ap]\.m\.", lambda m: m.group(0).replace(".", "․"), text)
    return [line.replace("․", ".").strip() for line in re.split(r"(?<=[.!?])\s+", safe)]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Desk:
    """Offline baseline is explicit. Neural mode never substitutes silently."""
    def __init__(self, store: Store, mode: str = "offline"):
        if mode not in {"offline", "ml"}:
            raise ValueError("POLICY_DESK_MODE must be offline or ml.")
        self.store = store
        self.mode = mode
        self.lock = RLock()
        self.passages: list[Passage] = []
        self.signature: tuple[str, ...] | None = None
        self.embedder = self.summarizer = self.faiss = None
        self.tokenizer = self.generation_model = None

    def _load_embedding_model(self):
        if self.embedder is None:
            import faiss
            from . import cpu_models
            from .download_models import FILES
            model_dir = Path(os.environ.get("POLICY_DESK_MODELS") or ROOT / "models")
            if any(not (model_dir / folder / Path(remote).name).is_file()
                   for folder, _, _, remote, _ in FILES):
                raise FileNotFoundError("Run python -m policy_desk.download_models first.")
            self.embedder, self.faiss = cpu_models, faiss

    def _encoder(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(self.embedder.embed(texts), dtype=np.float32)

    def _ensure_index(self):
        passages = self.store.passages()
        signature = tuple(p.id for p in passages)
        if self.signature == signature:
            return
        if passages:
            # Character grams capture minor spelling variation in the lexical baseline.
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            matrix = vectorizer.fit_transform([p.text for p in passages])
            if self.mode == "ml":
                self._load_embedding_model()
                vectors = self._encoder([p.text for p in passages])
                index = self.faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                self.index = index
            self.vectorizer, self.matrix = vectorizer, matrix
        self.passages, self.signature = passages, signature

    def rank(self, question: str, k: int, retriever: str | None = None) -> list[tuple[Passage, float]]:
        with self.lock:
            self._ensure_index()
            if not self.passages:
                return []
            approach = retriever or ("faiss" if self.mode == "ml" else "tfidf")
            top = min(k, len(self.passages))
            if approach == "faiss":
                scores, indices = self.index.search(self._encoder([question]), top)
                return [(self.passages[i], float(s)) for i, s in zip(indices[0], scores[0])]
            if approach != "tfidf":
                raise ValueError("Unknown retriever.")
            v = self.vectorizer.transform([question])
            scores = (self.matrix @ v.T).toarray().ravel()
            return [(self.passages[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:top]]

    @staticmethod
    def evidence_overlap(question: str, passages: list[Passage]) -> float:
        common = {"the","a","an","and","or","at","by","to","of","i","my","myself","in","on","is","are",
                  "do","how","what","can","want","need","for","me","we","it","if","did","about","you",
                  "please","when","which","much","does","this","have","get","be","with","should","could",
                  "would","they","them","there","must","he","she","will","am","so","may","any","within"}
        ignore = common | {"tell", "us", "our", "help", "policy", "according"}
        q = {w.rstrip("s") for w in words(question) if w not in ignore}
        evidence = {w.rstrip("s") for p in passages for w in words(p.text)}
        return len(q & evidence) / max(1, len(q))

    @staticmethod
    def extractive(question: str, passages: list[Passage]) -> str:
        q = {w.rstrip("s") for w in words(question) if len(w) >= 4 and w not in {"what","should","would","please","when"}}
        lines: list[tuple[float, int, int, str]] = []
        seen = set()
        for rank, passage in enumerate(passages):
            for number, sentence in enumerate(sentences(passage.text)):
                sentence = sentence.strip()
                if sentence in seen or len(words(sentence)) < 5:
                    continue
                seen.add(sentence)
                token = {w.rstrip("s") for w in words(sentence)}
                overlap = len(q & token)
                if overlap or (rank == 0 and number == 0):
                    lines.append((overlap + 1.05 / (rank + 1), rank, number, sentence))
        best = sorted(lines, key=lambda row: (-row[0], row[1], row[2]))[:2]
        return " ".join(row[3] for row in sorted(best, key=lambda row: (row[1], row[2])))

    def generation_input(self, question: str, passages: list[Passage]) -> str:
        context = "\n".join(p.text for p in passages[:2])
        return f"question: {question} context: {context}"

    @staticmethod
    def exact_evidence(draft: str, passages: list[Passage]) -> str:
        # Deliberately conservative: only publish complete sentences that are present
        # verbatim in the selected evidence. This is not a relevance or entailment proof.
        approved = {tuple(words(line)): line for p in passages for line in sentences(p.text)
                    if len(words(line)) >= 5}
        same = []
        for line in sentences(draft):
            key = tuple(words(line))
            if key not in approved and ":" in line:
                key = tuple(words(line.split(":", 1)[1]))
            if key in approved and approved[key] not in same:
                same.append(approved[key])
        return " ".join(same)

    def generate(self, question: str, passages: list[Passage]) -> str:
        from .cpu_models import generate
        with self.lock:
            return generate(self.generation_input(question, passages), max_new_tokens=56)

    def query(self, question: str, k: int = 3, retriever: str | None = None) -> dict:
        start = perf_counter()
        matches = self.rank(question, k, retriever)
        backend = retriever or ("faiss" if self.mode == "ml" else "tfidf")
        # Fixed demo thresholds; not a probability or a security boundary.
        floor = 0.31 if backend == "faiss" else 0.12
        evidence = [p for p, s in matches if s >= max(floor, matches[0][1] * (.83 if backend == "faiss" else .64))][:2] if matches else []
        abstained = not evidence or self.evidence_overlap(question, evidence) < .45
        draft = None
        if abstained:
            response, synthesis = ABSTAIN, "none"
        elif self.mode == "ml":
            draft = self.generate(question, evidence)
            response = self.exact_evidence(draft, evidence)
            synthesis = "flan-t5+verbatim"
            if not response:
                response = self.extractive(question, evidence)
                synthesis = "extractive-after-flan"
            if not response:
                response, synthesis, abstained = ABSTAIN, "none", True
        else:
            response, synthesis = self.extractive(question, evidence), "extractive"
            if not response:
                response, synthesis, abstained = ABSTAIN, "none", True
        support = {p.id for p in evidence} if not abstained else set()
        return {"answer": response, "abstained": bool(abstained), "retrieval": backend,
                "synthesis": synthesis, "generation_draft": draft, "latency_ms": round((perf_counter() - start) * 1000, 2),
                "sources": [] if abstained else [
                    {**asdict(p), "score": round(s, 5), "used": p.id in support} for p,s in matches
                ]}


def make_desk(db_path: str | Path, mode: str = "offline", seed: bool = True) -> Desk:
    store = Store(db_path)
    if seed:
        for path in sorted((ROOT / "corpus").glob("*.txt")):
            store.ingest(path.name, path.read_bytes())
    return Desk(store, mode)
