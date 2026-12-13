"""Run the API, uploads, search, recovery and optional models without public services."""
from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from policy_desk.api import create_app
from policy_desk.engine import extract, make_desk

DAMAGE = "My parcel arrived damaged. How soon should I report it, and what proof do I need?"


def pdf_test_document():
    # Minimal text-bearing PDF fixture; no additional test dependencies.
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 11 Tf 70 700 Td (A fictional replacement tracker retains records for 42 calendar days.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "db.sqlite3"
        self.api = TestClient(create_app(self.db, "offline"))

    def ask(self, q):
        response = self.api.post("/query", json={"question": q})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_home_and_openapi(self):
        self.assertIn("Search &amp; summarize", self.api.get("/").text)
        self.assertIn("/query", self.api.get("/openapi.json").json()["paths"])

    def test_seed_health_and_evidence(self):
        self.assertEqual(self.api.get("/health").json()["mode"], "offline")
        self.assertEqual(len(self.api.get("/documents").json()["documents"]), 5)
        answer = self.ask(DAMAGE)
        self.assertFalse(answer["abstained"])
        self.assertEqual(answer["retrieval"], "tfidf")
        self.assertEqual(answer["synthesis"], "extractive")
        for expected in ("7 calendar days", "order number", "packaging", "shipping label"):
            self.assertIn(expected, answer["answer"])
        self.assertTrue(any(s["document"] == "support.txt" and s["page"] == 1 and s["used"]
                            for s in answer["sources"]))

    def test_no_evidence(self):
        answer = self.ask("Do you offer a student discount?")
        self.assertTrue(answer["abstained"])
        self.assertEqual(answer["sources"], [])

    def test_upload_is_searchable_and_persists(self):
        filename = "tracker.txt"
        data = b"The violet beacon tracker export is retained for 42 calendar days."
        route = lambda: self.api.post("/upload", files={"file": (filename, data)})
        self.assertEqual(route().status_code, 201)
        self.assertTrue(route().json()["duplicate"])
        self.assertIn("42 calendar days", self.ask("How long is the violet beacon tracker export retained?")["answer"])
        restarted = make_desk(self.db, seed=True)
        self.assertIn("42 calendar days", restarted.query("How long is the violet beacon tracker export retained?")["answer"])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM documents WHERE name='tracker.txt'").fetchone()[0], 1)

    def test_database_file_is_released_after_read_and_write(self):
        self.assertEqual(self.api.post("/upload", files={"file": ("release.txt", b"Fictional fixture document.")}).status_code, 201)
        self.assertEqual(self.api.get("/documents").status_code, 200)
        released = self.db.with_suffix(".moved")
        self.db.rename(released)
        released.rename(self.db)

    def test_pdf_upload_and_source(self):
        data = pdf_test_document()
        self.assertIn("42 calendar days", extract("tracker.pdf", data)[0][1])
        response = self.api.post("/upload", files={"file": ("tracker.pdf", data)})
        self.assertEqual(response.status_code, 201, response.text)
        answer = self.ask("How long does the fictional replacement tracker retain records?")
        self.assertIn("42 calendar days", answer["answer"])
        self.assertEqual(answer["sources"][0]["document"], "tracker.pdf")
        self.assertEqual(answer["sources"][0]["page"], 1)

    def test_reject_invalid_inputs(self):
        self.assertEqual(self.api.post("/upload", files={"file": ("x.csv", b"contents")}).status_code, 400)
        self.assertEqual(self.api.post("/upload", files={"file": ("x.pdf", b"broken")}).status_code, 400)
        self.assertEqual(self.api.post("/upload", files={"file": ("x.txt", b" ")}).status_code, 400)
        self.assertEqual(self.api.post("/query", json={"question":"x", "k":8}).status_code, 422)
        self.assertEqual(self.api.post("/query", json={"question":"    "}).status_code, 422)

    @unittest.skipUnless(os.environ.get("POLICY_TEST_ML") == "1", "set POLICY_TEST_ML=1 with downloaded assets")
    def test_real_embedding_generation_and_abstention(self):
        from policy_desk.cpu_models import embed
        import numpy as np
        vec = embed(["first test", "second test"])
        self.assertEqual(vec.shape, (2, 384))
        self.assertTrue(np.allclose(np.linalg.norm(vec, axis=1), 1, atol=.001))
        api = TestClient(create_app(self.db, "ml"))
        response = api.post("/query", json={"question": DAMAGE})
        self.assertEqual(response.status_code, 200, response.text)
        answer = response.json()
        self.assertEqual(answer["retrieval"], "faiss")
        self.assertIn(answer["synthesis"], {"flan-t5+verbatim", "extractive-after-flan"})
        self.assertNotIn("generation_draft", answer)
        self.assertFalse(answer["abstained"])
        self.assertTrue(answer["answer"])
        self.assertIn("7", answer["answer"])
        self.assertEqual(answer["sources"][0]["document"], "support.txt")
        self.assertTrue(api.post("/query", json={"question": "Do you offer a student discount?"}).json()["abstained"])
