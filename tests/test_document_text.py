"""Synthetic parsing and PDF margin regression tests."""
from io import BytesIO
import importlib.util
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

from policy_desk.document_text import parse_docx, remove_pdf_margins


class PdfMarginTests(unittest.TestCase):
    def test_repeated_edges_are_removed_but_the_interior_is_kept(self):
        pages = [
            "Policy Library\r\nReport damage within 7 days.\r\nPolicy Library\r\nPage 1 of 3",
            "policy  library\nKeep the damaged packaging.\nPage 2 of 3",
            "Policy Library\nUpload the photos first.\nPage 3 of 3",
        ]
        self.assertEqual(remove_pdf_margins(pages), [
            "Report damage within 7 days.\nPolicy Library",
            "Keep the damaged packaging.",
            "Upload the photos first.",
        ])

    def test_single_page_and_very_short_pages_never_lost(self):
        for pages in [["Heading\nActual text\nFooter"],
                      ["Heading\nNotice", "Heading\nNotice", ""]]:
            self.assertEqual(remove_pdf_margins(pages), pages)

    def test_two_page_headers_only(self):
        self.assertEqual(remove_pdf_margins(
            ["Heading\nOne\nFooter one", "Heading\nTwo\nFooter two"]),
            ["One\nFooter one", "Two\nFooter two"])

    def test_repeated_sentence_is_not_a_margin(self):
        pages = [
            "Return the order within ten days.\nOther rules\nEnd A",
            "Return the order within ten days.\nDifferent rules\nEnd B",
        ]
        self.assertEqual(remove_pdf_margins(pages), pages)


class DocxLimitsTests(unittest.TestCase):
    def test_invalid_zip(self):
        with self.assertRaisesRegex(ValueError, "Could not read this DOCX"):
            parse_docx(b"not a Word package")

    def create_zip(self, entries):
        data = BytesIO()
        with ZipFile(data, mode="w", compression=ZIP_DEFLATED) as file:
            for name, content in entries:
                file.writestr(name, content)
        return data.getvalue()

    def test_rejects_decompressed_size_before_parsing(self):
        data = self.create_zip([
            ("[Content_Types].xml", b"<types/>"),
            ("word/document.xml", b"x" * (8 * 1024 * 1024 + 1)),
        ])
        with self.assertRaisesRegex(ValueError, "expands"):
            parse_docx(data)

    def test_rejects_dtd_before_parsing(self):
        data = self.create_zip([
            ("[Content_Types].xml", b"<types/>"),
            ("word/document.xml", "<!DOCTYPE malicious><doc/>".encode("utf-16")),
        ])
        with self.assertRaisesRegex(ValueError, "unsupported XML"):
            parse_docx(data)

    def test_rejects_path_traversal_before_parsing(self):
        data = self.create_zip([("../secret.xml", b"<doc/>")])
        with self.assertRaisesRegex(ValueError, "unsupported entry"):
            parse_docx(data)


@unittest.skipUnless(importlib.util.find_spec("docx"), "python-docx is not installed")
class DocxExtractionTests(unittest.TestCase):
    @staticmethod
    def to_bytes(doc):
        data = BytesIO()
        doc.save(data)
        return data.getvalue()

    def test_paragraphs_tables_and_explicit_breaks(self):
        from docx import Document
        from docx.enum.text import WD_BREAK

        doc = Document()
        p = doc.add_paragraph("Damaged parcel")
        p.add_run().add_break(WD_BREAK.PAGE)
        p.add_run("Report damage within 7 days.")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Order number"
        table.cell(0, 1).text = "Required"
        self.assertEqual(parse_docx(self.to_bytes(doc)), [
            "Damaged parcel", "Report damage within 7 days.\nOrder number\nRequired"
        ])

    def test_normal_paragraphs_have_one_logical_section(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("First policy.")
        doc.add_paragraph("Second policy.")
        self.assertEqual(parse_docx(self.to_bytes(doc)), ["First policy.\nSecond policy."])

    def test_empty_docx_rejected(self):
        from docx import Document
        with self.assertRaisesRegex(ValueError, "No machine-readable text"):
            parse_docx(self.to_bytes(Document()))

class UploadPipelineTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from fastapi.testclient import TestClient
        from policy_desk.api import create_app

        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.api = TestClient(create_app(Path(scratch.name) / "uploads.sqlite", "offline", seed=False))

    @unittest.skipUnless(importlib.util.find_spec("docx"), "python-docx is not installed")
    def test_docx_upload_returns_a_source_section(self):
        from docx import Document
        from docx.enum.text import WD_BREAK

        doc = Document()
        p = doc.add_paragraph("Lodging Policy")
        p.add_run().add_break(WD_BREAK.PAGE)
        p.add_run("Saffron kit exchange approvals are retained for 42 calendar days.")
        raw = BytesIO()
        doc.save(raw)
        uploaded = self.api.post("/upload", files={"file": ("fictional.docx", raw.getvalue())})
        self.assertEqual(uploaded.status_code, 201, uploaded.text)
        result = self.api.post("/query", json={
            "question": "How long are saffron kit exchange approvals retained?"
        })
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertIn("42 calendar days", payload["answer"])
        self.assertTrue(any(s["document"] == "fictional.docx" and s["page"] == 2
                            and s["used"] for s in payload["sources"]), payload)

    def test_bounded_malformed_docx_returns_bad_request(self):
        response = self.api.post("/upload", files={"file": ("malformed.docx", b"not a ZIP")})
        self.assertEqual(response.status_code, 400, response.text)

    def test_pdf_upload_drops_margins_before_search(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        font_ref = writer._add_object(font)
        for i, body in enumerate([
            "The fictional saffron kit tracker retains records for 42 calendar days.",
            "Reset the green beacon dashboard before opening a separate account.",
        ], 1):
            page = writer.add_blank_page(612, 792)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
            stream = DecodedStreamObject()
            stream.set_data((
                f"BT /F1 11 Tf 60 730 Td (Repeated Administrative Header) Tj "
                f"0 -80 Td ({body}) Tj 0 -550 Td (Page {i} of 2) Tj ET"
            ).encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
        raw = BytesIO()
        writer.write(raw)
        response = self.api.post("/upload", files={"file": ("fixture.pdf", raw.getvalue())})
        self.assertEqual(response.status_code, 201, response.text)
        result = self.api.post("/query", json={
            "question": "How long does the fictional saffron kit tracker retain records?"
        })
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertIn("42 calendar days", payload["answer"])
        self.assertTrue(any(s["document"] == "fixture.pdf" and s["page"] == 1
                            and s["used"] for s in payload["sources"]), payload)
        for source in payload["sources"]:
            self.assertNotIn("Repeated Administrative Header", source["text"])
            self.assertNotIn("Page 1 of 2", source["text"])
