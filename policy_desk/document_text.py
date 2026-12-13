"""Bounded DOCX text extraction and conservative PDF margin cleanup."""
from collections import Counter
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

_MAX_INPUT_BYTES = 2 * 1024 * 1024
_MAX_MEMBERS = 256
_MAX_MEMBER_BYTES = 8 * 1024 * 1024
_MAX_TOTAL_BYTES = 24 * 1024 * 1024
_MAX_SECTIONS = 25


def _check_docx_package(data: bytes) -> None:
    if len(data) > _MAX_INPUT_BYTES:
        raise ValueError("DOCX upload is larger than 2 MiB.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if not members or len(members) > _MAX_MEMBERS:
                raise ValueError("DOCX package has too many entries or is empty.")
            names = set()
            expanded = 0
            for member in members:
                name = member.filename
                path = PurePosixPath(name)
                key = name.casefold()
                if (not name or path.is_absolute() or ".." in path.parts
                        or "\\" in name or ":" in name or key in names
                        or member.flag_bits & 1
                        or member.compress_type not in {ZIP_STORED, ZIP_DEFLATED}):
                    raise ValueError("DOCX package contains an unsupported entry.")
                names.add(key)
                expanded += member.file_size
                if member.file_size > _MAX_MEMBER_BYTES or expanded > _MAX_TOTAL_BYTES:
                    raise ValueError("DOCX package expands beyond the supported size.")
            if not {"[content_types].xml", "word/document.xml"} <= names:
                raise ValueError("DOCX package is missing required Word parts.")
            # python-docx does not need DTDs, including when reading relationships.
            # Treat UTF-16/32 marker bytes the same as ASCII without decoding XML.
            for member in members:
                if member.filename.casefold().endswith((".xml", ".rels")):
                    raw = archive.read(member).replace(b"\0", b"").lower()
                    if b"<!doctype" in raw or b"<!entity" in raw:
                        raise ValueError("DOCX package contains an unsupported XML declaration.")
    except (BadZipFile, OSError, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Could not read this DOCX package.") from exc


def parse_docx(data: bytes) -> list[str]:
    """Extract main-body paragraphs and tables; section numbers are not Word page numbers."""
    _check_docx_package(data)
    from docx import Document
    from docx.oxml.ns import qn

    try:
        doc = Document(BytesIO(data))
        paragraphs = doc.element.body.xpath("./w:p|./w:tbl//w:p")
        p_tag, t_tag, tab_tag = (qn("w:" + name) for name in ("p", "t", "tab"))
        br_tag, cr_tag, rendered_tag = (
            qn("w:" + name) for name in ("br", "cr", "lastRenderedPageBreak")
        )
        sections: list[str] = []
        pieces: list[str] = []

        def finish_section() -> None:
            text = "".join(pieces).strip()
            pieces.clear()
            if text:
                sections.append(text)
                if len(sections) > _MAX_SECTIONS:
                    raise ValueError("DOCX has more than 25 logical text sections.")

        for paragraph in paragraphs:
            before = paragraph.find("./" + qn("w:pPr") + "/" + qn("w:pageBreakBefore"))
            if before is not None and before.get(qn("w:val"), "true") not in {"0", "false", "off"}:
                finish_section()
            for element in paragraph.iter():
                if element is paragraph:
                    continue
                nearest_paragraph = next(element.iterancestors(tag=p_tag), None)
                if nearest_paragraph is not paragraph:
                    continue
                if element.tag == t_tag:
                    pieces.append(element.text or "")
                elif element.tag == tab_tag:
                    pieces.append("\t")
                elif element.tag == rendered_tag or (
                    element.tag == br_tag and element.get(qn("w:type")) == "page"
                ):
                    finish_section()
                elif element.tag in {br_tag, cr_tag}:
                    pieces.append("\n")
            pieces.append("\n")
        finish_section()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not extract text from this DOCX.") from exc
    if not sections:
        raise ValueError("No machine-readable text found in this DOCX.")
    return sections


def _margin_key(line: str) -> str:
    key = " ".join(line.split()).casefold()
    if len(key) > 120 or (key.endswith((".", "!", "?")) and len(key.split()) > 3):
        return ""
    # Treat simple, explicit page counters as one repeated footer.
    return re.sub(r"^page \d+(?:(?:\s+of\s+|/)\d+)?$", "page <number>", key)


def remove_pdf_margins(pages: list[str]) -> list[str]:
    """Remove recurrent edge lines from multi-page PDFs, retaining interior occurrences."""
    candidates = []
    lines_by_page = [page.splitlines() for page in pages]
    for lines in lines_by_page:
        nonblank = [idx for idx, line in enumerate(lines) if line.strip()]
        if len(nonblank) < 3:
            candidates.append(None)
            continue
        first, last = nonblank[0], nonblank[-1]
        top, bottom = _margin_key(lines[first]), _margin_key(lines[last])
        candidates.append((first, last, top, bottom))
    eligible = [entry for entry in candidates if entry is not None]
    if len(eligible) < 2:
        return list(pages)
    threshold = max(2, (2 * len(eligible) + 2) // 3)
    counts = [Counter(entry[i] for entry in eligible) for i in (2, 3)]

    out = []
    for original, lines, edges in zip(pages, lines_by_page, candidates):
        if edges is None:
            out.append(original)
            continue
        first, last, top, bottom = edges
        if top and top == bottom:
            # Do not strip both occurrences of an ambiguous edge label.
            out.append(original)
            continue
        remove = {idx for idx, key, count in zip((first, last), (top, bottom), counts)
                  if key and count[key] >= threshold}
        out.append("\n".join(line for idx, line in enumerate(lines) if idx not in remove)
                   if remove else original)
    return out