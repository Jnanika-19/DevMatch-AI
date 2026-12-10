"""Safe, in-memory extraction of text from supported bug report documents."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath, PureWindowsPath
from xml.etree import ElementTree

from pypdf import PdfReader

from src.app.metadata_extraction import extract_bug_metadata

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_EXTRACTED_CHARS = 20_000
MAX_DOCX_EXPANDED_BYTES = 20 * 1024 * 1024
MAX_DOCUMENT_PAGES = 50
_MIME_BY_EXTENSION = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}
_TITLE_LABEL = re.compile(r"^\s*(?:bug\s+)?(?:title|summary)\s*[:=]\s*(.*?)\s*$", re.IGNORECASE)
_SECTION_LABEL = re.compile(
    r"^\s*(?:description|steps\s+to\s+reproduce|actual\s+result|expected\s+result)\s*[:=]\s*.*$",
    re.IGNORECASE,
)
_METADATA_LINE = re.compile(r"^\s*(?:product|component|severity|priority|category)\s*[:=]")
_JAVA_STACK_FRAME = re.compile(
    r"^\s*(?:at\s+[\w$]+(?:\.[\w$]+)*\([^\r\n()]*\.java:\d+\)|"
    r"\.\.\.\s+\d+\s+more)\s*$"
)
_JAVA_EXCEPTION_LINE = re.compile(
    r"^\s*(?:(?:Caused by|Suppressed):\s+)?"
    r"(?:[\w$]+\.)*[\w$]*(?:Exception|Error|Throwable)(?::.*)?\s*$"
)


class DocumentAnalysisError(ValueError):
    """A safe client-facing document validation or extraction failure."""


def _safe_filename(value: str) -> str:
    name = PureWindowsPath(value.replace("/", "\\")).name
    name = PurePosixPath(name).name
    name = "".join(char for char in name if char.isprintable() and char not in "\r\n\x00")
    if not name or len(name) > 255:
        raise DocumentAnalysisError("Choose a valid document filename under 256 characters.")
    return name


def _extract_pdf(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise DocumentAnalysisError("The file extension does not match valid PDF content.")
    try:
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise DocumentAnalysisError("Password-protected PDFs are not supported.")
        if not reader.pages or len(reader.pages) > MAX_DOCUMENT_PAGES:
            raise DocumentAnalysisError(f"PDFs must contain between 1 and {MAX_DOCUMENT_PAGES} pages.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentAnalysisError:
        raise
    except Exception as error:
        raise DocumentAnalysisError("The PDF is corrupted or could not be read.") from error
    if not text.strip():
        raise DocumentAnalysisError("This PDF has no selectable text. Image-only reports are not supported because OCR is not enabled.")
    return text


def _extract_docx(data: bytes) -> str:
    if not data.startswith(b"PK"):
        raise DocumentAnalysisError("The file extension does not match a valid DOCX document.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise DocumentAnalysisError("The DOCX file is missing its document content.")
            if len(names) > 1000 or sum(item.file_size for item in archive.infolist()) > MAX_DOCX_EXPANDED_BYTES:
                raise DocumentAnalysisError("The DOCX contains too much expanded content to process safely.")
            xml_bytes = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml_bytes)
    except DocumentAnalysisError:
        raise
    except (OSError, zipfile.BadZipFile, KeyError, ElementTree.ParseError) as error:
        raise DocumentAnalysisError("The DOCX is corrupted or could not be read.") from error

    paragraphs: list[str] = []
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for paragraph in root.iter(f"{namespace}p"):
        pieces: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{namespace}t" and node.text:
                pieces.append(node.text)
            elif node.tag == f"{namespace}tab":
                pieces.append("\t")
            elif node.tag == f"{namespace}br":
                pieces.append("\n")
        paragraphs.append("".join(pieces))
    return "\n".join(paragraphs)


def _split_title_and_description(text: str) -> tuple[str, str, dict]:
    lines = [line.strip() for line in text.replace("\x00", "").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        raise DocumentAnalysisError("The document is empty or contains no readable text.")

    title_index = None
    title = ""
    title_source = "first_report_line"
    title_confidence = 0.68
    title_evidence = "Used the first non-empty report line as the title; review it before submission."
    for index, line in enumerate(lines[:30]):
        match = _TITLE_LABEL.match(line)
        if match and match.group(1).strip():
            title_index, title = index, match.group(1).strip()
            title_source = "explicit_title_label"
            title_confidence = 0.98
            title_evidence = f"Extracted from the document's explicit title label: {line}"
            break
    if not title:
        title_index = next(
            (index for index, line in enumerate(lines[:30])
             if not _METADATA_LINE.match(line) and not _SECTION_LABEL.match(line)),
            0,
        )
        title = lines[title_index]
    title = " ".join(title.split())[:500].strip()
    if len(title) < 3:
        raise DocumentAnalysisError("A bug title could not be extracted. Add a clear title line to the document and retry.")

    description_lines = [line for index, line in enumerate(lines) if index != title_index]
    description = "\n".join(description_lines).strip()
    if not description:
        description = text.strip()
    return title, description[:MAX_EXTRACTED_CHARS], {
        "value": title,
        "source": "automatically_detected",
        "basis": title_source,
        "confidence": title_confidence,
        "evidence": title_evidence,
        "requires_confirmation": title_confidence < 0.9,
    }


def analyze_bug_report_document(
    filename: str,
    declared_content_type: str,
    data: bytes,
    *,
    products=(),
    components=(),
) -> dict:
    """Validate and analyze a document entirely in memory; no uploaded file is saved."""
    safe_name = _safe_filename(filename)
    extension = PureWindowsPath(safe_name).suffix.casefold()
    expected_type = _MIME_BY_EXTENSION.get(extension)
    if expected_type is None:
        raise DocumentAnalysisError("Unsupported file type. Upload a PDF, DOCX, or TXT report.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentAnalysisError("The document exceeds the 5 MB upload limit.")
    if not data or not data.strip():
        raise DocumentAnalysisError("The uploaded document is empty.")

    actual_type = declared_content_type.split(";", 1)[0].strip().casefold()
    allowed_types = {expected_type}
    if extension == ".docx":
        allowed_types.add("application/zip")
    if not actual_type or actual_type not in allowed_types:
        raise DocumentAnalysisError("The declared content type does not match the filename extension.")

    if extension == ".pdf":
        extracted_text = _extract_pdf(data)
    elif extension == ".docx":
        extracted_text = _extract_docx(data)
    else:
        if b"\x00" in data:
            raise DocumentAnalysisError("The TXT file contains binary data and is not readable as text.")
        try:
            extracted_text = data.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as error:
            raise DocumentAnalysisError("TXT files must use UTF-8 text encoding.") from error

    extracted_text = extracted_text.strip()
    if not extracted_text:
        raise DocumentAnalysisError("The document is empty or contains no readable text.")
    if len(extracted_text) > MAX_EXTRACTED_CHARS:
        extracted_text = extracted_text[:MAX_EXTRACTED_CHARS]
    title, description, title_metadata = _split_title_and_description(extracted_text)
    metadata = extract_bug_metadata(title, description, products=products, components=components)
    error_messages = [
        line.strip() for line in extracted_text.splitlines()
        if re.search(r"\b(?:exception|error|failed|failure|fatal)\b", line, re.IGNORECASE)
    ][:20]
    stack_trace_lines = [
        line.rstrip() for line in extracted_text.splitlines()
        if (_JAVA_STACK_FRAME.match(line) or _JAVA_EXCEPTION_LINE.match(line)
            or re.match(r"^\s*File\s+['\"].+['\"],\s+line\s+\d+", line))
    ][:100]
    technology_names = (
        "Java", "JDT", "Python", "JavaScript", "TypeScript", "C++", "C#", "C", "Go", "Rust",
        "Kotlin", "Swift", "Ruby", "PHP", "SQL", "React", "FastAPI", "Spring", "Maven", "Gradle",
    )
    technologies = [
        name for name in technology_names
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", extracted_text, re.IGNORECASE)
    ]
    def observation(values: list[str], name: str, confidence: float) -> dict:
        return {
            "value": values,
            "source": "automatically_detected" if values else "not_available",
            "basis": "document_text_pattern" if values else "no_pattern_found",
            "confidence": confidence if values else 0.0,
            "evidence": f"Detected {len(values)} {name} in the document text." if values else f"No {name} were detected.",
            "requires_confirmation": False,
        }
    return {
        "filename": safe_name,
        "content_type": expected_type,
        "extracted_title": title,
        "title_metadata": title_metadata,
        "extracted_description": description,
        "description_metadata": {
            "value": description,
            "source": "automatically_detected",
            "basis": "remaining_document_text",
            "confidence": 0.92,
            "evidence": "Extracted from the document text after the title line.",
            "requires_confirmation": False,
        },
        "fields": metadata["fields"],
        "technical_terms": metadata["technical_terms"],
        "technical_terms_metadata": observation(metadata["technical_terms"], "technical keywords", 0.86),
        "error_messages": error_messages,
        "error_messages_metadata": observation(error_messages, "error message lines", 0.92),
        "stack_trace_lines": stack_trace_lines,
        "stack_trace_metadata": observation(stack_trace_lines, "stack trace lines", 0.94),
        "technologies": technologies,
        "technologies_metadata": observation(technologies, "technology mentions", 0.9),
        "timestamp": metadata["timestamp"],
        "not_created_from_text": metadata["not_created_from_text"],
        "options": metadata["options"],
        "document_character_count": len(extracted_text),
        "ocr_supported": False,
    }
