import io
import zipfile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.app import db, main
from src.app.document_analysis import DocumentAnalysisError, analyze_bug_report_document
from tests.app.test_api import ASGITestClient


def _docx_bytes(text: str) -> bytes:
    xml_text = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t>' + text.replace('&', '&amp;').replace('<', '&lt;')
        .replace('>', '&gt;') + '</w:t></w:r></w:p></w:body></w:document>'
    ).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", xml_text)
    return output.getvalue()


def _pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    page[NameObject("/Resources")] = resources
    stream = DecodedStreamObject()
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_txt_upload_extracts_reviewable_metadata_without_inventing_assignment():
    result = analyze_bug_report_document(
        "report.txt", "text/plain", b"Title: Compiler fails\nProduct: JDT\nComponent: Core\n"
        b"Severity: major\nPriority: P2\nNullPointerException in Java compiler",
        products=["JDT", "Eclipse"], components=["Core", "UI"],
    )

    assert result["extracted_title"] == "Compiler fails"
    assert result["fields"]["product"]["value"] == "JDT"
    assert result["fields"]["product"]["confidence"] == 0.98
    assert result["fields"]["product"]["requires_confirmation"] is False
    assert result["fields"]["component"]["value"] == "Core"
    assert result["fields"]["severity"]["value"] == "major"
    assert result["fields"]["priority"]["value"] == "P2"
    assert "NullPointerException" in result["technical_terms"]
    assert result["technologies"] == ["Java", "JDT"]
    assert result["not_created_from_text"] == ["assignee", "resolved_at", "resolution"]
    assert result["ocr_supported"] is False


def test_docx_upload_extracts_text_and_asks_confirmation_for_unlabelled_component():
    result = analyze_bug_report_document(
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _docx_bytes("Compiler crash\nThe Core compiler fails with IllegalStateException."),
        products=["JDT"], components=["Core", "UI"],
    )

    assert result["extracted_title"] == "Compiler crash"
    assert result["fields"]["component"]["value"] == "Core"
    assert result["fields"]["component"]["confidence"] == 0.72
    assert result["fields"]["component"]["requires_confirmation"] is True


def test_docx_explicit_eclipse_jdt_alias_and_java_stack_trace_are_preserved():
    report = """Title: Builder fails
Product: Eclipse JDT
Component: Core
Severity: Major
Priority: P1
java.lang.IllegalStateException: builder failed
    at org.eclipse.jdt.internal.core.Builder.build(Builder.java:123)
Caused by: java.io.IOException: source unavailable
    at org.eclipse.jdt.internal.core.Source.open(Source.java:45)
\t... 2 more
"""
    result = analyze_bug_report_document(
        "jdt-stack.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _docx_bytes(report),
        products=["JDT"], components=["Core"],
    )

    product = result["fields"]["product"]
    assert product["value"] == "JDT"
    assert product["basis"] == "recognized_product_alias"
    assert product["source"] == "automatically_detected"
    assert product["confidence"] == 0.98
    assert "Eclipse JDT" in product["evidence"]
    assert product["requires_confirmation"] is False
    assert result["fields"]["component"]["value"] == "Core"
    assert result["fields"]["severity"]["value"] == "major"
    assert result["fields"]["priority"]["value"] == "P1"
    assert result["stack_trace_lines"] == [
        "java.lang.IllegalStateException: builder failed",
        "    at org.eclipse.jdt.internal.core.Builder.build(Builder.java:123)",
        "Caused by: java.io.IOException: source unavailable",
        "    at org.eclipse.jdt.internal.core.Source.open(Source.java:45)",
        "\t... 2 more",
    ]
    assert result["stack_trace_metadata"]["confidence"] == 0.94
    assert result["stack_trace_metadata"]["requires_confirmation"] is False


def test_unknown_product_alias_is_not_guessed():
    result = analyze_bug_report_document(
        "report.txt", "text/plain",
        b"Title: Unknown product\nProduct: Eclipse JDT fork\nDetails here",
        products=["JDT"],
    )
    assert result["fields"]["product"]["value"] == "unknown"
    assert result["fields"]["product"]["confidence"] == 0.0
    assert result["fields"]["product"]["requires_confirmation"] is True


def test_pdf_upload_extracts_selectable_text():
    result = analyze_bug_report_document(
        "report.pdf", "application/pdf", _pdf_bytes("Title: PDF rendering fails\nThe report contains Java details."),
        products=["JDT"], components=["Core"],
    )
    assert result["extracted_title"] == "PDF rendering fails"
    assert "Java details" in result["extracted_description"]


@pytest.mark.parametrize(
    "filename,content_type,data,message",
    [
        ("report.exe", "application/octet-stream", b"MZ", "Unsupported file type"),
        ("report.pdf", "text/plain", b"%PDF-1.4", "content type does not match"),
        ("report.pdf", "", b"%PDF-1.4", "content type does not match"),
        ("report.pdf", "application/pdf", b"not a pdf", "does not match valid PDF"),
        ("empty.txt", "text/plain", b"  ", "empty"),
        ("broken.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", b"PKbroken", "corrupted or could not be read"),
        ("bad.txt", "text/plain", b"\xff\xfe", "UTF-8"),
    ],
)
def test_unsupported_empty_and_corrupt_documents_are_rejected(filename, content_type, data, message):
    with pytest.raises(DocumentAnalysisError, match=message):
        analyze_bug_report_document(filename, content_type, data)


def test_oversized_and_path_like_upload_names_are_rejected_or_sanitized():
    with pytest.raises(DocumentAnalysisError, match="5 MB"):
        analyze_bug_report_document("large.txt", "text/plain", b"x" * (5 * 1024 * 1024 + 1))
    result = analyze_bug_report_document("..\\private\\report.txt", "text/plain", b"Title: issue\nDescription")
    assert result["filename"] == "report.txt"


def test_upload_api_requires_auth_and_does_not_persist_document_or_bug(tmp_path, monkeypatch):
    target = tmp_path / "document-upload.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO bugs (product,component,title,description,created_at,status) "
            "VALUES ('eclipse','ui','old','old','2020-01-01T00:00:00Z','RESOLVED')"
        )
    headers = {
        "content-type": "text/plain",
        "x-upload-filename": "report.txt",
    }
    payload = b"Title: API upload issue\nProduct: Eclipse\nComponent: UI\nThe toolbar crashes."
    with ASGITestClient(main.app, authenticated=False) as anonymous:
        denied = anonymous.request("POST", "/api/metadata/analyze-document", payload, headers=headers)
    assert denied.status_code == 401

    with ASGITestClient(main.app) as client:
        with db.connect() as connection:
            before = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        response = client.request("POST", "/api/metadata/analyze-document", payload, headers=headers)
        with db.connect() as connection:
            after = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
    assert response.status_code == 200
    assert response.json()["extracted_title"] == "API upload issue"
    assert response.json()["fields"]["product"]["value"].casefold() == "eclipse"
    assert before == after == 1


@pytest.mark.parametrize("file_type", ["docx", "pdf"])
def test_uploaded_document_general_report_keeps_one_bug_id_through_assignment_and_reload(file_type, tmp_path, monkeypatch):
    target = tmp_path / "uploaded-docx-exclusive-assignment.sqlite"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    password = "TestOnly!Password42"
    password_hash = main._hash_password(password)
    with db.connect(target) as connection:
        connection.execute(
            "INSERT INTO bugs(product,component,title,description,created_at,status) VALUES('eclipse','ui','Seed','Seed','2020-01-01T00:00:00Z','RESOLVED')"
        )
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('docx-dev','DOCX Developer')")
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,1,'test')",
            ("Isolated admin", main.LOGIN_ACCOUNT_EMAIL.strip().casefold(), password_hash),
        )
        developer_user_id = connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,0,'test')",
            ("DOCX Developer", "docx-dev@example.test", password_hash),
        ).lastrowid
        connection.execute(
            "INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)",
            (developer_user_id, "docx-dev", "test", "test"),
        )

    def fake_pipeline(bug, top_k=5, **_kwargs):
        item = {
            "rank": 1, "developer_id": "docx-dev", "name": "DOCX Developer",
            "final_score": 0.9, "confidence": 0.7, "status": "recommended",
            "components": {"expertise": 0.9}, "feature_evidence": {}, "explanations": [],
            "synthetic_historical_activity": {"last_activity_at": None, "days_since_activity": None},
            "recent_activity_history": {},
        }
        return {"bug": bug, "created_at": bug["created_at"], "recommendations": [item], "similar_bugs": []}

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    report = "Title: Uploaded dialog crash\nProduct: Eclipse\nComponent: UI\nSeverity: Major\nPriority: P1\nThe dialog crashes when opened."
    if file_type == "docx":
        filename = "uploaded-report.docx"
        content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        document_bytes = _docx_bytes(report)
    else:
        filename = "uploaded-report.pdf"
        content_type = "application/pdf"
        document_bytes = _pdf_bytes(report)
    upload_headers = {"content-type": content_type, "x-upload-filename": filename}
    with ASGITestClient(main.app) as admin:
        analyzed = admin.request(
            "POST", "/api/metadata/analyze-document?workflow=general",
            document_bytes, headers=upload_headers,
        )
        assert analyzed.status_code == 200, analyzed.text
        metadata = analyzed.json()
        submitted = admin.post("/api/bugs", json={
            "product": metadata["fields"]["product"]["value"],
            "component": metadata["fields"]["component"]["value"],
            "severity": metadata["fields"]["severity"]["value"],
            "priority": metadata["fields"]["priority"]["value"],
            "title": metadata["extracted_title"],
            "description": metadata["extracted_description"],
        })
        assert submitted.status_code == 200, submitted.text
        bug_id = submitted.json()["bug"]["bug_id"]
        saved = admin.get(f"/api/recommendations/{bug_id}").json()
        rec_id = saved["recommendations"][0]["rec_id"]

    developer = ASGITestClient(main.app, authenticated=False)
    logged_in = developer.post("/login", json={"email": "docx-dev@example.test", "password": password})
    assert logged_in.status_code == 200, logged_in.text
    accepted = developer.post("/api/assignments/accept", json={
        "bug_id": bug_id, "developer_ids": ["docx-dev"], "recommendation_ids": [rec_id],
    })
    reloaded = developer.get(f"/api/recommendations/{bug_id}")
    assert accepted.status_code == 200, accepted.text
    assert reloaded.status_code == 200, reloaded.text
    assert reloaded.json()["bug"]["bug_id"] == bug_id
    assert reloaded.json()["bug"]["status"] == "CLOSED"
    assert reloaded.json()["assignment_state"]["assignee_name"] == "DOCX Developer"
    with db.connect(target) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bugs WHERE bug_id=?", (bug_id,)).fetchone()[0] == 1
        assert connection.execute("SELECT status,assignee FROM bugs WHERE bug_id=?", (bug_id,)).fetchone()["assignee"] == "docx-dev"


def test_upload_api_enforces_request_size_limit(tmp_path, monkeypatch):
    target = tmp_path / "document-size.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    with ASGITestClient(main.app) as client:
        response = client.request(
            "POST", "/api/metadata/analyze-document", b"x" * (5 * 1024 * 1024 + 1),
            headers={"content-type": "text/plain", "x-upload-filename": "large.txt"},
        )
    assert response.status_code == 413
    assert "5 MB" in response.json()["detail"]
