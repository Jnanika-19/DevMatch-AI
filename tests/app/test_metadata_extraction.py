from src.app import db, main
from src.app.metadata_extraction import extract_bug_metadata
from tests.app.test_api import ASGITestClient


def test_explicit_and_unique_known_metadata_is_labeled_as_detected():
    result = extract_bug_metadata(
        "NullPointerException in Eclipse UI",
        "Component: UI\nSeverity: major\nPriority: P2\nCategory: crash",
        products=["Eclipse", "JDT"],
        components=["UI", "Core"],
    )

    assert result["fields"]["product"] == {
        "value": "Eclipse", "source": "automatically_detected", "basis": "unique_known_term",
        "confidence": 0.72, "evidence": "Found the known value 'Eclipse' in report text.",
        "requires_confirmation": True,
    }
    assert result["fields"]["component"]["value"] == "UI"
    assert result["fields"]["component"]["basis"] == "explicit_label"
    assert result["fields"]["severity"]["value"] == "major"
    assert result["fields"]["priority"]["value"] == "P2"
    assert result["fields"]["category"]["value"] == "crash"
    assert "NullPointerException" in result["technical_terms"]


def test_ambiguous_or_unsupported_metadata_stays_unknown():
    result = extract_bug_metadata(
        "Eclipse JDT compiler crashes",
        "The failure is critical, but no severity was explicitly provided.",
        products=["Eclipse", "JDT"],
        components=["Core", "UI"],
    )

    assert result["fields"]["product"]["value"] == "unknown"
    assert result["fields"]["product"]["basis"] == "ambiguous_known_terms"
    assert result["fields"]["component"]["value"] == "unknown"
    assert result["fields"]["severity"]["value"] == "unknown"
    assert result["fields"]["severity"]["basis"] == "no_explicit_label"
    assert result["fields"]["priority"]["value"] == "unknown"


def test_extractor_does_not_fabricate_resolution_assignment_or_time():
    result = extract_bug_metadata("Window freezes", "The UI becomes unresponsive.")

    assert result["fields"]["product"]["value"] == "unknown"
    assert result["fields"]["component"]["value"] == "unknown"
    assert result["not_created_from_text"] == ["assignee", "resolved_at", "resolution"]
    assert result["timestamp"] == {
        "value": "server_generated_on_submission", "source": "automatic"
    }


def test_metadata_preview_uses_saved_project_vocabulary_without_writing(tmp_path, monkeypatch):
    target = tmp_path / "metadata-preview.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO bugs (product,component,title,description,created_at,status) "
            "VALUES ('eclipse','ui','old bug','old description','2025-01-01T00:00:00Z','RESOLVED')"
        )

    with ASGITestClient(main.app) as client:
        with db.connect() as connection:
            before_count = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        response = client.post("/api/metadata/extract", json={
            "title": "Toolbar fails in Eclipse",
            "description": "Component: UI",
        })
        with db.connect() as connection:
            after_count = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]

    assert response.status_code == 200
    assert response.json()["fields"]["product"]["value"] == "eclipse"
    assert response.json()["fields"]["component"]["value"] == "ui"
    assert before_count == after_count == 1
