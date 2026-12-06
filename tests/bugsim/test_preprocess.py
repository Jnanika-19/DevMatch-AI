from src.bugsim.preprocess import preprocess_records


def test_preprocess_missing_fields_html_exact_duplicates_and_history():
    first = {"ID": 10, "Product": "Platform", "Component": "UI",
             "Summary": "<b>Crash</b> &amp; freeze", "Description": "<p>Bad&nbsp; state</p>",
             "Creation time": "2020-01-01T00:00:00Z", "Status": "NEW"}
    changed = {**first, "Status": "RESOLVED", "Last change time": "2020-01-02T00:00:00Z",
               "Resolution": "FIXED", "Assigned to": "dev@example.org"}
    frame, report = preprocess_records([first, first, changed])
    assert len(frame) == 2
    assert report["exact_duplicates_removed"] == 1
    assert report["history_rows_preserved"] == 1
    assert frame.iloc[0]["title"] == "crash & freeze"
    assert frame.iloc[0]["description"] == "bad state"
    assert frame.iloc[0]["severity"] == "unknown"
    assert frame.iloc[1]["status"] == "RESOLVED"


def test_preprocess_drops_long_stacktrace_line():
    stack = "at org.eclipse.sample." + "x" * 350 + "(Sample.java:1)"
    frame, _ = preprocess_records([{"bug_id": 11, "title": "Stack issue",
                                    "description": "Useful detail.\n" + stack,
                                    "status": "NEW", "created_at": "2021-01-01T00:00:00Z"}])
    assert "useful detail" in frame.iloc[0]["description"]
    assert "Sample.java" not in frame.iloc[0]["description"]
