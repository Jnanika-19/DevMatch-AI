# BugWise Use Case

**Primary actor:** triage engineer. **Goal:** request an evidence-backed developer shortlist for a new bug.

1. The engineer enters product, component, severity, priority, title, and description.
2. BugWise retrieves resolved similar reports and their assignees.
3. The ML module scores known developers from bug text and expertise features.
4. The scoring module combines expertise, similarity, recency, and workload.
5. The API stores the bug, ranking, confidence/status, and explanation JSON in SQLite.
6. The engineer reviews recommendations and assigns manually when the system marks `manual_review`.

No automatic assignment or authentication is performed.
