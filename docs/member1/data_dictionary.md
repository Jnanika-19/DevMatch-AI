# Member 1 — Data Dictionary

Canonical fields produced by `src/bugsim/preprocess.py`:

| Field | Type | Meaning |
| --- | --- | --- |
| `bug_id` | integer | Bugzilla issue identifier. |
| `product`, `component` | text | Normalized lowercase product and component labels. |
| `severity`, `priority` | text | Bug urgency fields; missing values become `unknown`. |
| `title`, `description` | text | Lowercase HTML-stripped report text; long stack-trace-like lines are removed. |
| `created_at` | ISO 8601 UTC text | Report creation time. |
| `resolved_at` | ISO 8601 UTC text or NULL | Resolution/last-change time when available. |
| `status`, `resolution` | text | Bug lifecycle state and outcome. |
| `assignee` | text or NULL | Assigned developer identifier. |
| `dupe_of` | integer or NULL | Referenced duplicate bug, if present. |

The downloaded Eclipse preview had these actual source columns: `Issue URL`, `ID`, `Alias`, `Classification`, `Component`, `Product`, `Version`, `Platform`, `Op sys`, `Status`, `Resolution`, `Depends on`, `Dupe of`, `Blocks`, `Groups`, `Flags`, `Severity`, `Priority`, `Deadline`, `Target Milestone`, `Creator`, `Creator Detail`, `Creation time`, `Assigned to`, `Assigned to detail`, `CC`, `CC detail`, `Is CC accessible`, `Is confirmed`, `Is open`, `Is creator accessible`, `Summary`, `Description`, `URL`, `Whiteboard`, `Keywords`, `See also`, `Last change time`, `QA contact`, `History/Activity Log`, `Comments`, and `Attachments`.

The preview contains only 100 rows and all are `NEW` with blank `Resolution`; it is insufficient for supervised assignment learning. Synthetic fallback records have the same canonical schema and are marked `SYNTHETIC`.
