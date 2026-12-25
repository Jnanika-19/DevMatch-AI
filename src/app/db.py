"""SQLite persistence shared by the BugWise pipeline and HTTP API."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_db_path(path: str | Path) -> Path:
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    return target.resolve()


DB_PATH = _resolve_db_path(os.getenv("BUGWISE_DB", "data/bugwise.db"))

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS bugs (
  bug_id INTEGER PRIMARY KEY, product TEXT, component TEXT, severity TEXT,
  priority TEXT, title TEXT, description TEXT, created_at TEXT,
  resolved_at TEXT NULL, status TEXT, resolution TEXT NULL, assignee TEXT NULL,
  dupe_of INTEGER NULL
);
CREATE TABLE IF NOT EXISTS developers (
  developer_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NULL
);
CREATE TABLE IF NOT EXISTS developer_component_stats (
  developer_id TEXT NOT NULL, product TEXT NOT NULL, component TEXT NOT NULL,
  resolved_count INTEGER NOT NULL, last_activity_at TEXT,
  PRIMARY KEY (developer_id, product, component)
);
CREATE TABLE IF NOT EXISTS workload (
  developer_id TEXT PRIMARY KEY, open_bug_count INTEGER NULL
);
CREATE TABLE IF NOT EXISTS recommendations (
  rec_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
  bug_id INTEGER NULL, product TEXT, component TEXT, title TEXT, description TEXT,
  rank INTEGER NOT NULL, developer_id TEXT NOT NULL, final_score REAL NOT NULL,
  confidence REAL NOT NULL, status TEXT NOT NULL, explanation_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
  feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
  recommendation_id INTEGER NOT NULL REFERENCES recommendations(rec_id) ON DELETE CASCADE,
  developer_id TEXT NOT NULL,
  action TEXT NOT NULL CHECK(action IN ('accepted', 'rejected')),
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bug_assignments (
  bug_id INTEGER NOT NULL REFERENCES bugs(bug_id) ON DELETE CASCADE,
  developer_id TEXT NOT NULL,
  recommendation_id INTEGER NOT NULL REFERENCES recommendations(rec_id) ON DELETE CASCADE,
  state TEXT NOT NULL CHECK(state IN ('assigned','permission_pending')),
  created_at TEXT NOT NULL,
  PRIMARY KEY (bug_id, developer_id)
);
CREATE TABLE IF NOT EXISTS assignment_permissions (
  bug_id INTEGER PRIMARY KEY REFERENCES bugs(bug_id) ON DELETE CASCADE,
  developer_ids_json TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN ('permission_pending','approved')),
  requested_by TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS auth_users (
  user_id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  is_verified INTEGER NOT NULL DEFAULT 0 CHECK(is_verified IN (0, 1)),
  is_admin INTEGER NOT NULL DEFAULT 0 CHECK(is_admin IN (0, 1)),
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS workflow_settings (
  setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account_developer_mappings (
  user_id INTEGER PRIMARY KEY REFERENCES auth_users(user_id) ON DELETE CASCADE,
  developer_id TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS active_tasks (
  bug_id INTEGER PRIMARY KEY REFERENCES bugs(bug_id),
  developer_id TEXT NOT NULL,
  assigned_at TEXT NOT NULL, deadline_at TEXT NOT NULL, submitted_at TEXT NULL,
  status TEXT NOT NULL CHECK(status IN ('assigned','in_progress','submitted','reopened','resolved','reassigned')),
  resolution_summary TEXT NULL, changes_made TEXT NULL, commit_url TEXT NULL, notes TEXT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assignment_history (
  history_id INTEGER PRIMARY KEY AUTOINCREMENT,
  bug_id INTEGER NOT NULL REFERENCES bugs(bug_id), event TEXT NOT NULL,
  actor_user_id INTEGER NULL REFERENCES auth_users(user_id), previous_developer_id TEXT NULL,
  new_developer_id TEXT NULL, occurred_at TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
  actor_is_admin INTEGER NULL CHECK(actor_is_admin IN (0, 1))
);
CREATE TABLE IF NOT EXISTS task_notifications (
  notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES auth_users(user_id) ON DELETE CASCADE,
  bug_id INTEGER NOT NULL REFERENCES bugs(bug_id) ON DELETE CASCADE,
  event_key TEXT NOT NULL, event TEXT NOT NULL, message TEXT NOT NULL,
  created_at TEXT NOT NULL, read_at TEXT NULL,
  UNIQUE(user_id,event_key)
);
CREATE TABLE IF NOT EXISTS auth_otp_challenges (
  email TEXT NOT NULL,
  purpose TEXT NOT NULL CHECK(purpose IN ('email_verification', 'password_reset')),
  otp_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  last_sent_at INTEGER NOT NULL,
  PRIMARY KEY (email, purpose)
);
CREATE TABLE IF NOT EXISTS auth_otp_rate_limits (
  purpose TEXT NOT NULL CHECK(purpose IN ('email_verification', 'password_reset')),
  client_ip TEXT NOT NULL,
  window_started_at INTEGER NOT NULL,
  request_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (purpose, client_ip)
);
CREATE INDEX IF NOT EXISTS idx_bugs_created ON bugs(created_at);
CREATE INDEX IF NOT EXISTS idx_bugs_assignee ON bugs(assignee);
CREATE INDEX IF NOT EXISTS idx_tasks_developer_status ON active_tasks(developer_id,status,deadline_at);
CREATE INDEX IF NOT EXISTS idx_assignment_history_bug_time ON assignment_history(bug_id,occurred_at);
CREATE INDEX IF NOT EXISTS idx_notifications_user_created ON task_notifications(user_id,created_at);
CREATE INDEX IF NOT EXISTS idx_recs_bug ON recommendations(bug_id, created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_recommendation ON feedback(recommendation_id, created_at);
"""

_AUTH_EMAIL_TOKENS_TABLE = """
CREATE TABLE IF NOT EXISTS auth_email_tokens (
  token_id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES auth_users(user_id) ON DELETE CASCADE,
  purpose TEXT NOT NULL CHECK(purpose IN ('email_verification', 'password_reset')),
  token_digest TEXT NOT NULL UNIQUE,
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  consumed_at INTEGER NULL
)
"""
_AUTH_EMAIL_TOKENS_INDEX = """
CREATE INDEX IF NOT EXISTS idx_auth_email_tokens_user_purpose_expiry
ON auth_email_tokens(user_id, purpose, expires_at)
"""


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _migrate_auth_email_tokens(connection: sqlite3.Connection) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(_AUTH_EMAIL_TOKENS_TABLE)
        connection.execute(_AUTH_EMAIL_TOKENS_INDEX)
    except sqlite3.Error:
        connection.rollback()
        raise
    else:
        connection.commit()


def _migrate_assignment_permissions(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(assignment_permissions)")}
    if "requested_by" not in columns:
        connection.execute(
            "ALTER TABLE assignment_permissions ADD COLUMN requested_by TEXT NOT NULL DEFAULT ''"
        )


def _migrate_assignment_history_actor_role(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(assignment_history)")}
    if "actor_is_admin" not in columns:
        connection.execute(
            "ALTER TABLE assignment_history ADD COLUMN actor_is_admin INTEGER NULL "
            "CHECK(actor_is_admin IN (0, 1))"
        )


def _migrate_unified_developer_references(connection: sqlite3.Connection) -> None:
    """Allow verified JDT roster IDs in mappings/tasks without touching their rows.

    The application validates General IDs against ``developers`` and JDT IDs
    against the immutable model roster. The old foreign keys incorrectly made
    that second trusted directory impossible. Rebuild each affected table by
    copying every column/value, retaining account and bug foreign keys and all
    uniqueness constraints, then verify referential integrity before commit.
    """
    definitions = {
        "account_developer_mappings": """CREATE TABLE {table} (
          user_id INTEGER PRIMARY KEY REFERENCES auth_users(user_id) ON DELETE CASCADE,
          developer_id TEXT NOT NULL UNIQUE,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        )""",
        "active_tasks": """CREATE TABLE {table} (
          bug_id INTEGER PRIMARY KEY REFERENCES bugs(bug_id),
          developer_id TEXT NOT NULL,
          assigned_at TEXT NOT NULL, deadline_at TEXT NOT NULL, submitted_at TEXT NULL,
          status TEXT NOT NULL CHECK(status IN ('assigned','in_progress','submitted','reopened','resolved','reassigned')),
          resolution_summary TEXT NULL, changes_made TEXT NULL, commit_url TEXT NULL, notes TEXT NULL,
          updated_at TEXT NOT NULL
        )""",
    }
    rebuild = []
    for name in definitions:
        if any(row["table"] == "developers" for row in connection.execute(f"PRAGMA foreign_key_list({name})")):
            rebuild.append(name)
    if not rebuild:
        return

    if connection.in_transaction:
        connection.commit()
    connection.execute("PRAGMA foreign_keys=OFF")
    try:
        connection.execute("BEGIN IMMEDIATE")
        for name in rebuild:
            temporary = f"{name}__unified_directory"
            connection.execute(f"DROP TABLE IF EXISTS {temporary}")
            connection.execute(definitions[name].format(table=temporary))
            columns = [row["name"] for row in connection.execute(f"PRAGMA table_info({name})")]
            column_list = ",".join(columns)
            connection.execute(
                f"INSERT INTO {temporary} ({column_list}) SELECT {column_list} FROM {name}"
            )
            connection.execute(f"DROP TABLE {name}")
            connection.execute(f"ALTER TABLE {temporary} RENAME TO {name}")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_tasks_developer_status "
            "ON active_tasks(developer_id,status,deadline_at)"
        )
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError("Unified developer directory migration found foreign-key violations.")
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.execute("PRAGMA foreign_keys=ON")


def init_db(path: str | Path | None = None) -> None:
    with connect(path) as connection:
        connection.executescript(SCHEMA)
        _migrate_auth_email_tokens(connection)
        _migrate_assignment_permissions(connection)
        _migrate_assignment_history_actor_role(connection)
        _migrate_unified_developer_references(connection)
        now = __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat().replace('+00:00','Z')
        connection.execute("INSERT OR IGNORE INTO workflow_settings(setting_key,setting_value,updated_at) VALUES ('default_deadline_days','7',?)", (now,))
