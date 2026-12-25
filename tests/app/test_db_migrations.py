import sqlite3

import pytest

from src.app import db


def _create_legacy_database(path):
    with db.connect(path) as connection:
        connection.executescript(db.SCHEMA)
        connection.executemany(
            "INSERT INTO auth_users "
            "(name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    "Verified member",
                    "verified@example.test",
                    "existing-password-hash-verified",
                    1,
                    0,
                    "2025-01-01T00:00:00+00:00",
                ),
                (
                    "Pending member",
                    "pending@example.test",
                    "existing-password-hash-pending",
                    0,
                    0,
                    "2025-01-02T00:00:00+00:00",
                ),
                (
                    "Workspace administrator",
                    "admin@example.test",
                    "existing-admin-password-hash",
                    1,
                    1,
                    "2025-01-03T00:00:00+00:00",
                ),
            ],
        )
        connection.execute(
            "INSERT INTO auth_otp_challenges "
            "(email, purpose, otp_hash, created_at, expires_at, attempts, last_sent_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("pending@example.test", "email_verification", "existing-otp-digest", 1, 2, 0, 1),
        )


def _user_snapshot(path):
    with db.connect(path) as connection:
        return [
            tuple(row)
            for row in connection.execute(
                "SELECT user_id, name, email, password_hash, is_verified, is_admin, created_at "
                "FROM auth_users ORDER BY user_id"
            )
        ]


def test_init_db_adds_email_token_schema_idempotently_without_changing_users(tmp_path):
    path = tmp_path / "existing-auth.sqlite"
    _create_legacy_database(path)
    original_users = _user_snapshot(path)

    db.init_db(path)
    db.init_db(path)

    with db.connect(path) as connection:
        table = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'auth_email_tokens'"
        ).fetchone()
        columns = {
            row["name"]: row for row in connection.execute("PRAGMA table_info(auth_email_tokens)")
        }
        foreign_keys = connection.execute(
            "PRAGMA foreign_key_list(auth_email_tokens)"
        ).fetchall()
        indexes = {
            row["name"]
            for row in connection.execute("PRAGMA index_list(auth_email_tokens)")
        }
        otp_challenge = connection.execute(
            "SELECT otp_hash FROM auth_otp_challenges WHERE email = ?",
            ("pending@example.test",),
        ).fetchone()

    assert table is not None
    assert {
        "token_id",
        "user_id",
        "purpose",
        "token_digest",
        "created_at",
        "expires_at",
        "consumed_at",
    } <= columns.keys()
    assert columns["token_id"]["pk"] == 1
    assert columns["consumed_at"]["notnull"] == 0
    assert any(
        row["table"] == "auth_users" and row["from"] == "user_id" and row["to"] == "user_id"
        for row in foreign_keys
    )
    assert "idx_auth_email_tokens_user_purpose_expiry" in indexes
    assert otp_challenge["otp_hash"] == "existing-otp-digest"
    assert _user_snapshot(path) == original_users


def test_email_token_table_enforces_purpose_and_user_foreign_key(tmp_path):
    path = tmp_path / "auth-token-constraints.sqlite"
    db.init_db(path)

    with db.connect(path) as connection:
        user_id = connection.execute(
            "INSERT INTO auth_users (name, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("Member", "member@example.test", "existing-hash", "2025-01-01T00:00:00+00:00"),
        ).lastrowid
        connection.execute(
            "INSERT INTO auth_email_tokens "
            "(user_id, purpose, token_digest, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, "email_verification", "digest-one", 100, 200),
        )

    with db.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO auth_email_tokens "
                "(user_id, purpose, token_digest, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, "unsupported_purpose", "digest-two", 100, 200),
            )


def test_task_schema_is_additive_idempotent_and_enforces_mapping_exclusivity(tmp_path):
    path = tmp_path / "task-workflow.sqlite"
    db.init_db(path)
    db.init_db(path)
    with db.connect(path) as connection:
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"workflow_settings", "account_developer_mappings", "active_tasks", "assignment_history", "task_notifications"} <= tables
        assert connection.execute("SELECT setting_value FROM workflow_settings WHERE setting_key='default_deadline_days'").fetchone()[0] == "7"
        connection.execute("INSERT INTO auth_users(name,email,password_hash,created_at) VALUES('A','a@x.test','h','t')")
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('d1','Dev 1')")
        connection.execute("INSERT INTO bugs(bug_id,status) VALUES(1,'NEW')")
        connection.execute("INSERT INTO recommendations(created_at,bug_id,rank,developer_id,final_score,confidence,status,explanation_json) VALUES('t',1,1,'d1',1,1,'ok','{}')")
        connection.execute("INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(1,'d1','t','t')")
        connection.execute("INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(1,'d1','t','t','assigned','t')")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(1,'d1','t','t','assigned','t')")

def test_assignment_permission_migration_preserves_pending_request(tmp_path):
    path = tmp_path / "assignment-permission.sqlite"
    old_schema = db.SCHEMA.replace("  requested_by TEXT NOT NULL DEFAULT '',\n", "")
    with db.connect(path) as connection:
        connection.executescript(old_schema)
        connection.execute("INSERT INTO bugs (bug_id,title) VALUES (101,'existing bug')")
        connection.execute(
            "INSERT INTO assignment_permissions (bug_id,developer_ids_json,state,updated_at) VALUES (?,?,?,?)",
            (101, '["dev-a","dev-b"]', "permission_pending", "2025-02-01T00:00:00Z"),
        )

    db.init_db(path)

    with db.connect(path) as connection:
        row = connection.execute(
            "SELECT developer_ids_json,state,requested_by,updated_at FROM assignment_permissions WHERE bug_id=101"
        ).fetchone()
        bug = connection.execute("SELECT title FROM bugs WHERE bug_id=101").fetchone()
    assert tuple(row) == ('["dev-a","dev-b"]', "permission_pending", "", "2025-02-01T00:00:00Z")
    assert bug["title"] == "existing bug"


def test_unified_developer_directory_migration_preserves_tasks_and_mappings(tmp_path):
    path = tmp_path / "unified-developer-directory.sqlite"
    old_schema = db.SCHEMA.replace(
        "developer_id TEXT NOT NULL UNIQUE,\n  created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
        "developer_id TEXT NOT NULL UNIQUE REFERENCES developers(developer_id),\n  created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
    ).replace(
        "developer_id TEXT NOT NULL,\n  assigned_at TEXT NOT NULL",
        "developer_id TEXT NOT NULL REFERENCES developers(developer_id),\n  assigned_at TEXT NOT NULL",
    )
    with db.connect(path) as connection:
        connection.executescript(old_schema)
        user_id = connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
            ("Mapped JDT developer", "jdt-owner@example.test", "existing-hash", "assigned"),
        ).lastrowid
        jdt_user_id = connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
            ("JDT developer", "jdt@example.test", "existing-hash", "created"),
        ).lastrowid
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('general-id','General name')")
        connection.execute("INSERT INTO bugs(bug_id,title,status) VALUES(9001,'Existing task','CLOSED')")
        connection.execute(
            "INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)",
            (user_id, "general-id", "created", "updated"),
        )
        connection.execute(
            "INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(?,?,?,?,?,?)",
            (9001, "general-id", "assigned", "deadline", "assigned", "updated"),
        )
        before_mapping = tuple(connection.execute(
            "SELECT user_id,developer_id,created_at,updated_at FROM account_developer_mappings"
        ).fetchone())
        before_task = tuple(connection.execute(
            "SELECT bug_id,developer_id,assigned_at,deadline_at,status,updated_at FROM active_tasks"
        ).fetchone())

    db.init_db(path)
    db.init_db(path)
    with db.connect(path) as connection:
        after_mapping = tuple(connection.execute(
            "SELECT user_id,developer_id,created_at,updated_at FROM account_developer_mappings"
        ).fetchone())
        after_task = tuple(connection.execute(
            "SELECT bug_id,developer_id,assigned_at,deadline_at,status,updated_at FROM active_tasks"
        ).fetchone())
        mapping_fks = connection.execute("PRAGMA foreign_key_list(account_developer_mappings)").fetchall()
        task_fks = connection.execute("PRAGMA foreign_key_list(active_tasks)").fetchall()
        connection.execute(
            "INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)",
            (jdt_user_id, "verified-jdt-id", "new", "new"),
        )
        connection.execute(
            "INSERT INTO bugs(bug_id,title,status) VALUES(9002,'JDT task','CLOSED')"
        )
        connection.execute(
            "INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(?,?,?,?,?,?)",
            (9002, "verified-jdt-id", "assigned", "deadline", "assigned", "updated"),
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

    assert after_mapping == before_mapping
    assert after_task == before_task
    assert any(row["table"] == "auth_users" for row in mapping_fks)
    assert all(row["table"] != "developers" for row in mapping_fks)
    assert any(row["table"] == "bugs" for row in task_fks)
    assert all(row["table"] != "developers" for row in task_fks)


def test_assignment_history_actor_admin_migration_is_additive_and_idempotent(tmp_path):
    path = tmp_path / "assignment-actor-role.sqlite"
    old_schema = db.SCHEMA.replace(
        ",\n  actor_is_admin INTEGER NULL CHECK(actor_is_admin IN (0, 1))", ""
    )
    with db.connect(path) as connection:
        connection.executescript(old_schema)
        connection.execute("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES('Admin','admin@test','hash',1,1,'t')")
        connection.execute("INSERT INTO bugs(bug_id,status) VALUES(71,'CLOSED')")
        connection.execute("INSERT INTO assignment_history(bug_id,event,actor_user_id,new_developer_id,occurred_at,reason) VALUES(71,'accepted',1,'dev-a','t','')")
    db.init_db(path)
    db.init_db(path)
    with db.connect(path) as connection:
        row = connection.execute("SELECT actor_user_id,new_developer_id,actor_is_admin FROM assignment_history WHERE bug_id=71").fetchone()
        assert row["actor_user_id"] == 1 and row["new_developer_id"] == "dev-a"
        assert row["actor_is_admin"] is None
