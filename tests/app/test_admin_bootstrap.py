import sqlite3
from unittest.mock import patch

import pytest

from scripts.bootstrap_admin import (
    AdminBootstrapError,
    inspect_admin_setup,
    promote_first_administrator,
    recover_owner_administrator,
    transfer_administrator_access,
)
from src.app import db, main
from tests.app.test_api import ASGITestClient, _insert_assignment_recommendation, _seed_recommendation_database


def _database(path, *, admin=False, verified=True):
    db.init_db(path)
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                "Existing owner",
                "owner@example.test",
                main._hash_password("Current-Test-Password!42"),
                int(verified),
                int(admin),
                "test",
            ),
        )
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('dev-1','Developer')")
        connection.execute(
            "INSERT INTO bugs(bug_id,title,status) VALUES(101,'Existing report','OPEN')"
        )


def test_bootstrap_promotes_existing_verified_account_without_mapping_or_record_changes(tmp_path):
    path = tmp_path / "owner-bootstrap.db"
    _database(path)
    with db.connect(path) as connection:
        before_users = connection.execute(
            "SELECT user_id,email,password_hash,is_verified FROM auth_users"
        ).fetchall()
        before_bugs = connection.execute("SELECT * FROM bugs").fetchall()

    result = promote_first_administrator(path, "OWNER@example.test", "Current-Test-Password!42")

    assert result["already_admin"] is False
    with db.connect(path) as connection:
        after_user = connection.execute("SELECT * FROM auth_users").fetchone()
        assert len(connection.execute("SELECT * FROM auth_users").fetchall()) == 1
        assert after_user["is_admin"] == 1
        assert after_user["password_hash"] == before_users[0]["password_hash"]
        assert connection.execute("SELECT * FROM account_developer_mappings").fetchall() == []
        assert [tuple(row) for row in connection.execute("SELECT * FROM bugs")] == [tuple(before_bugs[0])]


@pytest.mark.parametrize(
    ("email", "password", "admin", "verified", "message"),
    [
        ("missing@example.test", "Current-Test-Password!42", False, True, "No existing account"),
        ("owner@example.test", "wrong-password", False, True, "Password verification failed"),
        ("owner@example.test", "Current-Test-Password!42", False, False, "must be verified"),
    ],
)
def test_bootstrap_refuses_unsafe_preconditions(tmp_path, email, password, admin, verified, message):
    path = tmp_path / "owner-bootstrap-refusal.db"
    _database(path, admin=admin, verified=verified)
    with pytest.raises(AdminBootstrapError, match=message):
        promote_first_administrator(path, email, password)
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users").fetchone()[0] == int(admin)


def test_bootstrap_refuses_to_create_missing_database(tmp_path):
    with pytest.raises(AdminBootstrapError, match="does not exist"):
        promote_first_administrator(tmp_path / "missing.db", "owner@example.test", "anything")
    assert not (tmp_path / "missing.db").exists()


def test_bootstrap_reports_existing_owner_admin_without_changing_it(tmp_path):
    path = tmp_path / "owner-already-admin.db"
    _database(path, admin=True)
    result = promote_first_administrator(path, "owner@example.test", "Current-Test-Password!42")
    assert result["already_admin"] is True


def test_admin_status_inspection_is_read_only_and_reports_only_account_state(tmp_path):
    path = tmp_path / "admin-status.db"
    _database(path, admin=True)
    status = inspect_admin_setup(path, 1)
    assert status == {
        "database_path": str(path.resolve()),
        "account_exists": True,
        "account_verified": True,
        "account_is_admin": True,
        "administrator_count": 1,
        "administrator_user_ids": [1],
        "administrators": [{
            "user_id": 1,
            "email": "owner@example.test",
            "is_verified": 1,
            "is_admin": 1,
        }],
    }
    assert "password" not in str(status) and "password_hash" not in str(status)


def test_admin_lookup_is_read_only_and_contains_only_requested_admin_fields(tmp_path):
    path = tmp_path / "admin-lookup-read-only.db"
    _database(path, admin=True)
    _add_current_admin(path)
    with db.connect(path) as connection:
        before = {
            table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in ("auth_users", "developers", "bugs", "recommendations", "account_developer_mappings")
        }

    result = inspect_admin_setup(path, 1)

    assert [set(row) for row in result["administrators"]] == [
        {"user_id", "email", "is_verified", "is_admin"},
        {"user_id", "email", "is_verified", "is_admin"},
    ]
    assert result["administrators"] == [
        {"user_id": 1, "email": "owner@example.test", "is_verified": 1, "is_admin": 1},
        {"user_id": 2, "email": "admin@example.test", "is_verified": 1, "is_admin": 1},
    ]
    assert "password_hash" not in str(result)
    with db.connect(path) as connection:
        after = {
            table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in before
        }
    assert after == before


def test_list_admins_cli_exits_after_read_only_lookup(tmp_path, monkeypatch, capsys):
    path = tmp_path / "admin-lookup-cli.db"
    _database(path, admin=True)
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr("sys.argv", ["bootstrap_admin", "--list-admins"])
    with patch("builtins.input", side_effect=AssertionError("lookup mode must not prompt")):
        from scripts.bootstrap_admin import main_cli
        assert main_cli() == 0
    output = capsys.readouterr().out
    assert "user_id=1 email=owner@example.test is_verified=True is_admin=True" in output
    assert "no database records were changed" in output


def test_admin_status_refuses_to_create_database(tmp_path):
    path = tmp_path / "admin-status-missing.db"
    with pytest.raises(AdminBootstrapError, match="does not exist"):
        inspect_admin_setup(path, 3)
    assert not path.exists()


def _add_current_admin(path):
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) "
            "VALUES(?,?,?,?,?,?)",
            ("Existing admin", "admin@example.test", main._hash_password("Current-Admin-Password!42"), 1, 1, "test"),
        )


def test_confirmed_transfer_promotes_verified_existing_account_and_preserves_admin_and_records(tmp_path):
    path = tmp_path / "administrator-transfer.db"
    _database(path)
    _add_current_admin(path)
    with db.connect(path) as connection:
        connection.execute("INSERT INTO recommendations(created_at,rank,developer_id,final_score,confidence,status,explanation_json) VALUES('test',1,'dev-1',0.5,0.2,'recommended','{}')")
        before_bug = tuple(connection.execute("SELECT * FROM bugs").fetchone())
        before_recommendations = [tuple(row) for row in connection.execute("SELECT * FROM recommendations")]
        before_hash = connection.execute("SELECT password_hash FROM auth_users WHERE user_id=1").fetchone()[0]

    result = transfer_administrator_access(
        path, actor_user_id=2, target_user_id=1,
        actor_password="Current-Admin-Password!42", confirmation="PROMOTE USER 1",
    )

    assert result == {
        "actor_user_id": 2, "user_id": 1, "is_admin": True,
        "already_admin": False, "actor_remains_admin": True,
    }
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=1").fetchone()[0] == 1
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=2").fetchone()[0] == 1
        assert connection.execute("SELECT password_hash FROM auth_users WHERE user_id=1").fetchone()[0] == before_hash
        assert tuple(connection.execute("SELECT * FROM bugs").fetchone()) == before_bug
        assert [tuple(row) for row in connection.execute("SELECT * FROM recommendations")] == before_recommendations
        assert connection.execute("SELECT COUNT(*) FROM account_developer_mappings").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("actor_id", "password", "confirmation", "target_verified", "message"),
    [
        (99, "Current-Admin-Password!42", "PROMOTE USER 1", True, "existing administrator"),
        (2, "wrong-password", "PROMOTE USER 1", True, "password verification failed"),
        (2, "Current-Admin-Password!42", "PROMOTE USER 2", True, "Confirmation must exactly match"),
        (2, "Current-Admin-Password!42", "PROMOTE USER 1", False, "must be verified"),
    ],
)
def test_transfer_rejects_unauthorized_or_unconfirmed_requests(
    tmp_path, actor_id, password, confirmation, target_verified, message
):
    path = tmp_path / "administrator-transfer-denied.db"
    _database(path, verified=target_verified)
    _add_current_admin(path)
    with pytest.raises(AdminBootstrapError, match=message):
        transfer_administrator_access(
            path, actor_user_id=actor_id, target_user_id=1,
            actor_password=password, confirmation=confirmation,
        )
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=1").fetchone()[0] == 0
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=2").fetchone()[0] == 1


def test_transfer_rolls_back_on_persistence_failure(tmp_path):
    path = tmp_path / "administrator-transfer-rollback.db"
    _database(path)
    _add_current_admin(path)
    with db.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER reject_owner_promotion BEFORE UPDATE OF is_admin ON auth_users "
            "WHEN OLD.user_id=1 BEGIN SELECT RAISE(ABORT,'simulated persistence failure'); END"
        )
    with pytest.raises(AdminBootstrapError, match="rolled back"):
        transfer_administrator_access(
            path, actor_user_id=2, target_user_id=1,
            actor_password="Current-Admin-Password!42", confirmation="PROMOTE USER 1",
        )
    with db.connect(path) as connection:
        roles = connection.execute("SELECT user_id,is_admin FROM auth_users ORDER BY user_id").fetchall()
        assert [(row["user_id"], row["is_admin"]) for row in roles] == [(1, 0), (2, 1)]
        assert connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0] == 1


def _owner_recovery_db(path, *, verified=True):
    db.init_db(path)
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO auth_users(user_id,name,email,password_hash,is_verified,is_admin,created_at) VALUES(3,?,?,?,?,?,?)",
            ("Owner", "owner@example.test", main._hash_password("Owner-Recovery!42"), int(verified), 0, "test"),
        )
        connection.execute(
            "INSERT INTO auth_users(user_id,name,email,password_hash,is_verified,is_admin,created_at) VALUES(6,?,?,?,?,?,?)",
            ("Existing Admin", "admin@example.test", main._hash_password("Existing-Admin!42"), 1, 1, "test"),
        )
        connection.executemany(
            "INSERT INTO developers(developer_id,name) VALUES(?,?)",
            [("owner-dev", "Owner identity"), ("admin-dev", "Admin identity")],
        )
        connection.execute("INSERT INTO account_developer_mappings VALUES(3,'owner-dev','c','u')")
        connection.execute("INSERT INTO bugs(bug_id,title,status) VALUES(55,'Preserved report','CLOSED')")
        connection.execute(
            "INSERT INTO recommendations(created_at,bug_id,rank,developer_id,final_score,confidence,status,explanation_json) VALUES('t',55,1,'owner-dev',0.5,0.2,'recommended','{}')"
        )
        connection.execute("INSERT INTO bug_assignments VALUES(55,'owner-dev',1,'assigned','t')")
        connection.execute("INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(55,'owner-dev','t','t','assigned','t')")
        connection.execute("INSERT INTO assignment_history(bug_id,event,actor_user_id,new_developer_id,occurred_at) VALUES(55,'accepted',6,'owner-dev','t')")
        connection.execute("INSERT INTO task_notifications(user_id,bug_id,event_key,event,message,created_at) VALUES(3,55,'assigned:55','assigned','Existing notification','t')")


def test_local_owner_recovery_promotes_owner_and_preserves_admin_and_all_records(tmp_path):
    path = tmp_path / "owner-local-recovery.db"
    _owner_recovery_db(path)
    tables = ("auth_users", "developers", "account_developer_mappings", "bugs", "recommendations", "bug_assignments", "active_tasks", "assignment_history", "task_notifications")
    with db.connect(path) as connection:
        before = {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in tables}
    result = recover_owner_administrator(
        path,
        confirmed_database_path=str(path.resolve()),
        target_user_id=3,
        confirmation="RECOVER OWNER ADMIN 3",
    )
    assert result["user_id"] == 3 and result["is_admin"] is True
    assert result["existing_admin_user_ids_preserved"] == [6]
    with db.connect(path) as connection:
        after = {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in tables}
        owner = connection.execute("SELECT is_admin FROM auth_users WHERE user_id=3").fetchone()
        admin = connection.execute("SELECT is_admin FROM auth_users WHERE user_id=6").fetchone()
        assert owner["is_admin"] == admin["is_admin"] == 1
        for table in tables:
            if table == "auth_users":
                expected = [tuple(row) for row in before[table]]
                expected[0] = tuple(list(expected[0][:-2]) + [1, expected[0][-1]])
                assert after[table] == expected
            else:
                assert after[table] == before[table]


@pytest.mark.parametrize(
    ("target_id", "confirmation", "path_value", "verified", "message"),
    [
        (4, "RECOVER OWNER ADMIN 3", None, True, "restricted to the existing owner account ID 3"),
        (3, "RECOVER OWNER ADMIN 2", None, True, "Confirmation must exactly match"),
        (3, "RECOVER OWNER ADMIN 3", "wrong-db", True, "does not resolve to an existing file"),
        (3, "RECOVER OWNER ADMIN 3", None, False, "must be verified"),
    ],
)
def test_owner_recovery_refuses_wrong_target_path_or_confirmation(tmp_path, target_id, confirmation, path_value, verified, message):
    path = tmp_path / "owner-recovery-refused.db"
    _owner_recovery_db(path, verified=verified)
    with db.connect(path) as connection:
        before = [tuple(row) for row in connection.execute("SELECT * FROM auth_users ORDER BY user_id")]
    with pytest.raises(AdminBootstrapError, match=message):
        recover_owner_administrator(
            path,
            confirmed_database_path=path_value or str(path.resolve()),
            target_user_id=target_id,
            confirmation=confirmation,
        )
    with db.connect(path) as connection:
        after = [tuple(row) for row in connection.execute("SELECT * FROM auth_users ORDER BY user_id")]
    assert after == before


def test_owner_recovery_rejects_missing_target_without_creating_account(tmp_path):
    path = tmp_path / "owner-recovery-missing.db"
    db.init_db(path)
    with pytest.raises(AdminBootstrapError, match="does not exist"):
        recover_owner_administrator(
            path, confirmed_database_path=str(path.resolve()), target_user_id=3,
            confirmation="RECOVER OWNER ADMIN 3",
        )
    with db.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM auth_users").fetchone()[0] == 0


def test_owner_recovery_rolls_back_if_persisted_flag_cannot_be_written(tmp_path):
    path = tmp_path / "owner-recovery-rollback.db"
    _owner_recovery_db(path)
    with db.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER reject_owner_recovery BEFORE UPDATE OF is_admin ON auth_users "
            "WHEN OLD.user_id=3 BEGIN SELECT RAISE(ABORT,'simulated write failure'); END"
        )
    with pytest.raises(AdminBootstrapError, match="rolled back"):
        recover_owner_administrator(
            path, confirmed_database_path=str(path.resolve()), target_user_id=3,
            confirmation="RECOVER OWNER ADMIN 3",
        )
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=3").fetchone()[0] == 0
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=6").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_history").fetchone()[0] == 1


def test_recover_owner_cli_requires_explicit_path_target_and_phrase(tmp_path, monkeypatch, capsys):
    path = tmp_path / "owner-recovery-cli.db"
    _owner_recovery_db(path)
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr("sys.argv", ["bootstrap_admin", "--recover-owner"])
    answers = iter([str(path.resolve()), "3", "RECOVER OWNER ADMIN 3"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    from scripts.bootstrap_admin import main_cli

    assert main_cli() == 0
    output = capsys.readouterr().out
    assert "Existing administrators will remain active" in output
    assert "is_admin=True (verified in the configured database)" in output
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=3").fetchone()[0] == 1


def test_owner_bootstrap_admin_mapping_and_assignment_authorization_flow(tmp_path, monkeypatch):
    path = tmp_path / "owner-access-flow.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    recommendation_a = _seed_recommendation_database(path)
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO developers(developer_id,name) VALUES('correct-dev','Correct existing identity')"
        )
        connection.execute(
            "INSERT INTO developers(developer_id,name) VALUES('other-dev','Other existing identity')"
        )
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) "
            "VALUES(?,?,?,?,?,?)",
            ("Existing owner", "owner-flow@example.test", main._hash_password("Owner-Test-Password!42"), 1, 0, "test"),
        )
        owner_id = connection.execute(
            "SELECT user_id FROM auth_users WHERE email='owner-flow@example.test'"
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO recommendations(created_at,bug_id,product,component,title,description,rank,developer_id,final_score,confidence,status,explanation_json) "
            "VALUES('test',101,'p','ui','Issue','Description',2,'other-dev',0.6,0.1,'recommended','{}')"
        )
        second_rec = connection.execute("SELECT last_insert_rowid()").fetchone()[0]
        connection.execute(
            "UPDATE recommendations SET developer_id='correct-dev' WHERE rec_id=?", (recommendation_a,)
        )
        connection.execute("UPDATE bugs SET product='p' WHERE bug_id=101")
    bootstrap = promote_first_administrator(path, "OWNER-flow@example.test", "Owner-Test-Password!42")
    assert bootstrap["user_id"] == owner_id and bootstrap["already_admin"] is False

    owner = ASGITestClient(main.app, authenticated=False)
    login = owner.post("/login", json={"email": "owner-flow@example.test", "password": "Owner-Test-Password!42"})
    assert login.status_code == 200
    identity_before = owner.get("/api/auth/me").json()
    assert identity_before["is_admin"] is True and identity_before["developer_id"] is None
    mapping_page_data = owner.get("/api/admin/developer-mappings")
    assert mapping_page_data.status_code == 200
    assert {row["developer_id"] for row in mapping_page_data.json()["developers"]} >= {"correct-dev", "other-dev"}
    saved_mapping = owner.post(
        "/api/admin/developer-mappings", json={"user_id": owner_id, "developer_id": "correct-dev"}
    )
    assert saved_mapping.status_code == 200
    identity_after = owner.get("/api/auth/me").json()
    assert identity_after["is_admin"] is True and identity_after["developer_id"] == "correct-dev"

    ordinary = ASGITestClient(main.app, authenticated=False)
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)",
            ("Ordinary", "ordinary-flow@example.test", main._hash_password("Ordinary-Test-Password!42"), 1, 0, "test"),
        )
    assert ordinary.post("/login", json={
        "email": "ordinary-flow@example.test", "password": "Ordinary-Test-Password!42"
    }).status_code == 200
    assert ordinary.get("/api/admin/developer-mappings").status_code == 403
    unmapped_accept = ordinary.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["correct-dev"], "recommendation_ids": [recommendation_a]
    })
    spoofed_accept = owner.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["other-dev"], "recommendation_ids": [second_rec]
    })
    accepted = owner.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["correct-dev"], "recommendation_ids": [recommendation_a]
    })
    retried = owner.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["correct-dev"], "recommendation_ids": [recommendation_a]
    })
    competitor = ASGITestClient(main.app, authenticated=False)
    with db.connect(path) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)",
            ("Other developer", "other-flow@example.test", main._hash_password("Other-Test-Password!42"), 1, 0, "test"),
        )
        other_user_id = connection.execute("SELECT last_insert_rowid()").fetchone()[0]
        connection.execute(
            "INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)",
            (other_user_id, "other-dev", "test", "test"),
        )
    assert competitor.post("/login", json={
        "email": "other-flow@example.test", "password": "Other-Test-Password!42"
    }).status_code == 200
    conflict = competitor.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["other-dev"], "recommendation_ids": [second_rec]
    })

    assert unmapped_accept.status_code == 403
    assert "map your account" in unmapped_accept.json()["detail"]
    assert spoofed_accept.status_code == 403
    assert accepted.status_code == 200 and accepted.json()["closed"] is True
    assert retried.status_code == 200 and retried.json()["idempotent"] is True
    assert conflict.status_code == 409
    with db.connect(path) as connection:
        assert connection.execute("SELECT is_admin FROM auth_users WHERE user_id=?", (owner_id,)).fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=101 AND event='accepted'").fetchone()[0] == 1
        assert connection.execute("SELECT assignee,status FROM bugs WHERE bug_id=101").fetchone()["assignee"] == "correct-dev"
