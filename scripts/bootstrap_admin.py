#!/usr/bin/env python3
"""One-time promotion of an existing, verified owner account to administrator."""

from __future__ import annotations

import getpass
import argparse
import sqlite3
from pathlib import Path

from src.app import db, main


class AdminBootstrapError(RuntimeError):
    """A safe bootstrap precondition was not met."""


def inspect_admin_setup(database_path: str | Path, user_id: int) -> dict:
    """Read role/setup facts and administrator identities from an existing app database."""
    target = Path(database_path).expanduser()
    if not target.is_file():
        raise AdminBootstrapError("The configured application database does not exist; refusing to create one.")
    connection = sqlite3.connect(f"file:{target.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "auth_users" not in tables:
            raise AdminBootstrapError("The configured database does not contain application accounts.")
        account = connection.execute(
            "SELECT is_verified,is_admin FROM auth_users WHERE user_id=?", (int(user_id),)
        ).fetchone()
        admin_count = connection.execute("SELECT COUNT(*) FROM auth_users WHERE is_admin=1").fetchone()[0]
        admin_ids = [int(row[0]) for row in connection.execute(
            "SELECT user_id FROM auth_users WHERE is_admin=1 ORDER BY user_id"
        ).fetchall()]
        administrators = [dict(row) for row in connection.execute(
            "SELECT user_id,email,is_verified,is_admin FROM auth_users WHERE is_admin=1 ORDER BY user_id"
        ).fetchall()]
        return {
            "database_path": str(target.resolve()),
            "account_exists": account is not None,
            "account_verified": bool(account["is_verified"]) if account else False,
            "account_is_admin": bool(account["is_admin"]) if account else False,
            "administrator_count": int(admin_count),
            "administrator_user_ids": admin_ids,
            "administrators": administrators,
        }
    except sqlite3.Error as error:
        raise AdminBootstrapError("Could not read administrator setup state from the configured database.") from error
    finally:
        connection.close()


def transfer_administrator_access(
    database_path: str | Path,
    *,
    actor_user_id: int,
    target_user_id: int,
    actor_password: str,
    confirmation: str,
) -> dict:
    """Promote one verified existing account with current-admin authorization.

    The current administrator remains active. Demotion is intentionally a
    separate operation and is not performed by this recovery transfer.
    """
    target = Path(database_path).expanduser()
    if not target.is_file():
        raise AdminBootstrapError("The configured application database does not exist; refusing to create one.")
    if actor_user_id <= 0 or target_user_id <= 0 or actor_user_id == target_user_id:
        raise AdminBootstrapError("Enter distinct positive IDs for the current administrator and target account.")
    expected_confirmation = f"PROMOTE USER {target_user_id}"
    if confirmation != expected_confirmation:
        raise AdminBootstrapError(f"Confirmation must exactly match: {expected_confirmation}")

    connection = sqlite3.connect(str(target.resolve()))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        actor = connection.execute(
            "SELECT is_admin,password_hash FROM auth_users WHERE user_id=?", (actor_user_id,)
        ).fetchone()
        if actor is None or not bool(actor["is_admin"]):
            raise AdminBootstrapError("Transfer requires an authenticated existing administrator account.")
        if not actor_password or not main._password_matches(actor_password, str(actor["password_hash"])):
            raise AdminBootstrapError("Current administrator password verification failed.")
        account = connection.execute(
            "SELECT user_id,is_verified,is_admin FROM auth_users WHERE user_id=?", (target_user_id,)
        ).fetchone()
        if account is None:
            raise AdminBootstrapError("Target account does not exist; no account was created.")
        if not bool(account["is_verified"]):
            raise AdminBootstrapError("The target account must be verified before administrator setup.")

        already_admin = bool(account["is_admin"])
        if not already_admin:
            connection.execute("UPDATE auth_users SET is_admin=1 WHERE user_id=?", (target_user_id,))
        persisted = connection.execute(
            "SELECT is_admin FROM auth_users WHERE user_id=?", (target_user_id,)
        ).fetchone()
        if persisted is None or not bool(persisted["is_admin"]):
            raise AdminBootstrapError("Target administrator status could not be verified; transaction rolled back.")
        actor_still_admin = connection.execute(
            "SELECT is_admin FROM auth_users WHERE user_id=?", (actor_user_id,)
        ).fetchone()
        if actor_still_admin is None or not bool(actor_still_admin["is_admin"]):
            raise AdminBootstrapError("Current administrator status could not be verified; transaction rolled back.")
        connection.commit()
        return {
            "actor_user_id": actor_user_id,
            "user_id": target_user_id,
            "is_admin": True,
            "already_admin": already_admin,
            "actor_remains_admin": True,
        }
    except (sqlite3.Error, AdminBootstrapError) as error:
        connection.rollback()
        if isinstance(error, AdminBootstrapError):
            raise
        raise AdminBootstrapError("Administrator transfer failed; all changes were rolled back.") from error
    finally:
        connection.close()


def recover_owner_administrator(
    database_path: str | Path,
    *,
    confirmed_database_path: str,
    target_user_id: int,
    confirmation: str,
) -> dict:
    """Locally promote the fixed owner account after path and target confirmation.

    This function is called only by the explicit local CLI mode; there is no
    HTTP route or frontend action for owner recovery. Existing admins remain.
    """
    target = Path(database_path).expanduser()
    if not target.is_file():
        raise AdminBootstrapError("The configured application database does not exist; refusing to create one.")
    resolved_path = str(target.resolve())
    try:
        confirmed_resolved_path = str(Path(confirmed_database_path).expanduser().resolve(strict=True))
    except (OSError, RuntimeError, TypeError) as error:
        raise AdminBootstrapError("Confirmed database path does not resolve to an existing file.") from error
    if confirmed_resolved_path != resolved_path:
        raise AdminBootstrapError("Database path confirmation did not match the configured application database.")
    if target_user_id != 3:
        raise AdminBootstrapError("Owner recovery is restricted to the existing owner account ID 3.")
    if confirmation != "RECOVER OWNER ADMIN 3":
        raise AdminBootstrapError("Confirmation must exactly match: RECOVER OWNER ADMIN 3")

    connection = sqlite3.connect(resolved_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        account = connection.execute(
            "SELECT user_id,is_verified,is_admin FROM auth_users WHERE user_id=3"
        ).fetchone()
        if account is None:
            raise AdminBootstrapError("Owner account ID 3 does not exist; no account was created.")
        if not bool(account["is_verified"]):
            raise AdminBootstrapError("Owner account ID 3 must be verified before recovery.")

        prior_admin_ids = {
            int(row[0]) for row in connection.execute(
                "SELECT user_id FROM auth_users WHERE is_admin=1 AND user_id<>3"
            ).fetchall()
        }
        if not bool(account["is_admin"]):
            connection.execute("UPDATE auth_users SET is_admin=1 WHERE user_id=3")
        persisted = connection.execute(
            "SELECT is_admin FROM auth_users WHERE user_id=3"
        ).fetchone()
        if persisted is None or not bool(persisted["is_admin"]):
            raise AdminBootstrapError("Owner admin flag could not be verified; transaction rolled back.")
        admins_after = {
            int(row[0]) for row in connection.execute(
                "SELECT user_id FROM auth_users WHERE is_admin=1 AND user_id<>3"
            ).fetchall()
        }
        if admins_after != prior_admin_ids:
            raise AdminBootstrapError("Existing administrator state changed unexpectedly; transaction rolled back.")
        connection.commit()
        return {
            "user_id": 3,
            "is_admin": True,
            "already_admin": bool(account["is_admin"]),
            "existing_admin_user_ids_preserved": sorted(prior_admin_ids),
        }
    except (sqlite3.Error, AdminBootstrapError) as error:
        connection.rollback()
        if isinstance(error, AdminBootstrapError):
            raise
        raise AdminBootstrapError("Owner recovery failed; all changes were rolled back.") from error
    finally:
        connection.close()


def promote_first_administrator(database_path: str | Path, email: str, password: str) -> dict:
    """Promote an existing verified account only when the database has no admin.

    This changes only ``is_admin``. It neither creates an account nor changes
    credentials, developer mappings, sessions, or application records.
    """
    target = Path(database_path).expanduser()
    if not target.is_file():
        raise AdminBootstrapError("The configured application database does not exist; refusing to create one.")
    normalized_email = main._normalize_email(email)
    if normalized_email is None:
        raise AdminBootstrapError("Enter a valid account email address.")
    if not isinstance(password, str) or not password:
        raise AdminBootstrapError("Password verification failed.")

    connection = sqlite3.connect(str(target.resolve()))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        account = connection.execute(
            "SELECT user_id,name,email,password_hash,is_verified,is_admin "
            "FROM auth_users WHERE email=?",
            (normalized_email,),
        ).fetchone()
        if account is None:
            raise AdminBootstrapError("No existing account matches that email.")
        if not bool(account["is_verified"]):
            raise AdminBootstrapError("The account must be verified before administrator setup.")
        if not main._password_matches(password, str(account["password_hash"])):
            raise AdminBootstrapError("Password verification failed.")
        admin_exists = connection.execute(
            "SELECT 1 FROM auth_users WHERE is_admin=1 LIMIT 1"
        ).fetchone()
        if bool(account["is_admin"]):
            connection.commit()
            return {"user_id": account["user_id"], "name": account["name"], "email": account["email"], "already_admin": True}
        if admin_exists:
            raise AdminBootstrapError(
                "An administrator already exists. Sign in as an administrator to grant access from Developer mappings."
            )
        connection.execute("UPDATE auth_users SET is_admin=1 WHERE user_id=?", (account["user_id"],))
        connection.commit()
        return {"user_id": account["user_id"], "name": account["name"], "email": account["email"], "already_admin": False}
    except (sqlite3.Error, AdminBootstrapError):
        connection.rollback()
        raise
    finally:
        connection.close()


def main_cli() -> int:
    parser = argparse.ArgumentParser(description="Inspect administrator state or securely recover owner access.")
    parser.add_argument(
        "--list-admins",
        action="store_true",
        help="print configured database path and existing administrator identities without prompting or changing records",
    )
    parser.add_argument(
        "--recover-owner",
        action="store_true",
        help="locally promote only verified owner user ID 3 after exact database-path and phrase confirmations",
    )
    args = parser.parse_args()
    print("DevMatch AI owner administrator bootstrap")
    print("This promotes an existing verified account only; it does not create accounts or change passwords.")
    print(f"Configured application database: {db.DB_PATH}")
    try:
        status = inspect_admin_setup(db.DB_PATH, 3)
    except AdminBootstrapError as error:
        print(f"Administrator setup stopped: {error}")
        return 1
    print(
        "Read-only status for account user_id=3: "
        f"exists={status['account_exists']}, verified={status['account_verified']}, "
        f"is_admin={status['account_is_admin']}, administrator_count={status['administrator_count']}"
    )
    print("Existing administrators (read-only):")
    if status["administrators"]:
        for administrator in status["administrators"]:
            print(
                f"  user_id={administrator['user_id']} email={administrator['email']} "
                f"is_verified={bool(administrator['is_verified'])} "
                f"is_admin={bool(administrator['is_admin'])}"
            )
    else:
        print("  none")
    if args.list_admins:
        print("Read-only administrator lookup complete; no database records were changed.")
        return 0
    if args.recover_owner:
        if not status["account_exists"] or not status["account_verified"]:
            print("Recovery stopped: existing owner account ID 3 must exist and be verified.")
            return 1
        if status["account_is_admin"]:
            print("Owner account ID 3 is already an administrator; no changes were made.")
            return 0
        resolved_path = str(Path(db.DB_PATH).resolve())
        print("LOCAL-ONLY recovery: this promotes only existing verified user ID 3.")
        print("Existing administrators will remain active; multiple administrators are allowed.")
        confirmed_path = input("Type the full resolved database path shown above: ").strip()
        try:
            target_user_id = int(input("Type target account ID 3: ").strip())
        except ValueError:
            print("Recovery stopped: target account ID must be 3.")
            return 1
        confirmation = input("Type RECOVER OWNER ADMIN 3 to confirm: ").strip()
        try:
            result = recover_owner_administrator(
                db.DB_PATH,
                confirmed_database_path=confirmed_path,
                target_user_id=target_user_id,
                confirmation=confirmation,
            )
        except AdminBootstrapError as error:
            print(f"Recovery failed: {error}")
            return 1
        print(
            f"Owner administrator recovery succeeded: user_id={result['user_id']} "
            f"is_admin={result['is_admin']} (verified in the configured database)."
        )
        print("Existing administrator accounts and developer mappings were not changed.")
        return 0
    if status["account_is_admin"]:
        print("This account already has administrator access; no change is needed.")
        return 0
    if status["administrator_count"]:
        print("An administrator already exists. Use the explicit recovery transfer below; the current admin remains active.")
        try:
            actor_user_id = int(input("Existing administrator user ID: ").strip())
            target_user_id = int(input("Existing target account user ID: ").strip())
        except ValueError:
            print("Administrator setup stopped: user IDs must be positive integers.")
            return 1
        expected = f"PROMOTE USER {target_user_id}"
        actor_password = getpass.getpass("Current administrator password (verification only): ")
        confirmation = input(f"Type {expected} to confirm: ").strip()
        try:
            result = transfer_administrator_access(
                db.DB_PATH,
                actor_user_id=actor_user_id,
                target_user_id=target_user_id,
                actor_password=actor_password,
                confirmation=confirmation,
            )
        except AdminBootstrapError as error:
            print(f"Administrator setup stopped: {error}")
            return 1
        print(
            f"Existing account user_id={result['user_id']} now has administrator privileges; "
            "the current administrator remains active."
        )
        print("No developer mapping or account data was changed.")
        return 0
    if not status["account_exists"] or not status["account_verified"]:
        print("The existing account must exist and be verified before first-admin bootstrap.")
        return 1
    email = input("Existing owner account email: ").strip()
    password = getpass.getpass("Existing account password (verification only): ")
    if input("Type GRANT ADMIN to confirm this account: ").strip() != "GRANT ADMIN":
        print("Cancelled; no database changes were made.")
        return 2
    try:
        result = promote_first_administrator(db.DB_PATH, email, password)
    except AdminBootstrapError as error:
        print(f"Administrator setup stopped: {error}")
        return 1
    state = "already has" if result["already_admin"] else "now has"
    print(f"Verified account {result['name']} ({result['email']}) {state} administrator privileges.")
    print("No developer mapping was created. Sign out and sign back in to refresh the admin navigation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
