#!/usr/bin/env python3
"""Generate a PBKDF2 password hash for DEVMATCH_ADMIN_PASSWORD_HASH."""

from __future__ import annotations

import getpass
import hashlib
import secrets

ITERATIONS = 600_000


def main() -> None:
    password = getpass.getpass("Admin password: ")
    confirmation = getpass.getpass("Confirm password: ")
    if not password:
        raise SystemExit("Password cannot be empty.")
    if not secrets.compare_digest(password, confirmation):
        raise SystemExit("Passwords do not match.")

    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    print(f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}")


if __name__ == "__main__":
    main()
