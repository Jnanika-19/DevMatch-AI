"""Read-only live workload snapshots for the verified JDT developer roster."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import re
from threading import Lock
import time
from typing import Any

import requests

from src.app.jdt_registry import load_default_jdt_registry


BUGZILLA_REST_URL = "https://bugs.eclipse.org/bugs/rest"
JDT_PRODUCT = "JDT"
WORKLOAD_SOURCE = "Eclipse Bugzilla REST API (legacy)"
ACTIVITY_UNAVAILABLE_EXPLANATION = (
    "A Bugzilla last_change_time for an assigned JDT bug could not be verified."
)
REQUEST_TIMEOUT_SECONDS = 12
BUG_PAGE_SIZE = 500
CACHE_TTL_SECONDS = 15 * 60
FAILURE_CACHE_TTL_SECONDS = 30
LOW_MAX_OPEN_BUGS = 4
MEDIUM_MAX_OPEN_BUGS = 9

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_cache_lock = Lock()
_cached_snapshot: dict[str, Any] | None = None
_cache_expires_at = 0.0


class BugzillaUnavailable(RuntimeError):
    """Raised when Bugzilla does not provide a complete, verifiable response."""


class BugzillaRateLimited(BugzillaUnavailable):
    """Raised when Bugzilla responds with a rate-limit status."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _email_key(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    return normalized if _EMAIL_PATTERN.fullmatch(normalized) else None


def _content_type(response: requests.Response) -> str:
    headers = getattr(response, "headers", {})
    value = headers.get("Content-Type", "") if hasattr(headers, "get") else ""
    return str(value).split(";", 1)[0].strip().lower() or "unknown content type"


def _request_json(path: str, params: list[tuple[str, object]]) -> dict[str, Any]:
    try:
        response = requests.get(
            f"{BUGZILLA_REST_URL}/{path.lstrip('/')}",
            params=params,
            headers={"Accept": "application/json"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        raise BugzillaUnavailable(
            "Could not connect to the live Eclipse Bugzilla REST API "
            f"({type(error).__name__}). Check Eclipse service availability and retry "
            "Refresh after the live REST API is restored. Counts remain unavailable."
        ) from error

    content_type = _content_type(response)
    if response.status_code == 429:
        raise BugzillaRateLimited(
            "Eclipse Bugzilla REST API returned HTTP 429 (rate-limited). Wait for the "
            "short retry window, then use Refresh again; counts remain unavailable."
        )
    try:
        response.raise_for_status()
    except requests.RequestException as error:
        archive_note = (
            " A static archive is not current workload data."
            if "html" in content_type
            else ""
        )
        raise BugzillaUnavailable(
            f"Eclipse Bugzilla REST API returned HTTP {response.status_code} "
            f"({content_type}). Check Eclipse service availability and retry Refresh "
            f"when the live REST API is available; counts remain unavailable.{archive_note}"
        ) from error

    if "json" not in content_type:
        raise BugzillaUnavailable(
            f"Eclipse Bugzilla REST API returned HTTP {response.status_code} with "
            f"{content_type}, not JSON. This response cannot verify current assignments. "
            "Check Eclipse service availability and retry Refresh after the live REST "
            "API is restored; a static archive is not current workload data."
        )

    try:
        payload = response.json()
    except (ValueError, requests.exceptions.JSONDecodeError) as error:
        raise BugzillaUnavailable(
            f"Eclipse Bugzilla REST API declared {content_type} but returned invalid "
            "JSON. Current assignments cannot be verified. Check Eclipse service "
            "availability and retry Refresh after the live REST API is restored."
        ) from error
    if not isinstance(payload, dict):
        raise BugzillaUnavailable(
            "Eclipse Bugzilla returned an invalid response; live workload data has not been verified."
        )
    return payload


def _verify_product() -> None:
    payload = _request_json(f"product/{JDT_PRODUCT}", [])
    products = payload.get("products")
    if not isinstance(products, list) or not any(
        isinstance(product, dict) and product.get("name") == JDT_PRODUCT
        for product in products
    ):
        raise BugzillaUnavailable(
            "The Eclipse Bugzilla JDT product could not be verified; workload data is unavailable."
        )


def _verify_users(
    roster_emails: tuple[str, ...],
) -> tuple[set[str], dict[str, str]]:
    params = [("names", email) for email in roster_emails]
    payload = _request_json("user", params)
    users = payload.get("users")
    if not isinstance(users, list):
        raise BugzillaUnavailable(
            "Eclipse Bugzilla did not return verifiable developer identities."
        )

    matched: set[str] = set()
    login_to_email: dict[str, str] = {}
    ambiguous: set[str] = set()
    for user in users:
        if not isinstance(user, dict):
            continue
        login = user.get("name")
        login_key = _email_key(login)
        reported_email = user.get("email")
        if isinstance(reported_email, str) and reported_email.strip():
            email_key = _email_key(reported_email)
        else:
            # Public Bugzilla user responses may omit email. In that case only
            # an exact email-shaped login is accepted; display names are never used.
            email_key = login_key
        if email_key not in roster_emails:
            continue
        if email_key in matched:
            ambiguous.add(email_key)
            continue
        matched.add(email_key)
        if login_key:
            login_to_email[login_key] = email_key

    matched.difference_update(ambiguous)
    login_to_email = {
        login: email
        for login, email in login_to_email.items()
        if email not in ambiguous
    }
    return matched, login_to_email


def _fetch_bugs(emails: tuple[str, ...]) -> list[dict[str, Any]]:
    bugs: list[dict[str, Any]] = []
    seen_bug_ids: set[int] = set()
    seen_page_signatures: set[tuple[str, ...]] = set()
    offset = 0
    while True:
        params: list[tuple[str, object]] = [
            ("product", JDT_PRODUCT),
            *[("assigned_to", email) for email in emails],
            ("resolution", ""),
            (
                "include_fields",
                "id,product,assigned_to,assigned_to_detail,status,resolution,is_open,last_change_time",
            ),
            ("limit", BUG_PAGE_SIZE),
            ("offset", offset),
        ]
        payload = _request_json("bug", params)
        if payload.get("faults"):
            raise BugzillaUnavailable(
                "Eclipse Bugzilla reported a bug-search fault; workload data is unavailable."
            )
        page = payload.get("bugs")
        if not isinstance(page, list) or any(not isinstance(bug, dict) for bug in page):
            raise BugzillaUnavailable(
                "Eclipse Bugzilla returned incomplete bug data; workload data is unavailable."
            )
        if not page:
            return bugs
        signature = tuple(str(bug.get("id")) for bug in page)
        if signature in seen_page_signatures:
            raise BugzillaUnavailable(
                "Eclipse Bugzilla repeated a page during pagination; workload data is unavailable."
            )
        seen_page_signatures.add(signature)
        for bug in page:
            bug_id = bug.get("id")
            if isinstance(bug_id, int) and not isinstance(bug_id, bool):
                if bug_id in seen_bug_ids:
                    raise BugzillaUnavailable(
                        "Eclipse Bugzilla repeated bug records during pagination; workload data is unavailable."
                    )
                seen_bug_ids.add(bug_id)
        bugs.extend(page)
        offset += len(page)


def _count_open_bugs(
    bugs: list[dict[str, Any]],
    roster_emails: tuple[str, ...],
    login_to_email: dict[str, str],
) -> dict[str, int]:
    allowed = set(roster_emails)
    ids_by_email: dict[str, set[int]] = {email: set() for email in roster_emails}
    owner_by_bug_id: dict[int, str] = {}
    for bug in bugs:
        if bug.get("product") != JDT_PRODUCT:
            raise BugzillaUnavailable(
                "Eclipse Bugzilla returned a bug outside the requested JDT product."
            )
        status = bug.get("status")
        resolution = bug.get("resolution")
        is_open = bug.get("is_open")
        if not isinstance(status, str) or not status.strip():
            raise BugzillaUnavailable(
                "Eclipse Bugzilla omitted a bug status; workload data is unavailable."
            )
        if not isinstance(resolution, str) or not isinstance(is_open, bool):
            raise BugzillaUnavailable(
                "Eclipse Bugzilla omitted open/resolution fields; workload data is unavailable."
            )

        assignee_detail = bug.get("assigned_to_detail")
        email = (
            _email_key(assignee_detail.get("email"))
            if isinstance(assignee_detail, dict)
            else None
        )
        if email is None:
            email = login_to_email.get(_email_key(bug.get("assigned_to")) or "")
        if email not in allowed:
            raise BugzillaUnavailable(
                "Eclipse Bugzilla returned an assignment without a verifiable roster email."
            )

        bug_id = bug.get("id")
        if isinstance(bug_id, bool) or not isinstance(bug_id, int) or bug_id <= 0:
            raise BugzillaUnavailable(
                "Eclipse Bugzilla returned a bug without a valid ID."
            )
        previous_owner = owner_by_bug_id.get(bug_id)
        if previous_owner is not None:
            reason = (
                "conflicting assignees"
                if previous_owner != email
                else "duplicate bug records"
            )
            raise BugzillaUnavailable(
                f"Eclipse Bugzilla returned {reason}; workload data is unavailable."
            )
        owner_by_bug_id[bug_id] = email
        if is_open is True and not resolution.strip():
            ids_by_email[email].add(bug_id)
    return {email: len(bug_ids) for email, bug_ids in ids_by_email.items()}


def _latest_assigned_bug_updates(
    bugs: list[dict[str, Any]],
    roster_emails: tuple[str, ...],
    login_to_email: dict[str, str],
) -> dict[str, str]:
    """Return latest valid Bugzilla update time per exact verified roster email."""
    allowed = set(roster_emails)
    latest: dict[str, datetime] = {}
    for bug in bugs:
        assignee_detail = bug.get("assigned_to_detail")
        email = (
            _email_key(assignee_detail.get("email"))
            if isinstance(assignee_detail, dict)
            else None
        )
        if email is None:
            email = login_to_email.get(_email_key(bug.get("assigned_to")) or "")
        if email not in allowed:
            continue
        raw_timestamp = bug.get("last_change_time")
        if not isinstance(raw_timestamp, str) or not raw_timestamp.strip():
            continue
        try:
            parsed = datetime.fromisoformat(raw_timestamp.strip().replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            continue
        parsed = parsed.astimezone(timezone.utc)
        if parsed > latest.get(email, datetime.min.replace(tzinfo=timezone.utc)):
            latest[email] = parsed
    return {email: _utc_iso(timestamp) for email, timestamp in latest.items()}


def _workload_status(open_bug_count: int) -> str:
    if open_bug_count <= LOW_MAX_OPEN_BUGS:
        return "Low"
    if open_bug_count <= MEDIUM_MAX_OPEN_BUGS:
        return "Medium"
    return "High"


def _unavailable_item(developer_id: str, explanation: str) -> dict[str, Any]:
    return {
        "developer_id": developer_id,
        "open_bug_count": None,
        "status": "Unavailable",
        "explanation": explanation,
        "last_updated": None,
        "last_verified_activity_at": None,
        "recent_activity_status": "unavailable",
        "recent_activity_explanation": ACTIVITY_UNAVAILABLE_EXPLANATION,
    }


def _build_snapshot(registry_ids: tuple[str, ...]) -> dict[str, Any]:
    checked_at = _utc_iso(_utc_now())
    email_ids = {developer_id: _email_key(developer_id) for developer_id in registry_ids}
    email_values = list(email_ids.values())
    duplicate_emails = {
        email for email in email_values if email and email_values.count(email) > 1
    }
    valid_emails = tuple(
        sorted(
            {
                email
                for email in email_ids.values()
                if email is not None and email not in duplicate_emails
            }
        )
    )
    items_by_id: dict[str, dict[str, Any]] = {}
    for developer_id, email in email_ids.items():
        if email is None:
            items_by_id[developer_id] = _unavailable_item(
                developer_id,
                "The verified JDT roster does not contain a valid email identity for this developer.",
            )
        elif email in duplicate_emails:
            items_by_id[developer_id] = _unavailable_item(
                developer_id,
                "The JDT roster contains an ambiguous duplicate email identity.",
            )

    if not valid_emails:
        return {
            "source": WORKLOAD_SOURCE,
            "verification_status": "partial",
            "last_checked_at": checked_at,
            "last_updated": None,
            "cache_ttl_seconds": CACHE_TTL_SECONDS,
            "thresholds": {
                "low_max_open_bugs": LOW_MAX_OPEN_BUGS,
                "medium_max_open_bugs": MEDIUM_MAX_OPEN_BUGS,
                "high_min_open_bugs": MEDIUM_MAX_OPEN_BUGS + 1,
            },
            "items": [items_by_id[item] for item in registry_ids],
        }

    _verify_product()
    matched_emails, login_to_email = _verify_users(valid_emails)
    missing = set(valid_emails) - matched_emails
    for developer_id, email in email_ids.items():
        if email in missing:
            items_by_id[developer_id] = _unavailable_item(
                developer_id,
                "This roster email could not be matched to a visible Eclipse Bugzilla user.",
            )

    counts: dict[str, int] = {}
    latest_updates: dict[str, str] = {}
    if matched_emails:
        bugs = _fetch_bugs(tuple(sorted(matched_emails)))
        counts = _count_open_bugs(bugs, tuple(sorted(matched_emails)), login_to_email)
        latest_updates = _latest_assigned_bug_updates(
            bugs, tuple(sorted(matched_emails)), login_to_email
        )

    updated_at = _utc_iso(_utc_now())
    for developer_id, email in email_ids.items():
        if email is None or email in duplicate_emails or email in missing:
            continue
        count = counts[email]
        items_by_id[developer_id] = {
            "developer_id": developer_id,
            "open_bug_count": count,
            "status": _workload_status(count),
            "explanation": None,
            "last_updated": updated_at,
            "last_verified_activity_at": latest_updates.get(email),
            "recent_activity_status": "verified" if email in latest_updates else "unavailable",
            "activity_source": "Eclipse Bugzilla last_change_time" if email in latest_updates else None,
            "recent_activity_explanation": (
                "Latest update timestamp from an assigned, unresolved JDT bug; not personal activity."
                if email in latest_updates
                else ACTIVITY_UNAVAILABLE_EXPLANATION
            ),
        }

    return {
        "source": WORKLOAD_SOURCE,
        "verification_status": (
            "verified"
            if not missing
            and all(item.get("status") != "Unavailable" for item in items_by_id.values())
            else "partial"
        ),
        "last_checked_at": updated_at,
        "last_updated": updated_at if matched_emails else None,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "thresholds": {
            "low_max_open_bugs": LOW_MAX_OPEN_BUGS,
            "medium_max_open_bugs": MEDIUM_MAX_OPEN_BUGS,
            "high_min_open_bugs": MEDIUM_MAX_OPEN_BUGS + 1,
        },
        "items": [items_by_id[item] for item in registry_ids],
    }


def _unavailable_snapshot(
    registry_ids: tuple[str, ...],
    explanation: str,
) -> dict[str, Any]:
    checked_at = _utc_iso(_utc_now())
    return {
        "source": WORKLOAD_SOURCE,
        "verification_status": "unverified",
        "last_checked_at": checked_at,
        "last_updated": None,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "thresholds": {
            "low_max_open_bugs": LOW_MAX_OPEN_BUGS,
            "medium_max_open_bugs": MEDIUM_MAX_OPEN_BUGS,
            "high_min_open_bugs": MEDIUM_MAX_OPEN_BUGS + 1,
        },
        "items": [
            _unavailable_item(developer_id, explanation)
            for developer_id in registry_ids
        ],
    }


def get_jdt_workload(*, force_refresh: bool = False) -> dict[str, Any]:
    """Return a cached JDT workload snapshot or safely refresh from Bugzilla."""
    global _cached_snapshot, _cache_expires_at

    registry = load_default_jdt_registry()
    registry_ids = registry.candidate_developer_ids
    with _cache_lock:
        now = time.monotonic()
        if (
            not force_refresh
            and _cached_snapshot is not None
            and now < _cache_expires_at
        ):
            return deepcopy(_cached_snapshot)

        try:
            snapshot = _build_snapshot(registry_ids)
            ttl = CACHE_TTL_SECONDS
        except BugzillaRateLimited as error:
            snapshot = _unavailable_snapshot(registry_ids, str(error))
            ttl = FAILURE_CACHE_TTL_SECONDS
        except BugzillaUnavailable as error:
            snapshot = _unavailable_snapshot(registry_ids, str(error))
            ttl = FAILURE_CACHE_TTL_SECONDS

        _cached_snapshot = snapshot
        _cache_expires_at = time.monotonic() + ttl
        return deepcopy(snapshot)
