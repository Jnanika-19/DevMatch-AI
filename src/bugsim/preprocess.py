"""Normalize bug snapshots, preserve distinct history rows, and persist clean data."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from src.app.db import connect, init_db

FIELDS = ["bug_id", "product", "component", "severity", "priority", "title",
          "description", "created_at", "resolved_at", "status", "resolution",
          "assignee", "dupe_of"]
ALIASES = {
    "bug_id": ("bug_id", "id", "ID"), "product": ("product", "Product"),
    "component": ("component", "Component"), "severity": ("severity", "Severity"),
    "priority": ("priority", "Priority"), "title": ("title", "summary", "Summary"),
    "description": ("description", "Description"),
    "created_at": ("created_at", "creation_time", "Creation time", "report_time"),
    "resolved_at": ("resolved_at", "resolution_time", "resolved_time"),
    "status": ("status", "Status"), "resolution": ("resolution", "Resolution"),
    "assignee": ("assignee", "assigned_to", "Assigned to", "owner"),
    "dupe_of": ("dupe_of", "Dupe of"),
}
_LONG_LINE = re.compile(r"(?:^\s*at\s+\S+\(|Traceback \(most recent call last\)|\bException\b|\bError:\s)", re.I)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def clean_text(value: object) -> str:
    parser = _TextExtractor()
    parser.feed(str(value or ""))
    text = " ".join(parser.parts)
    lines = [line.strip() for line in text.splitlines()
             if not (len(line) > 300 and _LONG_LINE.search(line))]
    return re.sub(r"\s+", " ", " ".join(lines)).strip().lower()


def _first(record: dict, field: str, default=None):
    for key in ALIASES[field]:
        if key in record:
            return record[key]
    return default


def _utc(value) -> str | None:
    if value in (None, "", "null"):
        return None
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.isoformat().replace("+00:00", "Z")


def normalize_record(record: dict) -> dict:
    raw_id = _first(record, "bug_id")
    if raw_id in (None, ""):
        raise ValueError("A bug record is missing its bug ID")
    try:
        bug_id = int(raw_id)
    except (TypeError, ValueError) as exc:
        digits = re.search(r"\d+", str(raw_id))
        if not digits:
            raise ValueError(f"Bug ID must contain an integer: {raw_id!r}") from exc
        bug_id = int(digits.group())
    product = str(_first(record, "product", "unknown") or "unknown").strip().casefold()
    component = str(_first(record, "component", "unknown") or "unknown").strip().casefold()
    status = str(_first(record, "status", "unknown") or "unknown").strip().upper()
    resolution = _first(record, "resolution")
    dupe = _first(record, "dupe_of")
    try:
        dupe = int(dupe) if dupe not in (None, "", "null") else None
    except (TypeError, ValueError):
        dupe = None
    return {
        "bug_id": bug_id, "product": product, "component": component,
        "severity": str(_first(record, "severity", "unknown") or "unknown").strip().casefold(),
        "priority": str(_first(record, "priority", "unknown") or "unknown").strip().casefold(),
        "title": clean_text(_first(record, "title", "")),
        "description": clean_text(_first(record, "description", "")),
        "created_at": _utc(_first(record, "created_at")),
        "resolved_at": _utc(_first(record, "resolved_at")),
        "status": status, "resolution": str(resolution).strip().upper() if resolution else None,
        "assignee": str(_first(record, "assignee") or "").strip() or None,
        "dupe_of": dupe,
    }


def read_raw(path: str | Path) -> tuple[list[dict], str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload, "UNKNOWN"
    return payload.get("bugs", []), payload.get("dataset_label", "UNKNOWN")


def preprocess_records(records: list[dict]) -> tuple[pd.DataFrame, dict]:
    rows_before = len(records)
    normalized, invalid = [], 0
    for record in records:
        try:
            normalized.append(normalize_record(record))
        except ValueError:
            invalid += 1
    before_dedup = len(normalized)
    frame = pd.DataFrame(normalized, columns=FIELDS)
    if not frame.empty:
        frame = frame.drop_duplicates(subset=FIELDS, keep="first").reset_index(drop=True)
    report = {
        "rows_before": rows_before, "invalid_rows_removed": invalid,
        "rows_after_normalization": before_dedup,
        "exact_duplicates_removed": before_dedup - len(frame),
        "rows_after": len(frame), "distinct_bug_ids": int(frame["bug_id"].nunique()) if len(frame) else 0,
        "history_rows_preserved": int(len(frame) - frame["bug_id"].nunique()) if len(frame) else 0,
        "statuses": dict(Counter(frame["status"])) if len(frame) else {},
        "created_at_missing": int(frame["created_at"].isna().sum()) if len(frame) else 0,
    }
    return frame, report


def persist_processed(frame: pd.DataFrame, parquet_path="data/processed/bugs.parquet",
                      db_path=None) -> None:
    Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(parquet_path, index=False)
    except ImportError:
        # Preserve the full normalized rows in an explicit CSV when no Parquet engine is installed.
        csv_path = Path(parquet_path).with_suffix(".csv")
        frame.to_csv(csv_path, index=False)
    init_db(db_path)
    # Shared bugs table is a current snapshot keyed by bug_id; raw/Parquet retain history.
    latest = frame.drop_duplicates(subset="bug_id", keep="last")
    with connect(db_path) as db:
        db.executemany("""INSERT INTO bugs
            (bug_id, product, component, severity, priority, title, description,
             created_at, resolved_at, status, resolution, assignee, dupe_of)
            VALUES (:bug_id, :product, :component, :severity, :priority, :title,
                    :description, :created_at, :resolved_at, :status, :resolution,
                    :assignee, :dupe_of)
            ON CONFLICT(bug_id) DO UPDATE SET
             product=excluded.product, component=excluded.component,
             severity=excluded.severity, priority=excluded.priority,
             title=excluded.title, description=excluded.description,
             created_at=excluded.created_at, resolved_at=excluded.resolved_at,
             status=excluded.status, resolution=excluded.resolution,
             assignee=excluded.assignee, dupe_of=excluded.dupe_of""",
            latest.to_dict(orient="records"))


def run_preprocessing(input_path: str | Path) -> tuple[pd.DataFrame, dict, str]:
    records, label = read_raw(input_path)
    frame, report = preprocess_records(records)
    report["dataset_label"] = label
    persist_processed(frame)
    frame.attrs["dataset_label"] = label
    return frame, report, label
