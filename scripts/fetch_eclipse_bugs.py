"""Fetch Eclipse Bugzilla data, with a clearly labelled offline synthetic fallback."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


SEED = 42
API = "https://bugs.eclipse.org/bugs/rest/bug"
FIELDS = ["id", "product", "component", "severity", "priority", "summary",
          "creation_time", "last_change_time", "status", "resolution",
          "assigned_to", "dupe_of"]
PRODUCT_COMPONENTS = {
    "Platform": ["UI", "SWT", "Resources", "Debug"],
    "JDT": ["Compiler", "Core", "UI", "APT"],
    "PDE": ["Build", "UI", "Core"],
    "CDT": ["Debug", "Core", "UI", "Managed Build"],
    "Equinox": ["Framework", "Runtime", "Security"],
    "BIRT": ["Engine", "Designer", "Chart"],
}
DEVELOPERS = [
    ("dev-01", "alex.morgan@synthetic.example"), ("dev-02", "sam.chen@synthetic.example"),
    ("dev-03", "jordan.patel@synthetic.example"), ("dev-04", "taylor.ross@synthetic.example"),
    ("dev-05", "casey.kim@synthetic.example"), ("dev-06", "morgan.lee@synthetic.example"),
    ("dev-07", "riley.jones@synthetic.example"), ("dev-08", "jamie.garcia@synthetic.example"),
    ("dev-09", "drew.wilson@synthetic.example"), ("dev-10", "quinn.brown@synthetic.example"),
    ("dev-11", "devon.clark@synthetic.example"), ("dev-12", "skyler.davis@synthetic.example"),
]
ISSUE_TEMPLATES = [
    ("Null pointer when opening {area}", "Opening {area} with a missing preference causes a null pointer exception."),
    ("Improve performance of {area} refresh", "Refresh takes longer than expected when the workspace has many projects."),
    ("Incorrect state after {action}", "After {action}, the {area} view does not reflect the saved state."),
    ("Add support for {action} in {area}", "Please add support for {action}; users currently need a workaround."),
    ("Crash while processing {area} request", "The application crashes while processing a valid {area} request."),
    ("Document behavior of {area}", "The documentation does not explain the expected behavior for {area}."),
    ("Regression in {area} after update", "This worked in the previous release but fails after an update."),
]


def generate_synthetic_bugs(count: int = 2500) -> dict:
    """Deterministic, openly labelled synthetic records for local demonstrations."""
    rng = random.Random(SEED)
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows, prior_ids = [], []
    components = [(p, c) for p, values in PRODUCT_COMPONENTS.items() for c in values]
    component_owners = {
        comp: [i for i in range(len(DEVELOPERS)) if (i + sum(map(ord, comp))) % 5 < 2]
        for _, comp in components
    }
    for i in range(count):
        bug_id = 9_000_000 + i
        product, component = components[i % len(components)]
        template = ISSUE_TEMPLATES[(i // 2) % len(ISSUE_TEMPLATES)]
        area = component.lower()
        action = ["switching perspectives", "saving settings", "restarting", "importing a project"][i % 4]
        title, description = (part.format(area=area, action=action) for part in template)
        if i and i % 71 == 0:
            title = rows[i - 1]["title"]
            description = rows[i - 1]["description"]
        owners = component_owners[component] or list(range(len(DEVELOPERS)))
        weights = [5 if n in owners else 1 for n in range(len(DEVELOPERS))]
        dev_index = rng.choices(range(len(DEVELOPERS)), weights=weights, k=1)[0]
        assignee = DEVELOPERS[dev_index][1]
        status = rng.choices(["RESOLVED", "VERIFIED", "CLOSED", "NEW", "ASSIGNED"],
                             weights=[52, 15, 8, 15, 10], k=1)[0]
        created = start + timedelta(days=rng.randrange(0, 2200), minutes=rng.randrange(1440))
        resolved = created + timedelta(days=rng.randrange(1, 120)) if status in {"RESOLVED", "VERIFIED", "CLOSED"} else None
        dupe = prior_ids[rng.randrange(len(prior_ids))] if prior_ids and i % 83 == 0 else None
        if dupe is not None:
            reference = rows[dupe - 9_000_000]
            product, component = reference["product"], reference["component"]
            title, description, assignee = reference["title"], reference["description"], reference["assignee"]
            status = "RESOLVED"
            resolved = created + timedelta(days=1)
        resolution = "DUPLICATE" if dupe else ("FIXED" if resolved else None)
        row = {
            "bug_id": bug_id, "product": product, "component": component,
            "severity": ["blocker", "critical", "major", "normal", "minor"][i % 5],
            "priority": ["P1", "P2", "P3", "P2"][i % 4],
            "title": title, "description": description,
            "created_at": created.isoformat().replace("+00:00", "Z"),
            "resolved_at": resolved.isoformat().replace("+00:00", "Z") if resolved else None,
            "status": status, "resolution": resolution, "assignee": assignee,
            "dupe_of": dupe, "dataset_label": "SYNTHETIC",
        }
        rows.append(row)
        if resolved and not dupe:
            prior_ids.append(bug_id)
    return {"dataset_label": "SYNTHETIC", "seed": SEED, "bugs": rows}


def fetch_bugs(limit: int | None = None, page_size: int = 500, delay: float = 0.2) -> list[dict]:
    import requests
    session = requests.Session()
    rows, offset = [], 0
    while limit is None or len(rows) < limit:
        batch_limit = min(page_size, limit - len(rows)) if limit else page_size
        response = session.get(API, params={"limit": batch_limit, "offset": offset,
                                           "include_fields": ",".join(FIELDS)}, timeout=30)
        response.raise_for_status()
        batch = response.json().get("bugs", [])
        if not batch:
            break
        # Bugzilla's summary/description comment field is not consistently included.
        # The first available comment is fetched per issue when the API exposes it.
        for bug in batch:
            bug["bug_id"] = int(bug["id"])
            bug["title"] = bug.pop("summary", "")
            bug["assignee"] = bug.pop("assigned_to", None)
            bug["created_at"] = bug.pop("creation_time", None)
            bug["resolved_at"] = bug.pop("last_change_time", None) if bug.get("resolution") else None
            bug["description"] = ""
            try:
                comments = session.get(f"{API}/{bug['bug_id']}/comment", timeout=30).json().get("bugs", {})
                comment_list = comments.get(str(bug["bug_id"]), {}).get("comments", [])
                if comment_list:
                    bug["description"] = comment_list[0].get("text", "")
            except requests.RequestException:
                pass
            time.sleep(delay)
        rows.extend(batch)
        offset += len(batch)
        print(f"Fetched {len(rows)} Eclipse bugs", flush=True)
        if len(batch) < batch_limit:
            break
        time.sleep(delay)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of API records")
    parser.add_argument("--output", default="data/raw/eclipse_bugs.json")
    parser.add_argument("--synthetic-count", type=int, default=2500)
    parser.add_argument("--offline-synthetic", action="store_true",
                        help="Create the documented synthetic pipeline demo without network access")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.offline_synthetic:
        payload = generate_synthetic_bugs(args.synthetic_count)
        output = output.with_name("sample_bugs.json")
    else:
        try:
            rows = fetch_bugs(limit=args.limit)
            payload = {"dataset_label": "ECLIPSE_BUGZILLA", "bugs": rows}
            if not rows:
                raise RuntimeError("Bugzilla API returned no bugs")
        except Exception as error:
            print(f"Eclipse API unavailable ({error}); creating labelled synthetic fallback.")
            payload = generate_synthetic_bugs(args.synthetic_count)
            output = output.with_name("sample_bugs.json")
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(payload['bugs'])} {payload['dataset_label']} records to {output}")


if __name__ == "__main__":
    main()
