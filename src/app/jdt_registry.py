"""Read-only roster and verified-history profiles for Member 2's JDT model."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "jdt_phase4" / "combined_linear_svm.joblib"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "data" / "processed" / "jdt_known_entry_train.csv"
VERIFIED_JDT_ROSTER_SIZE = 79
REQUIRED_HISTORY_COLUMNS = frozenset(
    {"developer_id", "component", "created_at", "assignment_time", "label_type"}
)


class JdtRegistryError(ValueError):
    """Raised when the saved model roster and verified history disagree."""


@dataclass(frozen=True)
class JdtDeveloperProfile:
    """Training-only profile; no synthetic/application history is included."""

    developer_id: str
    verified_assignment_count: int
    component_assignment_counts: Mapping[str, int]
    first_assignment_time: str
    last_assignment_time: str


@dataclass(frozen=True)
class JdtDeveloperRegistry:
    """Immutable projection of the Phase 4 candidate roster and its train history."""

    candidate_developer_ids: tuple[str, ...]
    profiles: Mapping[str, JdtDeveloperProfile]
    training_history_rows: int
    training_history_latest_assignment: str

    @classmethod
    def from_resources(
        cls,
        model_artifact: Mapping[str, Any],
        history: pd.DataFrame,
        *,
        expected_roster_size: int = VERIFIED_JDT_ROSTER_SIZE,
    ) -> "JdtDeveloperRegistry":
        """Validate in-memory resources and derive profiles from verified rows only."""
        if not isinstance(model_artifact, Mapping):
            raise JdtRegistryError("Phase 4 model artifact must be a mapping.")
        raw_roster = model_artifact.get("candidate_developer_ids")
        if not isinstance(raw_roster, (list, tuple)):
            raise JdtRegistryError(
                "Phase 4 model artifact must contain candidate_developer_ids as a list."
            )
        if not isinstance(history, pd.DataFrame):
            raise JdtRegistryError("JDT training history must be a pandas DataFrame.")

        roster: list[str] = []
        for developer_id in raw_roster:
            if not isinstance(developer_id, str) or not developer_id.strip():
                raise JdtRegistryError("Model roster IDs must be nonempty strings.")
            roster.append(developer_id.strip())
        if len(roster) != len(set(roster)):
            raise JdtRegistryError("Phase 4 model roster contains duplicate developer IDs.")
        if len(roster) != expected_roster_size:
            raise JdtRegistryError(
                f"Expected {expected_roster_size} verified JDT model developers; "
                f"found {len(roster)}."
            )

        missing_columns = REQUIRED_HISTORY_COLUMNS - set(history.columns)
        if missing_columns:
            raise JdtRegistryError(
                f"JDT training history is missing columns: {sorted(missing_columns)}"
            )
        if history.empty:
            raise JdtRegistryError("JDT training history is empty.")

        labels = set(history["label_type"].astype(str))
        if labels != {"known_entry"}:
            raise JdtRegistryError(
                "JDT profiles require known_entry training rows only; "
                f"found label types: {sorted(labels)}"
            )
        if history["developer_id"].isna().any() or history["component"].isna().any():
            raise JdtRegistryError("JDT training history has missing developer or component values.")

        history_ids = set(history["developer_id"].astype(str).str.strip())
        roster_ids = set(roster)
        if history_ids != roster_ids:
            raise JdtRegistryError(
                "Phase 4 roster and verified training-history IDs differ: "
                f"roster_only={sorted(roster_ids - history_ids)}, "
                f"history_only={sorted(history_ids - roster_ids)}"
            )

        created = pd.to_datetime(history["created_at"], utc=True, errors="coerce")
        assigned = pd.to_datetime(history["assignment_time"], utc=True, errors="coerce")
        if created.isna().any() or assigned.isna().any():
            raise JdtRegistryError(
                "Every verified JDT history row must have valid creation and assignment timestamps."
            )

        component_counts: dict[str, Counter[str]] = defaultdict(Counter)
        assignment_times: dict[str, list[pd.Timestamp]] = defaultdict(list)
        for developer_id, component, assignment_time in zip(
            history["developer_id"].astype(str).str.strip(),
            history["component"].astype(str).str.strip(),
            assigned,
            strict=True,
        ):
            if not developer_id or not component:
                raise JdtRegistryError("Developer IDs and components must be nonempty.")
            component_counts[developer_id][component] += 1
            assignment_times[developer_id].append(pd.Timestamp(assignment_time))

        profiles: dict[str, JdtDeveloperProfile] = {}
        for developer_id in sorted(roster_ids):
            times = assignment_times[developer_id]
            component_profile = MappingProxyType(dict(sorted(component_counts[developer_id].items())))
            profiles[developer_id] = JdtDeveloperProfile(
                developer_id=developer_id,
                verified_assignment_count=len(times),
                component_assignment_counts=component_profile,
                first_assignment_time=min(times).isoformat(),
                last_assignment_time=max(times).isoformat(),
            )

        latest_assignment = max(assigned).isoformat()
        return cls(
            candidate_developer_ids=tuple(sorted(roster_ids)),
            profiles=MappingProxyType(profiles),
            training_history_rows=len(history),
            training_history_latest_assignment=latest_assignment,
        )


@lru_cache(maxsize=1)
def load_default_jdt_registry() -> JdtDeveloperRegistry:
    """Load the saved Phase 4 roster and train-only history without modifying them."""
    for path in (DEFAULT_MODEL_PATH, DEFAULT_HISTORY_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required JDT registry input is missing: {path}")
    model_artifact = joblib.load(DEFAULT_MODEL_PATH)
    history = pd.read_csv(DEFAULT_HISTORY_PATH, keep_default_na=False)
    return JdtDeveloperRegistry.from_resources(model_artifact, history)
