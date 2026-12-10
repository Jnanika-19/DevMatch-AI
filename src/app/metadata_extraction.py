"""Conservative metadata extraction for new bug reports.

Only explicit metadata labels or exact matches against known project metadata
are promoted into model inputs. Uncertain values remain ``unknown``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable


SEVERITIES = ("blocker", "critical", "enhancement", "major", "minor", "normal", "trivial")
PRIORITIES = ("P1", "P2", "P3", "P4", "P5")
CATEGORIES = ("build", "crash", "data loss", "installation", "memory", "performance", "security", "ui")
_LABELS = re.compile(
    r"^\s*(product|component|severity|priority|category)\s*[:=]\s*(.*?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_TECHNICAL_TERM = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9_$]*(?:Exception|Error)|"
    r"[A-Z][A-Za-z0-9_$]*[A-Z][A-Za-z0-9_$]*|"
    r"[A-Z]{2,}-\d+|(?:HTTP|SQLSTATE|errno)\s*[:#]?\s*\d+)\b"
)
_JDT_PRODUCT_ALIASES = {"eclipse jdt", "eclipse java development tools", "java development tools"}


def _distinct(values: Iterable[str]) -> list[str]:
    unique: dict[str, str] = {}
    for value in values:
        cleaned = " ".join(str(value).split())
        if cleaned:
            unique.setdefault(cleaned.casefold(), cleaned)
    return sorted(unique.values(), key=lambda value: (value.casefold(), value))


def _field_labels(text: str) -> dict[str, list[str]]:
    fields: dict[str, list[str]] = {}
    for match in _LABELS.finditer(text):
        name = match.group(1).casefold()
        value = " ".join(match.group(2).split())
        if value:
            fields.setdefault(name, []).append(value)
    return fields


def _resolve_value(
    text: str,
    labels: dict[str, list[str]],
    field: str,
    allowed_values: Iterable[str],
    *,
    allow_unlabelled: bool = True,
) -> dict[str, str]:
    allowed = _distinct(allowed_values)
    by_casefold = {value.casefold(): value for value in allowed}
    explicit = labels.get(field, [])
    if explicit:
        matched = {by_casefold[value.casefold()] for value in explicit if value.casefold() in by_casefold}
        if field == "product" and "jdt" in by_casefold:
            # Accept only complete, recognized Eclipse JDT names. A label such as
            # "Eclipse JDT fork" remains unsupported rather than being guessed.
            jdt_labels = {
                value for value in explicit
                if value.casefold() in _JDT_PRODUCT_ALIASES
                or value.casefold() == "jdt"
            }
            if jdt_labels:
                matched.add(by_casefold["jdt"])
                if len(jdt_labels) == len(explicit):
                    return {
                        "value": by_casefold["jdt"], "source": "automatically_detected",
                        "basis": "recognized_product_alias", "confidence": 0.98,
                        "evidence": f"Explicit {field} label: {explicit[0]}",
                        "requires_confirmation": False,
                    }
        if len(matched) == 1 and all(value.casefold() in by_casefold for value in explicit):
            return {
                "value": next(iter(matched)), "source": "automatically_detected",
                "basis": "explicit_label", "confidence": 0.98,
                "evidence": f"Explicit {field} label: {explicit[0]}",
                "requires_confirmation": False,
            }
        return {
            "value": "unknown", "source": "not_available",
            "basis": "unsupported_or_ambiguous_label", "confidence": 0.0,
            "evidence": "The report contains an unsupported or conflicting label.",
            "requires_confirmation": True,
        }

    if not allow_unlabelled:
        return {
            "value": "unknown", "source": "not_available", "basis": "no_explicit_label",
            "confidence": 0.0, "evidence": "No explicit field label was found.",
            "requires_confirmation": True,
        }

    matches: set[str] = set()
    for value in allowed:
        pattern = rf"(?<![\w]){re.escape(value)}(?![\w])"
        if re.search(pattern, text, re.IGNORECASE):
            matches.add(value)
    if len(matches) == 1:
        matched = next(iter(matches))
        return {
            "value": matched, "source": "automatically_detected", "basis": "unique_known_term",
            "confidence": 0.72, "evidence": f"Found the known value '{matched}' in report text.",
            "requires_confirmation": True,
        }
    basis = "ambiguous_known_terms" if matches else "no_supported_evidence"
    evidence = (
        "Multiple known values appear in the report."
        if matches else "No supported value was found in the report."
    )
    return {
        "value": "unknown", "source": "not_available", "basis": basis,
        "confidence": 0.0, "evidence": evidence, "requires_confirmation": True,
    }


def extract_bug_metadata(
    title: str,
    description: str,
    *,
    products: Iterable[str] = (),
    components: Iterable[str] = (),
) -> dict:
    """Extract only supported fields and return provenance for user review."""
    products = _distinct(products)
    components = _distinct(components)
    normalized_title = " ".join(str(title or "").split())
    normalized_description = "\n".join(
        " ".join(line.split()) for line in str(description or "").splitlines()
    )
    text = f"{normalized_title}\n{normalized_description}"
    labels = _field_labels(text)

    fields = {
        "product": _resolve_value(text, labels, "product", products),
        "component": _resolve_value(text, labels, "component", components),
        "severity": _resolve_value(text, labels, "severity", SEVERITIES, allow_unlabelled=False),
        "priority": _resolve_value(text, labels, "priority", PRIORITIES, allow_unlabelled=False),
        "category": _resolve_value(text, labels, "category", CATEGORIES, allow_unlabelled=False),
    }
    technical_terms = list(dict.fromkeys(match.group(0) for match in _TECHNICAL_TERM.finditer(text)))[:12]
    return {
        "fields": fields,
        "technical_terms": technical_terms,
        "timestamp": {"value": "server_generated_on_submission", "source": "automatic"},
        "not_created_from_text": ["assignee", "resolved_at", "resolution"],
        "options": {"products": _distinct(products), "components": _distinct(components)},
    }
