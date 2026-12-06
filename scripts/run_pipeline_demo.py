"""Preprocess, train, and print five clearly labelled BugWise demo rankings."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.fetch_eclipse_bugs import generate_synthetic_bugs
from src.app import db
from src.app.pipeline import run_pipeline
from src.bugsim.preprocess import run_preprocessing
from src.bugsim.similarity import build_index
from src.ml.model import train_and_evaluate


def main():
    raw_path = Path("data/raw/sample_bugs.json")
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(generate_synthetic_bugs(2500), indent=2), encoding="utf-8")
    bugs, report, label = run_preprocessing(raw_path)
    bugs.attrs["dataset_label"] = label
    Path("docs/member1").mkdir(parents=True, exist_ok=True)
    Path("docs/member1/preprocessing_report.md").write_text(
        "# Preprocessing Report\n\nDataset label: **" + label + "**.\n\n" +
        "```json\n" + json.dumps(report, indent=2) + "\n```\n", encoding="utf-8")
    build_index(bugs)
    evaluation = train_and_evaluate(bugs)
    db.init_db()
    proposals = [
        {"product": "platform", "component": "ui", "severity": "major", "priority": "p1",
         "title": "Toolbar state is lost after switching workspaces",
         "description": "The UI toolbar state resets after switching workspaces and restarting."},
        {"product": "jdt", "component": "compiler", "severity": "normal", "priority": "p2",
         "title": "Compiler reports a null pointer for a valid generic method",
         "description": "A valid generic method triggers a null pointer in the compiler."},
        {"product": "cdt", "component": "debug", "severity": "major", "priority": "p1",
         "title": "Debugger does not refresh variables after stepping",
         "description": "The debugger variable view remains stale after stepping through code."},
        {"product": "pde", "component": "build", "severity": "minor", "priority": "p3",
         "title": "Build configuration omits a generated resource",
         "description": "A generated resource is missing from the PDE build output."},
        {"product": "equinox", "component": "framework", "severity": "normal", "priority": "p2",
         "title": "Framework service remains active after bundle stop",
         "description": "A framework service is not released after stopping its bundle."},
    ]
    output = []
    for proposal in proposals:
        result = run_pipeline(proposal, top_k=5)
        output.append({"bug": proposal, "recommendations": result["recommendations"],
                       "similar_bugs": result["similar_bugs"]})
    Path("results").mkdir(exist_ok=True)
    Path("results/demo_rankings.json").write_text(json.dumps({
        "dataset_label": label, "note": "Synthetic pipeline demonstration; not real Eclipse model performance.",
        "recommendation_outputs": output,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"dataset_label": label,
                      "evaluated_test_bugs": evaluation["evaluated_bugs"],
                      "demo_outputs": output}, indent=2))


if __name__ == "__main__":
    main()
