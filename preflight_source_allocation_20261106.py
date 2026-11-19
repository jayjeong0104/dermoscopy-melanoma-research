"""Reverify completed references without changing their historical artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from verify_controlled_error_study import Verifier, ROOT


def main():
    output = ROOT / "artifacts/source_allocation_20261106"
    destination = output / "preflight_verification.json"
    if destination.exists():
        raise SystemExit("Preserve the existing preflight record; do not silently overwrite it.")
    prior = ROOT / "artifacts/training_error_study_20261104"
    verifier = Verifier(prior)
    result = verifier.run()
    for name in ("preflight_source_allocation_20261106.py", "verify_controlled_error_study.py"):
        verifier.digest(ROOT / name)
    record = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if not verifier.issues else "failed",
        "scope": "Reverification of the completed clean control, natural reference, source inputs, canonical caches, splits, and prior decisions. No model inference or original image access.",
        "original_study": prior.relative_to(ROOT).as_posix(),
        "original_study_complete_sha256": verifier.digest(prior / "study_complete.json"),
        "checks_performed": verifier.checks,
        "completion_markers_checked": len(verifier.markers),
        "artifact_hashes_checked": len(verifier.hashes),
        "checked_sha256": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): value
            for path, value in sorted(verifier.hashes.items())},
        "completed_seeds": result["completed_seeds"],
        "issues": verifier.issues,
        "limitations": [
            "Historical development predictions were already inspected; cache reuse is not fresh confirmation.",
            "Saved bootstrap configuration and bounds checked; intervals are not independently rerun.",
            "Known patient groups remain incomplete across data sources.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in
        ("status", "checks_performed", "completion_markers_checked", "artifact_hashes_checked", "issues")}, indent=2))
    if verifier.issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
