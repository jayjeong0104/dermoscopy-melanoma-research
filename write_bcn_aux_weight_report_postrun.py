"""Post-run reporting repair: alias the verified gradient limitations key in memory.

The frozen renderer expects `limits`; the completed diagnostic saved `limitations`.
No scientific source, input, result, threshold, gate or checkpoint is changed.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import write_bcn_aux_weight_report as frozen

ROOT = Path(__file__).resolve().parent
FAILURE_NAME = "attempt_1_frozen_renderer_failure.json"


def verify_frozen_sources(bundle):
    for name, expected in bundle["plan"]["code_sha256"].items():
        if frozen.file_hash(ROOT / name) != expected or frozen.file_hash(bundle["study"] / "code_snapshot" / name) != expected:
            raise ValueError("Frozen source or snapshot changed: " + name)


def adapted_bundle(bundle):
    gradient = bundle["gradient"]
    if "limits" in gradient or not isinstance(gradient.get("limitations"), list) or not gradient["limitations"]:
        raise ValueError("Unexpected diagnostic schema; only the observed limitations-key repair is permitted.")
    if not all(isinstance(value, str) for value in gradient["limitations"]):
        raise ValueError("Diagnostic limitations must remain strings.")
    result = deepcopy(bundle)
    result["gradient"]["limits"] = deepcopy(gradient["limitations"])
    return result


def record_frozen_failure(bundle):
    directory = bundle["study"] / "report_attempts"; directory.mkdir(exist_ok=True)
    destination = directory / FAILURE_NAME
    expected = {"frozen_renderer_sha256": frozen.file_hash(Path(frozen.__file__)),
        "final_verification_sha256": frozen.file_hash(bundle["study"] / "final_verification.json"),
        "error_type": "KeyError", "error_argument": "limits", "report_written": False,
        "scientific_artifacts_changed": False}
    if destination.exists():
        previous = frozen.read_json(destination)
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing reporting-failure record differs and is preserved.")
        return destination
    try:
        frozen.render(bundle)
    except KeyError as error:
        if error.args != ("limits",): raise
        evidence = {**expected, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Reproduces the initial frozen-renderer failure before report writing against unchanged independently verified evidence.",
            "traceback": traceback.format_exc(), "evidence_sha256": bundle["evidence_sha256"]}
    else:
        raise ValueError("Frozen renderer no longer reproduces the expected failure; stop this narrow repair.")
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return destination


def write_report(study=frozen.DEFAULT_STUDY, destination=frozen.DEFAULT_REPORT):
    study, destination = Path(study).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(ROOT) or destination.suffix.lower() != ".md":
        raise ValueError("Report destination must be Markdown inside archive.")
    bundle = frozen.load_evidence(study); verify_frozen_sources(bundle)
    failure = record_frozen_failure(bundle)
    adjusted = adapted_bundle(bundle)
    text = frozen.render(adjusted)
    note = ("Reporting note: the frozen renderer initially failed because it expected the gradient key `limits`, "
        "while the completed diagnostic saved `limitations`. A separate post-run adapter aliases that key only "
        "in memory. Frozen sources, raw evidence, metrics, evaluation rules and the rejection decision are unchanged. "
        + frozen.file_link("Retained failed reporting attempt", failure) + ".")
    first, rest = text.split("\n", 1); encoded = (first + "\n\n" + note + "\n" + rest).encode("utf-8")
    verify_frozen_sources(bundle)
    if destination.exists() and destination.read_bytes() != encoded:
        raise ValueError("Existing differing report is preserved.")
    provenance = {"report_path": str(destination), "report_sha256": hashlib.sha256(encoded).hexdigest(),
        "frozen_renderer_path": str(Path(frozen.__file__).resolve()),
        "frozen_renderer_sha256": frozen.file_hash(Path(frozen.__file__)),
        "postrun_adapter_path": str(Path(__file__).resolve()), "postrun_adapter_sha256": frozen.file_hash(Path(__file__)),
        "postrun_test_sha256": frozen.file_hash(ROOT / "test_write_bcn_aux_weight_report_postrun.py"),
        "failed_attempt_path": str(failure), "failed_attempt_sha256": frozen.file_hash(failure),
        "repair": "Deep-copy verified bundle; alias gradient.limits to unchanged gradient.limitations for frozen rendering only.",
        "frozen_source_files_checked_unchanged": len(bundle["plan"]["code_sha256"]),
        "scientific_artifacts_changed": False, "metrics_rules_or_decision_changed": False,
        "evidence_sha256": bundle["evidence_sha256"], "independent_verification_passed": True,
        "publication_or_promotion": False, "clinical_confirmation": False,
        "unscored_seeds": bundle["result"]["unscored_seeds"], "bootstrap_independently_rerun_by_renderer": False,
        "descriptive_inner_results": {str(seed): {arm: frozen.inner_metrics(record, bundle["support"])
            for arm, record in pair["arms"].items()} for seed, pair in bundle["pairs"].items()}}
    test_record = study / "report_attempts/postrun_test_verification.json"
    if test_record.exists():
        tested = frozen.read_json(test_record)
        if (tested.get("passed") is not True or tested.get("adapter_sha256") != provenance["postrun_adapter_sha256"]
                or tested.get("test_sha256") != provenance["postrun_test_sha256"]):
            raise ValueError("Post-run reporting test record is stale or failed.")
        provenance["postrun_test_verification_sha256"] = frozen.file_hash(test_record)
    path = study / "report_provenance.json"
    if path.exists() and frozen.read_json(path) != provenance:
        raise ValueError("Existing differing report provenance is preserved.")
    destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(encoded)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=frozen.DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=frozen.DEFAULT_REPORT)
    args = parser.parse_args(); value = write_report(args.study, args.report)
    print(json.dumps({key: value[key] for key in ("report_path", "report_sha256", "frozen_source_files_checked_unchanged", "unscored_seeds")}, indent=2))
