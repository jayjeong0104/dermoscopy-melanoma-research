"""Verify saved baseline evidence without image decoding, inference, or training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from checkpoint_lesion_scores import load_checkpoint_scores
from compare_model_runs import file_hash
from development_evaluation import confusion_metrics

ROOT = Path(__file__).resolve().parent
NATURAL = ROOT / "artifacts/natural_lesion_20261006"
RUN = NATURAL / "training/run_20261006_174318"
FEATURES = ROOT / "artifacts/progress_review_20261007/natural_features"
COMPARISON = ROOT / "artifacts/progress_review_20261007/natural_comparison_v2"
KEYS = ["source", "lesion_id", "split_group_id", "target"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_marker(directory, marker_name="complete.json"):
    marker = read_json(directory / marker_name)
    records = []
    for name, expected in marker["outputs_sha256"].items():
        path = directory / name.replace("\\", "/")
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Output binding escapes directory: {name}")
        actual = file_hash(path)
        if actual != expected:
            raise ValueError(f"Changed completed artifact: {path}")
        records.append({"file": path.relative_to(ROOT).as_posix(), "sha256": actual})
    return records


def verify(output):
    bindings = verify_marker(NATURAL) + verify_marker(COMPARISON)
    bindings += verify_marker(FEATURES, "val_complete.json")
    config = read_json(RUN / "run_config.json")
    plan = read_json(NATURAL / "experiment_plan.json")
    for name, expected in plan["code_sha256"].items():
        path = NATURAL / "code_snapshot" / name
        if file_hash(path) != expected:
            raise ValueError(f"Training source snapshot changed: {name}")
        bindings.append({"file": path.relative_to(ROOT).as_posix(), "sha256": expected})
    for original, expected in plan["input_sha256"].items():
        relative = original.replace("\\", "/").split("/archive/", 1)[1]
        path = ROOT / relative
        if not path.resolve().is_relative_to(ROOT) or file_hash(path) != expected:
            raise ValueError(f"Training input changed: {relative}")
        bindings.append({"file": relative, "sha256": expected})
    if config["weights"] != "imagenet" or config["warm_start_model"] is not None:
        raise ValueError("The expected clean baseline has a different initialization.")

    reconstructed = load_checkpoint_scores(FEATURES, RUN, split="val")
    stored = pd.read_csv(COMPARISON / "development_scores.csv")
    aligned = reconstructed.merge(stored[KEYS + ["natural_saved"]], on=KEYS,
        how="outer", validate="one_to_one", indicator=True)
    if not aligned._merge.eq("both").all():
        raise ValueError("Historical comparison identities differ from the checkpoint cache.")
    actual = aligned.direct_probability.to_numpy(dtype="float32")
    expected = aligned.natural_saved.to_numpy(dtype="float32")
    if not np.array_equal(actual, expected):
        raise ValueError("Historical natural scores differ from canonical reconstruction.")
    decisions = pd.read_csv(COMPARISON / "development_decisions.csv")
    decisions = decisions[decisions.candidate.eq("natural_saved")]
    paired = stored[KEYS].merge(decisions, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError("Historical decision identities differ from stored scores.")
    metrics = confusion_metrics(decisions.target, decisions.prediction, decisions.probability)
    historical = read_json(COMPARISON / "development_report.json")["results"]["natural_saved"]
    for key in ("true_positives", "false_negatives", "false_positives", "true_negatives"):
        if metrics[key] != historical["metrics"][key]:
            raise ValueError(f"Historical confusion mismatch: {key}")

    history = pd.read_csv(RUN / "training_finetune.csv")
    selected = history.loc[history.val_lesion_pr_auc.idxmax()]
    if int(selected.epoch) != 10 or selected.val_lesion_direct_weight != 1.0:
        raise ValueError("The recorded baseline selection differs from the expected recipe.")
    inventory = []
    for path in sorted((ROOT / "artifacts").rglob("run_config.json")):
        if "siim_diversity_20261104" in path.parts:
            continue  # This new study is not a historical baseline candidate.
        entry = read_json(path)
        inventory.append({"run": path.parent.relative_to(ROOT).as_posix(),
            "run_config_sha256": file_hash(path), "initialization": entry.get("weights"),
            "project_warm_start": bool(entry.get("warm_start_model")),
            "has_best_finetune_checkpoint": (path.parent / "best_finetune_model.keras").is_file()})
    later_runs = [row["run"] for row in inventory
        if Path(row["run"]).name.startswith("run_") and Path(row["run"]).name > RUN.name]
    if later_runs:
        raise ValueError(f"Newer historical runs need review before baseline selection: {later_runs}")
    completed = []
    for path in sorted((ROOT / "artifacts").rglob("complete.json")):
        if "siim_diversity_20261104" in path.parts:
            continue
        marker = read_json(path)
        completed.append({"directory": path.parent.relative_to(ROOT).as_posix(),
            "completion_marker_sha256": file_hash(path), "completed_at": marker.get("completed_at"),
            "bound_output_count": len(marker.get("outputs_sha256", {}))})
    released = read_json(ROOT / "publication/dermoscopy-melanoma-research/models/model_manifest.json")
    report = {
        "review_date": "2026-11-04", "scope": "Saved metadata, model byte hashes, and existing validation score caches only.",
        "image_decoding": False, "model_inference": False, "training": False,
        "protected_test_handling": "Only the existing test_split.csv byte hash is checked against completion; no test labels, scores, or images are evaluated.",
        "baseline_run": RUN.relative_to(ROOT).as_posix(), "completed_at": read_json(NATURAL / "complete.json")["completed_at"],
        "checkpoint_sha256": file_hash(RUN / "best_finetune_model.keras"),
        "selected_finetune_epoch_one_based": int(selected.epoch) + 1,
        "selection": "Maximum logged validation lesion AP; already selected on reused validation.",
        "recipe": {"image_size": 300, "metadata": "unknown", "views": 1,
            "mixed_precision": "mixed_float16", "direct_weight": 1.0,
            "direct_aggregation": "sigmoid(mean(logit(clip(image probabilities, 1e-6, 1-1e-6))))",
            "temperature_scaling": "none in canonical development comparison",
            "historical_calibration": "Five source/target-stratified group folds, seed 20261006, 95% recall target; fold-specific thresholds.",
            "new_study_calibration": "Must use the new frozen protocol; do not transfer historical thresholds or compare unmatched counts."},
        "canonical_scores_bitwise_equal_after_float32_csv_roundtrip": True,
        "historical_matched_metrics": historical["metrics"], "historical_source_metrics": historical["by_source"],
        "released_v0_1": {"model_id": released["model_id"], "checkpoint_sha256": released["checkpoint_sha256"],
            "same_as_current_baseline": False, "interpretation": "Archived contaminated local lineage; not the clean development reference."},
        "latest_recorded_image_training_baseline_confirmed": not later_runs,
        "independent_confirmation_cohort_established": False,
        "cohort_limitations": ["Original validation has repeatedly informed development and natural-checkpoint selection.",
            "Original test and PH2/DERM/HIBA have historical exposure or reuse; no untouched independent cohort is established by records.",
            "SIIM rows are training-only; patient IDs are not linked globally across sources.",
            "HAM/BCN lack complete patient identity; DERM image IDs serve as lesion proxies."],
        "run_inventory": inventory, "completed_experiment_inventory": completed,
        "verified_artifact_bindings": bindings,
        "reviews_sha256": {name: file_hash(ROOT / name) for name in
            ("PIPELINE_REVIEW_20261005.md", "PIPELINE_REVIEW_20261006.md", "PIPELINE_REVIEW_20261007.md")},
    }
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination = output / "baseline_verification.json"
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise ValueError("Refusing to replace different existing baseline verification.")
    destination.write_text(payload, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/siim_diversity_20261104/baseline")
    args = parser.parse_args()
    verified = verify(args.output)
    print(json.dumps({"baseline": verified["baseline_run"],
        "verified_hash_bindings": len(verified["verified_artifact_bindings"]),
        "canonical_scores_match": True, "later_runs": False}))
