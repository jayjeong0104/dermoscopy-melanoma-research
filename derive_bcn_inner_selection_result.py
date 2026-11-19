"""Post-run descriptive report supplement; no inference or study decisions."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "artifacts/bcn_border_20261106"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs = {}

    def bind(path):
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        return path

    def rows(path):
        with bind(path).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def read(path):
        return json.loads(bind(path).read_text(encoding="utf-8"))

    verification = read(STUDY / "final_verification.json")
    assert verification["status"] == "passed" and not verification["issues"]
    groups = {}
    for row in rows(STUDY / "data/model_selection_manifest.csv"):
        assert row["study_role"] == "model_selection"
        key = (row["source"], row["lesion_id"])
        target = int(float(row["melanoma_label"]))
        assert target in (0, 1) and target == int(float(row["target"]))
        assert key not in groups or groups[key] == target
        groups[key] = target
    npos = sum(groups.values())
    nneg = len(groups) - npos
    assert (npos, nneg) == (173, 2296)
    by_source = {}
    for source in sorted({key[0] for key in groups}):
        count = Counter(value for key, value in groups.items() if key[0] == source)
        by_source[source] = {"melanoma": count[1], "non_melanoma": count[0]}

    arms = {}
    paths = {
        "control": ROOT / "artifacts/training_error_study_20261104/seed_42/control",
        "candidate": STUDY / "seed_42/candidate",
    }
    for arm, directory in paths.items():
        selected = read(directory / "selection.json")["selected"]
        assert selected["stage"] == "finetune"
        run_name = Path(selected["checkpoint"]).parent.name
        history = rows(directory / "training" / run_name / "training_finetune.csv")
        row = next(r for r in history if int(r["epoch"]) + 1 == selected["epoch_one_based"])
        sensitivity = float(row["val_lesion_recall"])
        specificity = float(row["val_lesion_specificity"])
        assert specificity == selected["score"]
        tp, tn = round(sensitivity * npos), round(specificity * nneg)
        assert math.isclose(tp / npos, sensitivity, abs_tol=1e-12)
        assert math.isclose(tn / nneg, specificity, abs_tol=1e-12)
        fp, fn = nneg - tn, npos - tp
        precision = tp / (tp + fp)
        assert math.isclose(precision, float(row["val_lesion_precision"]), abs_tol=1e-12)
        arms[arm] = {
            "selected": selected,
            "sensitivity": sensitivity, "specificity": specificity,
            "precision": precision, "accuracy": (tp + tn) / len(groups),
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "pr_auc_average_precision": float(row["val_lesion_pr_auc"]),
            "roc_auc": float(row["val_lesion_roc_auc"]),
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        }

    # Original fitting-only OOF evidence, never calibration/scoring observations.
    audit = rows(ROOT / "artifacts/training_error_study_20261104/audit/audited_lesions.csv")
    bcn_negative = [r for r in audit if r["source"] == "BCN20000" and r["target"] == "0"]
    border_counts = {}
    for high in (True, False):
        subset = [r for r in bcn_negative if (r["high_border_dark"].lower() == "true") == high]
        border_counts["high_border" if high else "other_border"] = {
            "negative_recorded_lesions": len(subset),
            "false_positives": sum(r["false_positive"].lower() == "true" for r in subset),
        }
    total_fp = sum(v["false_positives"] for v in border_counts.values())
    result = {
        "scope": "Descriptive aggregate inner selection results; selected checkpoints and inner operating points use this cohort's labels. Not outer evaluation, independent confirmation, or BCN-specific candidate performance.",
        "new_inference": False, "threshold_calibration_performed": False,
        "bootstrap_performed": False, "replicate_training_performed": False,
        "source_specific_candidate_metrics_available": False,
        "derivation": "Confusion counts reconstructed from exact logged recall/specificity and manifest lesion counts; reconstructed precision checked against logged value. Accuracy and balanced accuracy derived arithmetically. PR-AUC is logged average precision.",
        "cohort": {"melanoma": npos, "non_melanoma": nneg, "grouping": "source,lesion_id", "by_source_support_only": by_source},
        "arms": arms,
        "false_positive_change": arms["candidate"]["FP"] - arms["control"]["FP"],
        "false_positive_relative_change": arms["candidate"]["FP"] / arms["control"]["FP"] - 1,
        "fitting_only_bcn_border_counts": border_counts,
        "fitting_only_bcn_fp_outside_high_border_fraction": border_counts["other_border"]["false_positives"] / total_fp,
        "uncertainty": "Single seed, reused selection data, data-dependent operating points and checkpoint choice. No unbiased improvement estimate or repeat-seed/outer bootstrap interval; original gate rejected candidate.",
        "code_sha256": sha(Path(__file__)), "input_sha256": inputs,
    }
    output = STUDY / "inner_selection_comparison.json"
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output.exists() and output.read_text(encoding="utf-8") != encoded:
        raise ValueError("Preserving existing differing descriptive supplement")
    output.write_text(encoded, encoding="utf-8")
    print(json.dumps({"output": str(output), "sha256": sha(output), "arms": arms, "border_counts": border_counts}, indent=2))


if __name__ == "__main__":
    main()
