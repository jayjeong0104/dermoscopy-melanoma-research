"""Independent saved-artifact checks; no image access, inference, or threshold tuning."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KEYS = ["source", "lesion_id", "split_group_id", "target"]
ARMS = ["control", "siim", "natural_reference"]
issues, hashes, markers, checks = [], {}, [], Counter()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, detail):
    checks["performed"] += 1
    if not condition:
        issues.append(detail)


def digest(path):
    path = path.resolve()
    if path not in hashes:
        # Hash artifacts only. Never follow an image_path in a table.
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".dcm", ".tiff"}:
            raise ValueError("Refusing to open image bytes in final verification")
        with path.open("rb") as stream:
            hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes[path]


def binding(path, expected, reason):
    check(path.is_file() and digest(path) == expected, reason)


def marker(path):
    if path in markers:
        return
    markers.append(path)
    value = read(path)
    check(bool(value.get("outputs_sha256")), f"Empty completion bindings: {path}")
    for name, expected in value.get("outputs_sha256", {}).items():
        target = (path.parent / name).resolve()
        check(target.is_relative_to(HERE), f"Completion output escaped study: {name}")
        binding(target, expected, f"Completion hash mismatch: {target.relative_to(ROOT)}")
        if target.name.endswith("_complete.json"):
            marker(target)


def metrics(frame, arm, threshold):
    truth = frame.target.to_numpy(dtype=int)
    scores = frame[arm].to_numpy(dtype=float)
    positive, calls = truth == 1, scores >= threshold
    tp, fn = int((positive & calls).sum()), int((positive & ~calls).sum())
    fp, tn = int((~positive & calls).sum()), int((~positive & ~calls).sum())
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {"support": len(frame), "positive_support": tp + fn, "negative_support": tn + fp,
            "true_positives": tp, "false_negatives": fn, "false_positives": fp, "true_negatives": tn,
            "recall": sens, "sensitivity": sens, "specificity": spec,
            "precision": tp / (tp + fp) if tp + fp else None,
            "accuracy": (tp + tn) / len(frame),
            "balanced_accuracy": (sens + spec) / 2 if sens is not None and spec is not None else None,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "pr_auc": float(average_precision_score(truth, scores)) if sens is not None and spec is not None else None,
            "roc_auc": float(roc_auc_score(truth, scores)) if sens is not None and spec is not None else None,
            "brier_score": float(np.mean((truth - scores) ** 2))}


def compare(actual, saved, label):
    for key, value in actual.items():
        other = saved.get(key)
        equal = math.isclose(value, other, rel_tol=1e-10, abs_tol=1e-12) if isinstance(value, float) and isinstance(other, (int, float)) else value == other
        check(equal, f"{label}: mismatch {key}: computed={value!r}, saved={other!r}")


def aligned(frame):
    return frame.sort_values(KEYS).reset_index(drop=True)


def counts(frame):
    return {str(source): {"lesion_ids": len(part), "melanoma_ids": int(part.target.sum()),
                         "split_groups": int(part.split_group_id.nunique())}
            for source, part in frame.groupby("source")}


def gates(candidate, reference):
    a, b = candidate["metrics"], reference["metrics"]
    sources = {}
    for source, value in candidate["by_source"].items():
        prior = reference["by_source"][source]
        source_checks = {
            "source_has_both_classes": value["sensitivity"] is not None and value["specificity"] is not None and prior["sensitivity"] is not None and prior["specificity"] is not None,
            "recall_loss_at_most_3pp": value["sensitivity"] >= prior["sensitivity"] - .03 - 1e-12,
            "extra_false_negatives_at_most_one": value["false_negatives"] <= prior["false_negatives"] + 1,
            "specificity_loss_at_most_3pp": value["specificity"] >= prior["specificity"] - .03 - 1e-12,
        }
        sources[source] = {"checks": source_checks, "passed": all(source_checks.values())}
    primary = {
        "scoring_sensitivity_at_least_95_percent": a["sensitivity"] >= .95,
        "false_positives_reduced_at_least_20_percent": b["false_positives"] > 0 and a["false_positives"] * 10 <= b["false_positives"] * 8,
        "no_additional_total_false_negatives": a["false_negatives"] <= b["false_negatives"],
        "overall_accuracy_strictly_higher": a["accuracy"] > b["accuracy"],
        "balanced_accuracy_strictly_higher": a["balanced_accuracy"] > b["balanced_accuracy"],
        "all_source_regression_limits_pass": all(item["passed"] for item in sources.values()),
    }
    return {"passed": all(primary.values()), "gates": primary, "by_source": sources,
            "false_positive_reduction_fraction": 1 - a["false_positives"] / b["false_positives"]}


def verify_seed(seed, plan):
    pair = HERE / f"seed_{seed}"
    report, policy = read(pair / "report.json"), read(pair / "frozen_operating_policy.json")
    calibration, scoring = [pd.read_csv(pair / f"{role}_scores.csv") for role in ("calibration", "scoring")]
    binding(HERE / "data/calibration_manifest.csv", policy["calibration_manifest_sha256"], "Frozen calibration manifest changed")
    check(policy["target"] == .975 and policy["scored_labels_used"] is False, "Calibration policy changed")
    check(not set(calibration.split_group_id) & set(scoring.split_group_id), "Calibration/scoring group overlap")
    result = {"thresholds": {}, "counts": {}, "calibration": {}, "scoring": {}, "training": {}}
    for role, frame in (("calibration", calibration), ("scoring", scoring)):
        manifest = pd.read_csv(HERE / "data" / f"{'scored' if role == 'scoring' else role}_manifest.csv", low_memory=False)
        expected = manifest[KEYS].drop_duplicates()
        check(not expected.duplicated(["source", "lesion_id"]).any(), f"{role}: inconsistent identity")
        check(aligned(frame)[KEYS].equals(aligned(expected)[KEYS]), f"{role}: changed partition IDs/labels")
        check(not frame.duplicated(["source", "lesion_id"]).any(), f"{role}: duplicate lesions")
        check(np.isfinite(frame[ARMS].to_numpy()).all(), f"{role}: nonfinite score")
        result["counts"][role] = counts(frame)
        for arm in ARMS:
            positive_scores = np.sort(calibration.loc[calibration.target == 1, arm].to_numpy())
            # Highest positive order statistic with at least ceil(.975 * P) detections.
            threshold = float(positive_scores[len(positive_scores) - math.ceil(.975 * len(positive_scores))])
            check(threshold == policy["thresholds"][arm] == report["thresholds"][arm], f"{arm}: frozen threshold mismatch")
            result["thresholds"][arm] = threshold
            current = {"metrics": metrics(frame, arm, threshold), "by_source": {str(s): metrics(g, arm, threshold) for s, g in frame.groupby("source")}}
            compare(current["metrics"], report[role][arm]["metrics"], f"{role}/{arm}/overall")
            for source, values in current["by_source"].items():
                compare(values, report[role][arm]["by_source"][source], f"{role}/{arm}/{source}")
            result[role][arm] = current
            raw_path = HERE / "baseline/natural_canonical_scores.csv" if arm == "natural_reference" else pair / arm / role / "predictions.csv"
            raw = pd.read_csv(raw_path)
            combined = frame.merge(raw[KEYS + ["direct_probability"]], on=KEYS, validate="one_to_one")
            check(len(combined) == len(frame) and np.array_equal(combined[arm], combined.direct_probability), f"{role}/{arm}: saved score changed")
            if arm != "natural_reference":
                inference = read(pair / arm / role / "inference_plan.json")
                selection = read(pair / arm / "selection.json")["selected"]
                check(inference["model_sha256"] == selection["sha256"], f"{role}/{arm}: selected model mismatch")
                check(inference["direct_aggregation"] == "sigmoid_mean_clipped_logit" and inference["views"] == 1, f"{role}/{arm}: inference policy mismatch")
                images = pd.read_csv(pair / arm / role / "image_predictions.csv")
                image_keys = ["source", "image_id", "lesion_id", "split_group_id", "target", "sha256"]
                check(images.sort_values(["source", "image_id"])[image_keys].reset_index(drop=True).equals(manifest.sort_values(["source", "image_id"])[image_keys].reset_index(drop=True)), f"{role}/{arm}: image score identities changed")
                probabilities = np.clip(images.direct_probability.to_numpy(dtype=np.float32), 1e-6, 1 - 1e-6)
                images["logit"] = np.log(probabilities / (1 - probabilities))
                means = images.groupby(["source", "lesion_id"], sort=True).logit.mean()
                aggregate = (1 / (1 + np.exp(-means))).rename("recomputed")
                merge = raw.merge(aggregate, on=["source", "lesion_id"], validate="one_to_one")
                error = float(np.max(np.abs(merge.direct_probability - merge.recomputed)))
                check(error <= 3e-7, f"{role}/{arm}: canonical aggregation changed, max difference {error}")
    decisions = pd.read_csv(pair / "scored_decisions.csv")
    for arm in ARMS:
        actual = aligned(decisions[decisions.arm == arm])
        expected = aligned(scoring)
        check(actual[KEYS].equals(expected[KEYS]), f"{arm}: decision identities differ")
        check(np.array_equal(actual.prediction, (expected[arm] >= policy["thresholds"][arm]).astype(int)), f"{arm}: saved decisions differ")
    compared = {reference: gates(result["scoring"]["siim"], result["scoring"][reference]) for reference in ("control", "natural_reference")}
    for reference, values in compared.items():
        check(values["gates"] == report["comparisons"][reference]["gates"], f"{reference}: primary gates differ")
        check(values["passed"] == report["comparisons"][reference]["passed"], f"{reference}: pass differs")
        for source, detail in values["by_source"].items():
            check(detail["checks"] == report["comparisons"][reference]["by_source"][source]["checks"], f"{reference}/{source}: gates differ")
    result["comparisons"] = compared
    result["pilot_success"] = all(v["passed"] for v in compared.values())
    check(result["pilot_success"] == report["pilot_success"], "Pilot gate result differs")
    initializations, configurations = [], []
    for arm in ("control", "siim"):
        run = next((pair / arm / "training").glob("run_*"))
        cfg = read(run / "run_config.json")
        configurations.append(cfg)
        initializations.append(read(run / "model_initialization.json"))
        check(cfg["weights"] == "imagenet" and cfg["warm_start_model"] is None and cfg["resume_run_dir"] is None, f"{arm}: initialization not fresh ImageNet")
        check(cfg["test_fold"] == 0 and cfg["validation_fold"] == 5 and cfg["finalization_mode"] == "none", f"{arm}: protected partition handling changed")
        exposure = read(run / "sampling_exposure_consumed.json")
        sampling = read(HERE / "policies" / f"{arm}_{seed}.json")
        train = pd.read_csv(run / "train_split.csv", low_memory=False)
        labels = {(row.source, row.image_id): int(row.target) for row in train.itertuples()}
        scheduled = Counter()
        for stage in sampling["stages"].values():
            for index in stage["draw_indices"]:
                image = sampling["images"][index]
                scheduled[(image["source"], labels[(image["source"], image["image_id"])] )] += 1
        observed = {(row["source"], row["target"]): row["draws"] for row in exposure["class_source"]}
        check(scheduled == observed, f"{arm}: consumed exposure differs from schedule")
        budgets = [read(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")]
        total = {key: sum(b[key] for b in budgets) for key in ("image_draws", "microbatches", "optimizer_updates", "nominal_optimizer_updates", "optimizer_update_shortfall")}
        check(total["image_draws"] == exposure["draws"] == sum(scheduled.values()) == plan["budget_per_run"]["image_draws"], f"{arm}: draw budget differs")
        check(total["microbatches"] == 6000 and total["optimizer_updates"] == 1499 and total["nominal_optimizer_updates"] == 1500, f"{arm}: optimizer budget differs from completed record")
        history = pd.read_csv(run / "training_history.csv")
        for stage, budget in zip(("head", "finetune"), budgets):
            part = history[history.stage == stage]
            check(len(part) == budget["epochs"] and part.iloc[-1].consumed_train_microbatches == budget["microbatches"] and part.iloc[-1].applied_optimizer_updates == budget["optimizer_updates"], f"{arm}/{stage}: training history budget differs")
        selection = read(pair / arm / "selection.json")["selected"]
        index = int(np.argmax(history.val_operating_score.to_numpy()))
        selected = history.iloc[index]
        check(selected.stage == selection["stage"] and int(selected.epoch) + 1 == selection["epoch_one_based"] and math.isclose(selected.val_operating_score, selection["score"], abs_tol=1e-12), f"{arm}: checkpoint did not maximize selection metric")
        result["training"][arm] = {**total, "class_source_draws": [{"source": key[0], "target": key[1], "draws": n} for key, n in sorted(scheduled.items())], "initialization_sha256": initializations[-1]["sha256"], "selected": {k:selection[k] for k in ("stage", "epoch_one_based", "score", "sha256")}}
    check(initializations[0] == initializations[1] == read(pair / "matched_initialization.json")["initialization"], "Initial model variables differ")
    allowed = {"manifest", "output_root", "sampling_policy_file", "sampling_policy_file_sha256"}
    check({k:v for k,v in configurations[0].items() if k not in allowed} == {k:v for k,v in configurations[1].items() if k not in allowed}, "Matched configuration changed beyond intervention paths")
    return result


def main():
    if not (HERE / "study_complete.json").exists():
        raise SystemExit("Study not complete; no results verified yet")
    marker(HERE / "study_complete.json")
    for path in HERE.rglob("*_complete.json"):
        marker(path)
    plan = read(HERE / "experiment_plan.json")
    for name, expected in plan["input_sha256"].items():
        binding(ROOT / name, expected, f"Frozen input changed: {name}")
    for name, expected in plan["code_sha256"].items():
        binding(ROOT / name, expected, f"Frozen source changed: {name}")
        binding(HERE / "code_snapshot" / name, expected, f"Frozen code snapshot changed: {name}")
    preparation = read(HERE / "data/preparation_plan.json")
    for name, value in preparation["inputs"].items():
        binding(Path(value["path"]), value["sha256"], f"Original metadata changed: {name}")
    completion = read(HERE / "study_result.json")
    seeds = [int(seed) for seed in completion["completed_seeds"]]
    results = {str(seed): verify_seed(seed, plan) for seed in seeds}
    repeat_authorized = results["42"]["pilot_success"]
    check(seeds == ([42, 137, 314] if repeat_authorized else [42]), "Completed seeds violate preregistered repeat rule")
    if not repeat_authorized:
        check(completion["decision"].get("accepted") is False, "Failed pilot accepted")
        check(not (HERE / "seed_137").exists() and not (HERE / "seed_314").exists(), "Unauthorized repeat outputs exist")
    digest(HERE / "study_complete.json")
    result = {"verified_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if not issues else "failed",
              "scope": "Independent recomputation from saved artifact tables only; no training, image bytes, protected cohort predictions, or threshold tuning.",
              "checks_performed": checks["performed"], "completion_markers_checked": len(markers),
              "artifact_hashes_checked": len(hashes),
              "checked_sha256": {str(path.relative_to(ROOT)): value for path, value in sorted(hashes.items())},
              "completed_seeds": seeds, "repeats_authorized_by_recomputed_primary_gates": repeat_authorized,
              "seeds": results, "issues": issues,
              "limits": ["Point metrics, source gates and frozen empirical calibration independently recomputed; bootstrap intervals not independently rerun.", "Recorded optimizer counters and consumption evidence checked; gradients not replayed.", "Known identities do not establish complete clinical independence. Reused development evaluation remains development evidence."]}
    (HERE / "final_verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "checks_performed", "completion_markers_checked", "artifact_hashes_checked", "completed_seeds", "repeats_authorized_by_recomputed_primary_gates", "issues")}, indent=2))


if __name__ == "__main__":
    main()
