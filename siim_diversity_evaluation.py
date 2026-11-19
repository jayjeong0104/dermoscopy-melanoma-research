"""CPU-only, fixed-protocol SIIM diversity evaluation; no file or image access."""
from __future__ import annotations

import numpy as np
import pandas as pd

from development_evaluation import confusion_metrics, fit_recall_threshold

VERSION = "siim_diversity_separate_calibration_v1"
KEYS = ["source", "lesion_id", "split_group_id", "target"]
ARMS = ("control", "siim", "natural_reference")
REFERENCES = ("control", "natural_reference")
CALIBRATION_RECALL = .975
SCORING_RECALL = .95
REPEAT_SEEDS = (42, 137, 314)
LIMITATIONS = [
    "Original validation has been reused in development; the natural checkpoint was selected on it.",
    "A 97.5% empirical calibration target does not guarantee 95% scoring or population sensitivity.",
    "Group bootstrap refits thresholds but conditions on fitted models; it omits training variability and development selection.",
    "Patient grouping is limited by available identities; DERM image IDs are lesion proxies.",
    "No independent confirmation or automatic model promotion is established.",
]


def _validate(calibration, scoring):
    partitions = []
    for name, original in (("calibration", calibration), ("scoring", scoring)):
        frame = original.copy().reset_index(drop=True)
        required = KEYS + list(ARMS)
        if not set(required).issubset(frame):
            raise ValueError(f"Missing {name} columns: {sorted(set(required) - set(frame))}")
        if frame.empty or frame[required].isna().any().any():
            raise ValueError(f"Empty or missing {name} identities/scores.")
        if frame.duplicated(["source", "lesion_id"]).any():
            raise ValueError(f"Duplicate {name} lesion IDs.")
        if set(frame.target.unique()) != {0, 1}:
            raise ValueError(f"Both binary classes are required in {name}.")
        for column in ARMS:
            scores = frame[column].to_numpy(dtype=float)
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError(f"Invalid {name} {column} probabilities.")
        # Stable bootstrap draws under row-order changes.
        partitions.append(frame.sort_values(["source", "lesion_id"]).reset_index(drop=True))
    calibration, scoring = partitions
    if set(calibration.split_group_id) & set(scoring.split_group_id):
        raise ValueError("A split group crosses calibration and scoring.")
    if set(zip(calibration.source, calibration.lesion_id)) & set(zip(scoring.source, scoring.lesion_id)):
        raise ValueError("A lesion crosses calibration and scoring.")
    if set(calibration.source) != set(scoring.source):
        raise ValueError("Calibration and scoring source coverage differs.")
    return calibration, scoring


def _slices(frame, scores, decisions):
    result = {"metrics": confusion_metrics(frame.target, decisions, scores), "by_source": {}}
    for source, indices in frame.groupby("source", sort=True).indices.items():
        result["by_source"][str(source)] = confusion_metrics(
            frame.target.to_numpy()[indices], decisions[indices], scores[indices])
    if "diagnosis" in frame:
        result["by_diagnosis"] = {str(label): confusion_metrics(
            frame.target.to_numpy()[indices], decisions[indices], scores[indices])
            for label, indices in frame.groupby("diagnosis", sort=True, dropna=False).indices.items()}
    return result


def _paired_gates(candidate, reference):
    current, baseline = candidate["metrics"], reference["metrics"]
    source_checks = {}
    for source, values in candidate["by_source"].items():
        before = reference["by_source"][source]
        evaluable = all(values[key] is not None and before[key] is not None
            for key in ("sensitivity", "specificity"))
        checks = {
            "source_has_both_classes": evaluable,
            "recall_loss_at_most_3pp": bool(evaluable and values["sensitivity"] >= before["sensitivity"] - .03 - 1e-12),
            "extra_false_negatives_at_most_one": values["false_negatives"] - before["false_negatives"] <= 1,
            "specificity_loss_at_most_3pp": bool(evaluable and values["specificity"] >= before["specificity"] - .03 - 1e-12),
        }
        source_checks[source] = {"checks": checks, "passed": all(checks.values()),
            "false_negative_change": values["false_negatives"] - before["false_negatives"],
            "sensitivity_change": values["sensitivity"] - before["sensitivity"] if evaluable else None,
            "specificity_change": values["specificity"] - before["specificity"] if evaluable else None}
    gates = {
        "scoring_sensitivity_at_least_95_percent": current["sensitivity"] >= SCORING_RECALL,
        "false_positives_reduced_at_least_20_percent": baseline["false_positives"] > 0
            and 10 * current["false_positives"] <= 8 * baseline["false_positives"],
        "no_additional_total_false_negatives": current["false_negatives"] <= baseline["false_negatives"],
        "overall_accuracy_strictly_higher": current["accuracy"] > baseline["accuracy"],
        "balanced_accuracy_strictly_higher": current["balanced_accuracy"] > baseline["balanced_accuracy"],
        "all_source_regression_limits_pass": all(item["passed"] for item in source_checks.values()),
    }
    return {"passed": all(gates.values()), "gates": gates, "by_source": source_checks,
        "false_positive_reduction_fraction": 1 - current["false_positives"] / baseline["false_positives"]
            if baseline["false_positives"] else None}


def _basic(truth, calls):
    positive = truth == 1
    tp, fn = int((positive & calls).sum()), int((positive & ~calls).sum())
    fp, tn = int((~positive & calls).sum()), int((~positive & ~calls).sum())
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "accuracy": (tp + tn) / len(truth),
        "balanced_accuracy": .5 * (tp / (tp + fn) + tn / (tn + fp)), "false_positives": fp}


def _bootstrap(calibration, scoring, replicates, seed):
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 1:
        raise ValueError("Bootstrap replicates must be a positive integer.")
    rng = np.random.default_rng(seed)
    group_rows = [list(frame.groupby("split_group_id", sort=True).indices.values())
        for frame in (calibration, scoring)]
    labels = [frame.target.to_numpy(dtype=int) for frame in (calibration, scoring)]
    probabilities = [frame[list(ARMS)].to_numpy(dtype=float) for frame in (calibration, scoring)]
    distributions = {reference: {metric: [] for metric in
        ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change", "false_positive_reduction_fraction")}
        for reference in REFERENCES}
    invalid = 0
    for _ in range(replicates):
        indices = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
            for groups in group_rows]
        targets = [values[index] for values, index in zip(labels, indices)]
        if any(len(np.unique(values)) != 2 for values in targets):
            invalid += 1
            continue
        results = {}
        for column, arm in enumerate(ARMS):
            threshold = fit_recall_threshold(targets[0], probabilities[0][indices[0], column], CALIBRATION_RECALL)
            results[arm] = _basic(targets[1], probabilities[1][indices[1], column] >= threshold)
        for reference in REFERENCES:
            for metric in ("sensitivity", "specificity", "accuracy", "balanced_accuracy"):
                distributions[reference][metric + "_change"].append(results["siim"][metric] - results[reference][metric])
            fp = results[reference]["false_positives"]
            if fp:
                distributions[reference]["false_positive_reduction_fraction"].append(1 - results["siim"]["false_positives"] / fp)
    summaries = {reference: {metric: {"lower_95": float(np.quantile(values, .025)) if values else None,
        "upper_95": float(np.quantile(values, .975)) if values else None, "valid_replicates": len(values)}
        for metric, values in metrics.items()} for reference, metrics in distributions.items()}
    return {"seed": seed, "requested_replicates": replicates, "invalid_single_class_replicates": invalid,
        "method": "Paired group bootstrap; calibration and scoring groups resampled separately; thresholds refitted at 97.5% within every replicate.",
        "conditional_on_fitted_models": True, "comparisons": summaries}


def evaluate_siim_study(calibration_frame, scoring_frame, *, bootstrap_replicates=2000, bootstrap_seed=20261104):
    """Return JSON-safe report and scored lesion decisions under the frozen policy."""
    calibration, scoring = _validate(calibration_frame, scoring_frame)
    thresholds, calibrated, results, decisions = {}, {}, {}, []
    for arm in ARMS:
        values = calibration[arm].to_numpy(dtype=float)
        threshold = fit_recall_threshold(calibration.target, values, CALIBRATION_RECALL)
        thresholds[arm] = threshold
        calibrated[arm] = _slices(calibration, values, values >= threshold)
        values = scoring[arm].to_numpy(dtype=float)
        calls = values >= threshold
        results[arm] = _slices(scoring, values, calls)
        detail = scoring[KEYS + (["diagnosis"] if "diagnosis" in scoring else [])].copy()
        detail["arm"], detail["score"], detail["threshold"], detail["prediction"] = arm, values, threshold, calls.astype(int)
        decisions.append(detail)
    comparisons = {reference: _paired_gates(results["siim"], results[reference]) for reference in REFERENCES}
    uncertainty = _bootstrap(calibration, scoring, bootstrap_replicates, bootstrap_seed)
    report = {"policy_version": VERSION, "calibration_recall_target": CALIBRATION_RECALL,
        "scoring_sensitivity_target": SCORING_RECALL, "fixed_score": "canonical direct-head lesion probability, without blend or temperature search",
        "thresholds": thresholds, "calibration": calibrated, "scoring": results, "comparisons": comparisons,
        "pilot_success": all(item["passed"] for item in comparisons.values()), "bootstrap": uncertainty,
        "automatic_promotion": False, "independent_confirmation": False, "limitations": LIMITATIONS.copy()}
    return report, pd.concat(decisions, ignore_index=True)


def summarize_repeats(reports):
    """Summarize exactly seeds 42/137/314; caller must bind each report to its run."""
    if set(reports) != set(REPEAT_SEEDS):
        raise ValueError("Repeat summary requires exactly training seeds 42, 137, and 314.")
    for report in reports.values():
        if report.get("policy_version") != VERSION or report.get("calibration_recall_target") != CALIBRATION_RECALL:
            raise ValueError("Cannot combine differing evaluation protocols.")
    comparisons = {}
    for reference in REFERENCES:
        per_seed = [reports[seed]["comparisons"][reference] for seed in REPEAT_SEEDS]
        reductions = [item["false_positive_reduction_fraction"] for item in per_seed]
        checks = {
            "every_seed_sensitivity_and_source_limits": all(item["gates"]["scoring_sensitivity_at_least_95_percent"]
                and item["gates"]["all_source_regression_limits_pass"] for item in per_seed),
            "every_seed_no_extra_misses_and_higher_accuracies": all(item["gates"]["no_additional_total_false_negatives"]
                and item["gates"]["overall_accuracy_strictly_higher"] and item["gates"]["balanced_accuracy_strictly_higher"] for item in per_seed),
            "mean_paired_false_positive_reduction_at_least_20_percent": all(value is not None for value in reductions)
                and float(np.mean(reductions)) >= .20 - 1e-12,
            "every_seed_bootstrap_specificity_lower_bound_positive": all(
                report["bootstrap"]["comparisons"][reference]["specificity_change"]["lower_95"] is not None
                and report["bootstrap"]["comparisons"][reference]["specificity_change"]["lower_95"] > 0
                for report in reports.values()),
        }
        comparisons[reference] = {"checks": checks, "passed": all(checks.values()),
            "mean_paired_false_positive_reduction": float(np.mean(reductions)) if all(value is not None for value in reductions) else None}
    return {"training_seeds": list(REPEAT_SEEDS), "pilot_authorized_repeats": bool(reports[42]["pilot_success"]),
        "robust_development_success": bool(reports[42]["pilot_success"] and all(item["passed"] for item in comparisons.values())),
        "comparisons": comparisons, "independent_confirmation": False, "automatic_promotion": False,
        "uncertainty_interpretation": "Per-seed paired bootstrap bounds must each exclude zero; seeds are not pooled as independent copies of the same patients."}
