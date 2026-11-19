"""Render the completed audit and controlled experiment from verified local artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from artifact_io import atomic_output
from compare_model_runs import file_hash
from controlled_error_study import OUTPUT, ARMS, evaluate_candidate, verify_marker
from foundation_common import ROOT, fingerprint, save_json
from write_siim_diversity_report import local_path, table, percent, number, matrix, interval

DEFAULT_REPORT = ROOT / "CONTROLLED_ERROR_STUDY_20261104.md"
LABELS = {"control": "Matched control", "candidate": "Capped hard negatives", "natural_reference": "Natural reference"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_equivalent(actual, expected, location="report"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Recomputed report keys differ at {location}.")
        for key in expected:
            assert_equivalent(actual[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Recomputed report list differs at {location}.")
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_equivalent(a, e, f"{location}[{index}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not np.isclose(actual, expected, rtol=0, atol=1e-12):
            raise ValueError(f"Recomputed metric differs at {location}.")
    elif actual != expected:
        raise ValueError(f"Recomputed value differs at {location}.")


def audit_denominator_context(audit, lesions=None):
    """Keep error volume separate from prevalence and conditional error rate."""
    totals = audit["metrics_descriptive"]
    total_negative, total_fp = int(totals["negative_ids"]), int(totals["false_positive"])
    diagnoses = audit["by_diagnosis"]
    selected_negative = sum(int(diagnoses[name]["negative_ids"]) for name in ("NV", "BKL"))
    selected_fp = sum(int(diagnoses[name]["false_positive"]) for name in ("NV", "BKL"))

    def summarize(negative, fp, selected_negative, selected_fp):
        other_negative, other_fp = negative - selected_negative, fp - selected_fp
        if (negative <= 0 or fp < 0 or not 0 <= selected_fp <= selected_negative <= negative
                or not 0 <= other_fp <= other_negative):
            raise ValueError("Inconsistent training-audit error denominators.")
        return {"negative_ids": negative, "false_positives": fp,
            "selected_negative_ids": selected_negative, "selected_false_positives": selected_fp,
            "selected_negative_share": selected_negative / negative,
            "selected_false_positive_share": selected_fp / fp if fp else None,
            "selected_false_positive_rate": selected_fp / selected_negative if selected_negative else None,
            "other_negative_ids": other_negative, "other_false_positives": other_fp,
            "other_false_positive_rate": other_fp / other_negative if other_negative else None}

    result = summarize(total_negative, total_fp, selected_negative, selected_fp)
    gate = audit["hard_negative_gate"]
    if (gate["eligible_lookalike_false_positive_count"] != selected_fp
            or gate["false_positive_count"] != total_fp):
        raise ValueError("Audit gate counts disagree with saved diagnosis denominators.")
    result["by_diagnosis"] = [{"diagnosis": name, "negative_ids": int(diagnoses[name]["negative_ids"]),
        "false_positives": int(diagnoses[name]["false_positive"]),
        "false_positive_rate": diagnoses[name]["false_positive"] / diagnoses[name]["negative_ids"]
            if diagnoses[name]["negative_ids"] else None} for name in ("NV", "BKL")]
    result["by_source"] = []
    if lesions is not None:
        required = {"source", "lesion_id", "target", "diagnosis", "false_positive"}
        if (not required <= set(lesions) or lesions.duplicated(["source", "lesion_id"]).any()
                or not lesions.target.isin([0, 1]).all() or not lesions.false_positive.isin([True, False]).all()):
            raise ValueError("Invalid saved lesion audit for denominator reporting.")
        negative = lesions.loc[lesions.target.eq(0)]
        if len(negative) != total_negative or int(negative.false_positive.sum()) != total_fp:
            raise ValueError("Saved lesion audit disagrees with aggregate negative counts.")
        for source, part in negative.groupby("source", sort=True):
            selected = part.loc[part.diagnosis.isin(["NV", "BKL"])]
            row = summarize(len(part), int(part.false_positive.sum()), len(selected), int(selected.false_positive.sum()))
            result["by_source"].append({"source": source, **row})
        if (sum(row["selected_negative_ids"] for row in result["by_source"]) != selected_negative
                or sum(row["selected_false_positives"] for row in result["by_source"]) != selected_fp):
            raise ValueError("Source and diagnosis denominators disagree.")
    return result


def load_evidence(study):
    study = Path(study).resolve()
    complete = verify_marker(study, "study_complete.json")
    if complete.get("status") != "complete":
        raise ValueError("Only a completed bounded study may be reported.")
    plan, result = (read_json(study / name) for name in ("experiment_plan.json", "study_result.json"))
    bindings = {study / "study_complete.json": file_hash(study / "study_complete.json")}
    for name, expected in plan["input_sha256"].items():
        path = ROOT / name.replace("\\", "/")
        if not path.resolve().is_relative_to(ROOT.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Frozen input changed: {name}")
        bindings[path] = expected
    for name, expected in plan["code_sha256"].items():
        path = study / "code_snapshot" / name
        if file_hash(path) != expected:
            raise ValueError(f"Frozen code snapshot changed: {name}")
        bindings[path] = expected
    verify_marker(study / "data", "data_complete.json")
    audit_dir = study / "audit"
    audit_complete = verify_marker(audit_dir, "audit_complete.json")
    for name, expected in audit_complete["input_sha256"].items():
        path = audit_dir / name
        if not path.resolve().is_relative_to(audit_dir.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Audit input changed: {name}")
        bindings[path] = expected
    audit = read_json(audit_dir / "audit_report.json")
    if audit["labels_modified"] or audit["image_files_modified"] or audit["outer_validation_or_test_used"]:
        raise ValueError("Audit violated its training-only boundary.")
    denominators = audit_denominator_context(audit, pd.read_csv(audit_dir / "audited_lesions.csv"))
    for name, expected in audit["integrity"]["inputs_sha256"].items():
        path = local_path(name)
        if not path.is_absolute():
            path = audit_dir / path
        if not path.resolve().is_relative_to(audit_dir.resolve()) or file_hash(path) != expected:
            raise ValueError(f"OOF evidence changed or escaped audit directory: {name}")
        bindings[path] = expected
        if path.name.endswith("_complete.json"):
            verify_marker(path.parent, path.name)
    audit_plan = read_json(audit_dir / "audit_plan.json")
    for name, expected in audit_plan["code_sha256"].items():
        path = audit_dir / "code_snapshot" / name
        if not path.exists():
            path = ROOT / name
        if file_hash(path) != expected:
            raise ValueError(f"OOF code binding changed: {name}")
        bindings[path] = expected
    baseline = read_json(study / "baseline/baseline_verification.json")
    for record in baseline["verified_artifact_bindings"]:
        path = ROOT / record["file"]
        if file_hash(path) != record["sha256"]:
            raise ValueError("Natural reference artifact changed.")
        bindings[path] = record["sha256"]

    software_path = study / "software_verification.json"
    software = read_json(software_path)
    if not software.get("checks") or not all(row.get("passed") is True for row in software["checks"]):
        raise ValueError("Software verification must record completed passing checks.")
    bindings[software_path] = file_hash(software_path)
    for name, expected in software["logs_sha256"].items():
        path = study / name
        if not path.resolve().is_relative_to(study) or file_hash(path) != expected:
            raise ValueError("Software test log changed or escaped its directory.")
        bindings[path] = expected
    if any(row.get("log") not in software["logs_sha256"] for row in software["checks"]):
        raise ValueError("A recorded software check lacks a bound log.")

    pairs = {}
    for seed in result["completed_seeds"]:
        directory = study / f"seed_{seed}"
        verify_marker(directory, "pair_complete.json")
        report = read_json(directory / "report.json")
        if report["seed"] != seed or report["plan_fingerprint"] != fingerprint(plan):
            raise ValueError("Pair report is not bound to its seed and plan.")
        calibration, scoring = [pd.read_csv(directory / f"{role}_scores.csv") for role in ("calibration", "scoring")]
        recomputed, decisions = evaluate_candidate(calibration, scoring, bootstrap_replicates=1)
        for key in ("policy_version", "calibration_recall_target", "scoring_sensitivity_target", "thresholds",
                    "calibration", "scoring", "comparisons", "pilot_success"):
            assert_equivalent(report[key], recomputed[key], key)
        saved_decisions = pd.read_csv(directory / "scored_decisions.csv")
        for column in ("source", "lesion_id", "split_group_id", "target", "arm", "prediction"):
            if not saved_decisions[column].equals(decisions[column]):
                raise ValueError("Saved scored decisions disagree with fixed-threshold recomputation.")
        arms = {}
        for arm in ("control", "candidate"):
            arm_dir = directory / arm
            completion = verify_marker(arm_dir, "training_complete.json")
            run = local_path(completion["run_dir"]).resolve()
            if not run.is_relative_to((arm_dir / "training").resolve()):
                raise ValueError("Training run escaped its study arm.")
            selection = read_json(arm_dir / "selection.json")
            selected_path = local_path(selection["selected"]["checkpoint"])
            if not selected_path.resolve().is_relative_to(run) or file_hash(selected_path) != selection["selected"]["sha256"]:
                raise ValueError("Selected checkpoint changed or escaped its run.")
            budgets = {stage: read_json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")}
            exposure = read_json(run / "sampling_exposure_consumed.json")
            if exposure["status"] != "consumed_completed_epochs" or exposure["draws"] != sum(b["image_draws"] for b in budgets.values()):
                raise ValueError("Training budget disagrees with consumed exposure.")
            arms[arm] = {"run": run, "selection": selection, "budgets": budgets, "exposure": exposure,
                "config": read_json(run / "run_config.json"),
                "attempts": {phase: read_json(arm_dir / f"{phase}.attempts.json")["attempts"]
                    for phase in ("training", "calibration", "scoring")}}
        pairs[int(seed)] = {"report": report, "arms": arms}
    if 42 not in pairs or set(pairs) - {42, 137, 314}:
        raise ValueError("Missing pilot or unplanned training seed.")
    if not pairs[42]["report"]["pilot_success"] and set(pairs) != {42}:
        raise ValueError("Failed pilot improperly expanded into repeated seeds.")
    audit_attempts = []
    for path in sorted(audit_dir.rglob("*.attempts.json")):
        bindings[path] = file_hash(path)
        audit_attempts.extend({"artifact": path.relative_to(audit_dir).as_posix(), **row}
            for row in read_json(path)["attempts"])
    cohorts = []
    for role in ("calibration", "scored"):
        frame = pd.read_csv(study / "data" / f"{role}_manifest.csv", low_memory=False)
        for source, part in frame.groupby("source", sort=True):
            positive = part.loc[part.target.eq(1)]
            patients = positive.patient_id.dropna()
            cohorts.append({"role": role, "source": source, "images": len(part),
                "lesion_ids": part.lesion_id.nunique(), "melanoma_ids": positive.lesion_id.nunique(),
                "groups": part.split_group_id.nunique(), "known_positive_patients": patients.nunique() if len(patients) else None})
    return {"study": study, "completion": complete, "plan": plan, "result": result, "audit": audit,
        "audit_decision": read_json(audit_dir / "audit_decision.json"), "audit_plan": audit_plan,
        "audit_attempts": audit_attempts, "baseline": baseline, "software": software, "pairs": pairs, "cohorts": cohorts,
        "audit_denominators": denominators,
        "evidence_sha256": {path.relative_to(ROOT).as_posix(): value for path, value in bindings.items()}}


def eastern(value):
    if not value:
        return "not recorded"
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def render(bundle):
    study, plan, result, audit, pairs = (bundle[key] for key in ("study", "plan", "result", "audit", "pairs"))
    def link(label, path):
        return f"[{label}](<{Path(path).relative_to(ROOT).as_posix()}>)"
    pilot_pass = pairs[42]["report"]["pilot_success"]
    robust = result["decision"].get("robust_development_success", False)
    outcome = ("The controlled candidate met the predefined repeated-seed development criteria." if robust else
        "The controlled candidate did not establish a robust development improvement.")
    if not pilot_pass:
        outcome += " The pilot failed its original gates, so the two conditional repeat seeds were not run."
    elif not robust:
        outcome += " The pilot passed, but the conditional repeats did not establish the required robust gain."
    sections = ["# Training error audit and controlled experiment results", outcome,
        "The objective is fewer non-melanoma false alarms while preserving at least 95% melanoma sensitivity. "
        "All scored results remain reused development evidence. The published model is unchanged; no independent confirmation or automatic promotion follows from this study.",
        f"Completed {eastern(bundle['completion']['completed_at'])} (America/New_York). "
        + link("Frozen experiment plan", study / "experiment_plan.json") + "; "
        + link("Study decision", study / "study_result.json") + ".",
        "## Training only error audit",
        f"Two fresh ImageNet B1 image models scored complementary held-out training groups. Each scored group was excluded from both fitting and checkpoint selection for its prediction model. "
        f"The audit covered {audit['images_verified']:,} verified images and {audit['metrics_descriptive']['lesion_ids']:,} recorded lesion IDs. "
        "The audit's inner selection data also supplied its descriptive operating threshold; these audit counts are not a separately calibrated confirmation result."]
    audit_metrics = audit["metrics_descriptive"]
    audit_target_note = ("The audit did not meet the 95% melanoma sensitivity target. "
        if audit_metrics["sensitivity"] < .95 else
        "This descriptive audit sensitivity is not independent confirmation of the final model's sensitivity. ")
    sections += [f"Across the held-out audit predictions, melanoma sensitivity was {percent(audit_metrics['sensitivity'])}: "
        f"{audit_metrics['true_positive']:,} of {audit_metrics['positive_ids']:,} melanoma IDs were detected and "
        f"{audit_metrics['false_negative']:,} were missed. Specificity was {percent(audit_metrics['specificity'])}. "
        + audit_target_note + "Passing the audit's candidate-selection gate supports testing an error-reduction hypothesis; it is not a declaration that the predictive-performance target was achieved."]
    gate = audit["hard_negative_gate"]
    denominators = bundle.get("audit_denominators") or audit_denominator_context(audit)
    sections += [f"Nevi and benign keratoses accounted for {gate['eligible_lookalike_false_positive_count']:,} of "
        f"{gate['false_positive_count']:,} audit false positives ({percent(gate['eligible_lookalike_fraction'])}). "
        f"They also made up {denominators['selected_negative_ids']:,} of {denominators['negative_ids']:,} non-melanoma IDs "
        f"({percent(denominators['selected_negative_share'])}). Their pooled false-positive rate was "
        f"{denominators['selected_false_positives']:,}/{denominators['selected_negative_ids']:,} "
        f"({percent(denominators['selected_false_positive_rate'])}), compared with "
        f"{denominators['other_false_positives']:,}/{denominators['other_negative_ids']:,} "
        f"({percent(denominators['other_false_positive_rate'])}) for the remaining non-melanoma diagnoses. "
        "These counts identify a high-volume error target. They do not establish that these diagnoses are disproportionately error-prone as a pooled group, or that inadequate training exposure caused the errors.",
        table(["Diagnosis", "Non melanoma IDs", "False positives", "False positive rate"],
            [[row["diagnosis"], row["negative_ids"], row["false_positives"], percent(row["false_positive_rate"])]
             for row in denominators["by_diagnosis"]]),
        f"The predefined audit gate {'passed' if gate['passes'] else 'failed'}, identifying {audit['weighted_lesions']:,} eligible lesion IDs for capped extra exposure.",
        table(["Audit gate", "Passed"], [[key.replace("_", " "), value] for key, value in gate["criteria"].items()]),
        table(["Source", "False positives", "NV or BKL false positives", "Fraction", "Concentration gate"],
            [[r["source"], r["false_positives"], r["eligible_lookalike_false_positives"], percent(r["fraction"]),
              r["passes_concentration"]] for r in gate["source_concentration"]]),
        *([table(["Source", "NV and BKL negatives / all negatives", "NV and BKL FP / all FP", "NV and BKL false positive rate", "Other false positive rate"],
            [[row["source"], f"{row['selected_negative_ids']:,}/{row['negative_ids']:,} ({percent(row['selected_negative_share'])})",
              f"{row['selected_false_positives']:,}/{row['false_positives']:,} ({percent(row['selected_false_positive_share'])})",
              percent(row["selected_false_positive_rate"]), percent(row["other_false_positive_rate"])]
             for row in denominators["by_source"]])] if denominators["by_source"] else []),
        table(["Audit fold", "Source", "Melanoma IDs", "Non melanoma IDs", "Sensitivity", "Specificity", "AP", "ROC AUC"],
            [[r["fold"], r["source"], r["positive_ids"], r["negative_ids"], percent(r["sensitivity"]),
              percent(r["specificity"]), number(r["pr_auc_ap"]), number(r["roc_auc"])] for r in gate["fold_source_metrics"]]),
        "Audit predictions come from different fold models. Their source/fold metrics support candidate selection and are not directly comparable with the final model's calibrated scoring results. "
        "Labels were not changed or clinically re-adjudicated. A separate training-only review queue preserves difficult examples for expert assessment. "
        + link("Full audit and geometry associations", study / "audit/audit_report.json") + "; "
        + link("Training review queue", study / "audit/training_expert_review_queue.csv") + ".",
        table(["Geometry screen", "Sources consistent across folds", "Association screen passed"],
            [[name.replace("_", " "), ", ".join(row["sources_consistent_both_folds"]) or "none", row["passes_association_screen"]]
             for name, row in audit["geometry"]["repeatability"].items()]),
        "Geometry associations are descriptive. They neither establish a causal shortcut nor prove that cropping preserves lesion context. No crop, aspect-ratio or architecture search was launched.",
        "## Selected intervention and prior failures",
        ("Preregistered hypothesis: " if robust else
         "Preregistered hypothesis (not established by this study): ") + plan["hypothesis"],
        "Both arms use the same base images, fresh ImageNet initialization, losses, architecture, preprocessing, budget and unknown-metadata policy. "
        "The candidate changes only eligible negative-lesion allocation: audited weights of 1 or 2, at most 20% of each source's negative lesions, restricted to known NV/BKL diagnoses. "
        "Source/class draw counts and melanoma draws remain fixed. Expected patient and lesion contributions can rise by at most twofold; patient allocations are not identical after weighting. "
        "Unavailable auxiliary diagnoses remain masked.",
        "The September hard-negative experiment failed under its original criteria: 1,104 and 1,111 false positives versus its historical baseline's 1,071 at 95.17% same-validation sensitivity. "
        "It mined scores from the exposed historical checkpoint. The current hypothesis uses held-out-group predictions from fresh image models and separate selection/calibration/scoring roles. "
        "That methodological difference justifies the controlled test; it does not reclassify the old failure or guarantee success. "
        + link("Historical hard-negative result", ROOT / "TARGETED_RECOVERY.md") + ".",
        table(["Alternative", "Reason not repeated"], [[key.replace("_", " "), value]
            for key, value in bundle["audit_decision"]["rejected_alternatives"].items()]),
        "## Evaluation rules",
        "The original fitting/selection and calibration/scoring groups are unchanged. Checkpoints are selected only by direct-head specificity at 95% sensitivity on the inner model-selection cohort. "
        "Separate calibration groups set an empirical 97.5% sensitivity threshold for each model. Thresholds are frozen before scored inference. "
        "The candidate must detect at least 95% of scored melanomas, add no total misses, reduce false positives by at least 20%, and improve overall and balanced accuracy against both references. "
        "Each source may lose at most 3 percentage points of sensitivity and at most one detection, with at most a 3-point specificity loss. "
        "Thus the no-extra-miss rule can be stricter than the nominal 95% target.",
        "The natural reference is an absolute performance target with a longer historical training budget and reused-validation checkpoint selection. Only the new matched control isolates this intervention. "
        "Predictions use one 300-pixel view, the direct melanoma head and sigmoid of mean clipped image logits per recorded lesion ID. "
        "The unchanged SIIM-study evaluator is reused with an internal candidate-column alias; this experiment adds no SIIM images.",
        table(["Role", "Source", "Images", "Recorded lesion IDs", "Melanoma IDs", "Groups", "Known positive patients"],
            [[row["role"], row["source"], row["images"], row["lesion_ids"], row["melanoma_ids"], row["groups"],
              row["known_positive_patients"] if row["known_positive_patients"] is not None else "unavailable"] for row in bundle["cohorts"]])]
    hashes = [["Natural reference", bundle["baseline"]["checkpoint_sha256"]]]
    gate_rows, interval_rows, stage_rows, exposure_rows, time_rows = [], [], [], [], []
    for seed, pair in sorted(pairs.items()):
        report = pair["report"]
        sections += [f"## Matched scored results seed {seed}",
            "Confusion matrices are [[TN, FP], [FN, TP]]. A non-melanoma false positive can include another type of skin cancer. PR-AUC is reported as average precision (AP).",
            table(["Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"],
                [[LABELS[arm], *[percent(report["scoring"][arm]["metrics"][key]) for key in
                  ("sensitivity", "specificity", "precision", "accuracy", "balanced_accuracy")],
                  number(report["scoring"][arm]["metrics"]["pr_auc"]), number(report["scoring"][arm]["metrics"]["roc_auc"]),
                  matrix(report["scoring"][arm]["metrics"])] for arm in ARMS])]
        sources = sorted(report["scoring"]["control"]["by_source"])
        sections += [table(["Source", "Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"],
            [[source, LABELS[arm], *[percent(report["scoring"][arm]["by_source"][source][key]) for key in
              ("sensitivity", "specificity", "precision", "accuracy", "balanced_accuracy")],
              number(report["scoring"][arm]["by_source"][source]["pr_auc"]), number(report["scoring"][arm]["by_source"][source]["roc_auc"]),
              matrix(report["scoring"][arm]["by_source"][source])] for source in sources for arm in ARMS]),
            "Frozen thresholds: " + "; ".join(f"{LABELS[arm]} {report['thresholds'][arm]:.9g}" for arm in ARMS) + "."]
        for reference, comparison in report["comparisons"].items():
            failed = [key.replace("_", " ") for key, value in comparison["gates"].items() if not value]
            for source, detail in comparison["by_source"].items():
                failed.extend(f"{source}: {key.replace('_', ' ')}" for key, value in detail["checks"].items() if not value)
            gate_rows.append([seed, LABELS[reference], percent(comparison["false_positive_reduction_fraction"]),
                "pass" if comparison["passed"] else "fail", "; ".join(failed) or "none"])
            bounds = report["bootstrap"]["comparisons"][reference]
            interval_rows.append([seed, LABELS[reference], *[interval(bounds[key]) for key in
                ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change")],
                bounds["specificity_change"]["valid_replicates"]])
        for arm, detail in pair["arms"].items():
            selection = detail["selection"]
            hashes.append([f"Seed {seed} {LABELS[arm]}", selection["selected"]["sha256"]])
            for chosen in selection["candidates"]:
                stage = chosen["stage"]
                budget = detail["budgets"][stage]
                stage_rows.append([seed, LABELS[arm], stage, budget["epochs"], budget["microbatches"],
                    budget["optimizer_updates"], budget["optimizer_update_shortfall"], chosen["epoch_one_based"],
                    number(chosen["score"]), stage == selection["selected"]["stage"]])
            for row in detail["exposure"]["class_source"]:
                exposure_rows.append([seed, LABELS[arm], row["source"], row["target"], row["draws"]])
            for phase, attempts in detail["attempts"].items():
                for i, attempt in enumerate(attempts, 1):
                    time_rows.append([seed, LABELS[arm], phase, i, eastern(attempt.get("started_at")),
                        eastern(attempt.get("finished_at")), f"{attempt['elapsed_seconds']/60:.2f}" if "elapsed_seconds" in attempt else "not recorded", attempt["status"]])
    sections += ["## Acceptance and uncertainty",
        table(["Seed", "Comparator", "False positive reduction", "Gate", "Failed checks"], gate_rows),
        table(["Seed", "Comparator", "Sensitivity change 95% CI", "Specificity change 95% CI", "Accuracy change 95% CI", "Balanced accuracy change 95% CI", "Replicates"], interval_rows),
        "The 2,000 paired group-bootstrap replicates independently resample calibration and scoring groups and refit each threshold. "
        "Intervals condition on fitted models; they do not erase repeated development inspection or fully describe training variability. "
        "The report renderer independently recomputes point metrics, decisions and gates; it verifies saved bootstrap artifacts without independently rerunning all bootstrap replicates.",
        f"Completed seeds: {', '.join(map(str, result['completed_seeds']))}. Unattempted conditional seeds: "
        f"{', '.join(map(str, result['unattempted_seeds'])) or 'none'}. " + link("Full decision", study / "study_result.json") + ".",
        "## Runtime and training exposure",
        table(["Seed", "Arm", "Stage", "Epochs", "Microbatches", "Applied updates", "Skipped updates", "Best epoch", "Selection specificity", "Selected"], stage_rows),
        table(["Seed", "Arm", "Phase", "Attempt", "Started Eastern", "Finished Eastern", "Recorded elapsed minutes", "Status"], time_rows),
        "Recorded elapsed minutes are the saved elapsed_seconds divided by 60. Elapsed durations use time.monotonic(); start and finish timestamps use the wall clock. "
        "The saved clocks differ slightly. Both durations and timestamps are reported as recorded; neither is rewritten to force agreement.",
        table(["Seed", "Arm", "Source", "Melanoma target", "Consumed draws"], exposure_rows),
        "Each arm consumes 24,000 image draws across two head and four fine-tuning epochs, with batch size 4 and accumulation 4. "
        "Automatic mixed precision may skip an optimizer update after overflow; consumed batches and applied updates are recorded separately. "
        "EfficientNetV2B1, LayerNorm heads, BCE without label smoothing, auxiliary diagnosis weight 0.25, and the shared unknown-metadata median remain matched. "
        + link("Exact configurations and runtime versions", study / "experiment_plan.json") + "."]
    if bundle["audit_attempts"]:
        sections += [table(["Audit phase", "Started Eastern", "Finished Eastern", "Recorded elapsed minutes", "Status"],
            [[row.get("phase", row["artifact"]), eastern(row.get("started_at")), eastern(row.get("finished_at")),
              f"{row['elapsed_seconds']/60:.2f}" if "elapsed_seconds" in row else "not recorded", row["status"]]
             for row in bundle["audit_attempts"]])]
    pilot = pairs[42]["report"]
    candidate = pilot["scoring"]["candidate"]
    worst_source, worst = min(candidate["by_source"].items(), key=lambda pair: pair[1]["specificity"])
    sections += ["## Interpretation and remaining limitations",
        f"The pilot candidate produced {candidate['metrics']['false_positives']:,} false positives and "
        f"{candidate['metrics']['false_negatives']} missed melanoma IDs. Its lowest source specificity was "
        f"{worst_source} at {percent(worst['specificity'])}. "
        + ("This bounded negative result leaves discrimination of non-melanoma lookalikes at high sensitivity as an unresolved bottleneck. "
         "It does not isolate label uncertainty, acquisition effects, model capacity or training budget as the cause, and it does not establish technological impossibility."
         if not robust else "The repeated comparison supports this intervention under the recorded development protocol. Confirmation on an eligible independent cohort remains necessary."),
        "Known patients and recorded lesions remain grouped, but HAM/BCN patient identities are incomplete and DERM lesion IDs are image proxies. "
        "Recorded lesion support must therefore be interpreted alongside the known patient counts above. No eligible untouched external confirmation cohort was established; test/HIBA and protected external images were not evaluated.",
        "## Reproducibility and verification", table(["Checkpoint", "SHA256"], hashes),
        table(["Software check", "Tests", "Passed", "Log"], [[row["name"], row.get("tests", "not stated"), row["passed"],
            link("Log", study / row["log"])] for row in bundle["software"]["checks"]]),
        bundle["software"].get("note", "Test runs may overlap; counts are not additive unique tests."),
        link("Artifact completion", study / "study_complete.json") + "; " + link("Report provenance", study / "report_provenance.json") + "."]
    for seed, pair in sorted(pairs.items()):
        for arm, detail in pair["arms"].items():
            directory = study / f"seed_{seed}" / arm
            sections.append(f"Seed {seed}, {LABELS[arm]}: " + "; ".join([
                link("Selection", directory / "selection.json"), link("Configuration", detail["run"] / "run_config.json"),
                link("Consumed exposure", detail["run"] / "sampling_exposure_consumed.json"),
                link("Training completion", directory / "training_complete.json"),
                link("Calibration predictions", directory / "calibration/predictions.csv"),
                link("Scored predictions", directory / "scoring/predictions.csv")]) + ".")
    return "\n\n".join(sections) + "\n"


def write_report(study=OUTPUT, destination=DEFAULT_REPORT):
    bundle = load_evidence(study)
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()):
        raise ValueError("The report must stay inside the project archive.")
    content = render(bundle)
    if destination.exists() and destination.read_text(encoding="utf-8") != content:
        raise ValueError("Existing report differs; preserve it rather than silently overwriting.")
    if not destination.exists():
        with atomic_output(destination) as temporary:
            temporary.write_text(content, encoding="utf-8")
    provenance = {"report_path": destination.relative_to(ROOT).as_posix(), "report_sha256": file_hash(destination),
        "renderer_sha256": file_hash(Path(__file__)), "inputs_sha256": bundle["evidence_sha256"],
        "verification": "Completion/hash bindings verified; point metrics/decisions/gates independently recomputed. Saved bootstrap artifacts verified; bootstrap not independently rerun.",
        "model_training_or_inference": False, "publication_or_promotion": False}
    save_json(bundle["study"] / "report_provenance.json", provenance)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(write_report(args.study, args.output))
