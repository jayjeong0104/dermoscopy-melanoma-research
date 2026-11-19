"""Render a completed, independently verified source-allocation study.

The renderer never trains, runs inference, recalibrates, or selects a model.
Critical records must still match the independent verifier's checked hashes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
DEFAULT_STUDY = ROOT / "artifacts/source_allocation_20261106"
DEFAULT_REPORT = ROOT / "SOURCE_ALLOCATION_STUDY_20261106.md"
CONTROL_ORIGIN = ROOT / "artifacts/training_error_study_20261104/seed_42/control"
NATURAL_SHA = "c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f"
RELEASE_SHA = "62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171"
LABELS = {"control": "Matched control", "candidate": "Recorded-lesion source mass", "natural_reference": "Natural reference"}
ARMS = tuple(LABELS)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def local_path(value, base=ROOT):
    value = str(value).replace("\\", "/")
    if os.name == "nt" and re.match(r"^/mnt/[a-zA-Z]/", value):
        value = value[5].upper() + ":/" + value[7:]
    elif os.name != "nt" and re.match(r"^[a-zA-Z]:/", value):
        value = "/mnt/" + value[0].lower() + "/" + value[3:]
    path = Path(value)
    return (path if path.is_absolute() else Path(base) / path).resolve()


def file_link(label, path):
    value = str(path).replace("\\", "/")
    if re.match(r"^/mnt/[a-zA-Z]/", value):
        value = value[5].upper() + ":/" + value[7:]
    elif not re.match(r"^[a-zA-Z]:/", value):
        value = Path(value).resolve().as_posix()
    return f"[{label}](<{value}>)"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def eastern(value):
    if not value:
        return "not recorded"
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
        ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, headers)) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    return "\n".join(lines)


def percent(value):
    return "undefined" if value is None else f"{100 * value:.2f}%"


def number(value):
    return "undefined" if value is None else f"{value:.4f}"


def interval(value, suffix="pp"):
    return f"{100 * value['lower_95']:+.2f} to {100 * value['upper_95']:+.2f} {suffix}"


class VerifiedRecords:
    """Hash-check the small subset of previously verified records used in prose."""
    def __init__(self, study):
        self.study = Path(study).resolve()
        path = self.study / "final_verification.json"
        self.verification = read_json(path)
        if self.verification.get("status") != "passed" or self.verification.get("issues") != []:
            raise ValueError("Independent final verification must have passed without issues.")
        checked = self.verification.get("checked_sha256")
        if not isinstance(checked, dict) or not checked:
            raise ValueError("Independent verification lacks checked artifact hashes.")
        self.checked = {local_path(name): sha for name, sha in checked.items()}
        self.used = {path: file_hash(path)}

    def text(self, path):
        path = local_path(path)
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".dcm", ".tif", ".tiff", ".webp"}:
            raise ValueError("Report renderer does not read original images.")
        expected = self.checked.get(path)
        if expected is None:
            raise ValueError(f"Critical report input was not independently hash-verified: {path}")
        if file_hash(path) != expected:
            raise ValueError(f"Critical report input changed after verification: {path}")
        self.used[path] = expected
        return path.read_text(encoding="utf-8")

    def json(self, path):
        return json.loads(self.text(path))

    def rows(self, path):
        return list(csv.DictReader(io.StringIO(self.text(path))))


def validate_completed_records(complete, plan, result, pairs, audit):
    if complete.get("status") != "complete":
        raise ValueError("Only a completed bounded study may be reported.")
    if result.get("independent_confirmation") is not False or result.get("automatic_promotion") is not False:
        raise ValueError("Unexpected confirmation or promotion claim.")
    if audit.get("training_only") is not True or audit.get("scored_or_calibration_data_used") is not False:
        raise ValueError("Allocation audit is not training-only.")
    if not audit.get("guards") or not all(value is True for value in audit["guards"].values()):
        raise ValueError("Training allocation audit guards failed.")
    seeds = result.get("completed_seeds")
    if seeds not in ([42], [42, 137, 314]) or set(pairs) != set(seeds):
        raise ValueError("Missing pilot or unplanned seed set.")
    for seed, pair in pairs.items():
        report, policy = pair["report"], pair["policy"]
        if report.get("seed") != seed or report.get("plan_fingerprint") != fingerprint(plan):
            raise ValueError("Pair report is not bound to its seed and frozen plan.")
        if (policy.get("target") != .975 or policy.get("scored_labels_used") is not False
                or report.get("thresholds") != policy.get("thresholds")):
            raise ValueError("Fixed calibration policy and reported thresholds differ.")
        bootstrap = report.get("bootstrap", {})
        if bootstrap.get("requested_replicates") != 2000 or bootstrap.get("conditional_on_fitted_models") is not True:
            raise ValueError("Unexpected uncertainty protocol.")
        if any(name not in report.get("scoring", {}) for name in ARMS):
            raise ValueError("Missing arm metrics.")
    if pairs[42]["policy"].get("reused_control_scoring_predates_this_policy") is not True:
        raise ValueError("Pilot must disclose preexisting control predictions.")
    if not pairs[42]["report"]["pilot_success"]:
        if seeds != [42] or result.get("unattempted_seeds") != [137, 314] or result["decision"].get("accepted") is not False:
            raise ValueError("Failed pilot exceeded its predefined stopping rule.")
    elif seeds != [42, 137, 314] or result.get("unattempted_seeds") != []:
        raise ValueError("Successful pilot lacks its required conditional repeats.")


def load_evidence(study=DEFAULT_STUDY):
    study = Path(study).resolve()
    bound = VerifiedRecords(study)
    complete = bound.json(study / "study_complete.json")
    if complete.get("status") != "complete":
        raise ValueError("Only a completed bounded study may be reported.")
    plan = bound.json(study / "experiment_plan.json")
    result = bound.json(study / "study_result.json")
    audit = bound.json(study / "audit/source_allocation_audit.json")
    bound.json(study / "audit/audit_complete.json")
    baseline = bound.json(study / "baseline/baseline_verification.json")
    if baseline.get("checkpoint_sha256") != NATURAL_SHA:
        raise ValueError("Natural reference checkpoint lineage differs.")
    pairs = {}
    for seed in result.get("completed_seeds", []):
        pair_dir = study / f"seed_{seed}"
        report = bound.json(pair_dir / "report.json")
        policy = bound.json(pair_dir / "frozen_operating_policy.json")
        arms = {}
        for arm in ("control", "candidate"):
            reused = seed == 42 and arm == "control"
            arm_dir = pair_dir / arm
            reuse = None
            if reused:
                reuse = bound.json(arm_dir / "external_control.json")
                arm_dir = local_path(reuse["origin_control_directory"])
                if reuse.get("reuse_kind") != "external_completed_control" or arm_dir != CONTROL_ORIGIN.resolve():
                    raise ValueError("Unexpected historical control origin.")
            completion = bound.json(arm_dir / "training_complete.json")
            run = local_path(completion["run_dir"])
            if run.parent != (arm_dir / "training").resolve():
                raise ValueError("Training run escaped its verified arm directory.")
            selection = bound.json(arm_dir / "selection.json")
            if selection.get("calibration_or_scoring_used") is not False:
                raise ValueError("Checkpoint selection used calibration or scoring evidence.")
            budgets = {stage: bound.json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")}
            attempts = {phase: bound.json(arm_dir / f"{phase}.attempts.json")["attempts"]
                        for phase in ("training", "calibration", "scoring")}
            arms[arm] = {"directory": arm_dir, "run": run, "selection": selection, "budgets": budgets,
                "reused": reused, "reuse": reuse, "attempts": attempts,
                "history": bound.rows(run / "training_history.csv"),
                "config": bound.json(run / "run_config.json"),
                "exposure": bound.json(run / "sampling_exposure_consumed.json")}
        pairs[int(seed)] = {"report": report, "policy": policy, "arms": arms}
    validate_completed_records(complete, plan, result, pairs, audit)
    cohorts = []
    for role in ("calibration", "scored"):
        rows = bound.rows(study / "data" / f"{role}_manifest.csv")
        for source in sorted({row["source"] for row in rows}):
            part = [row for row in rows if row["source"] == source]
            positive = [row for row in part if int(row["target"]) == 1]
            patients = {row["patient_id"] for row in positive if row["patient_id"].strip().lower() not in {"", "none", "nan", "unknown", "null"}}
            cohorts.append({"role": role, "source": source, "images": len(part),
                "lesion_ids": len({row["lesion_id"] for row in part}),
                "melanoma_ids": len({row["lesion_id"] for row in positive}),
                "groups": len({row["split_group_id"] for row in part}),
                "known_positive_patients": len(patients) if patients else None})
    software = None
    software_path = study / "software_verification.json"
    if software_path.exists():
        software = bound.json(software_path)
        if not software.get("checks") or not all(row.get("passed") is True for row in software["checks"]):
            raise ValueError("Software evidence contains incomplete or failed checks.")
        for name, sha in software.get("logs_sha256", {}).items():
            path = local_path(name, study)
            bound.text(path)
            if bound.used[path] != sha:
                raise ValueError("Software evidence log binding differs.")
        if any(row.get("log") not in software.get("logs_sha256", {}) for row in software["checks"]):
            raise ValueError("Software check has no bound log.")
    return {"study": study, "completion": complete, "plan": plan, "result": result,
        "audit": audit, "baseline": baseline, "pairs": pairs, "cohorts": cohorts,
        "verification": bound.verification, "software": software,
        "evidence_sha256": {str(path): sha for path, sha in bound.used.items()}}


def metric_row(label, metrics):
    return [label, *[percent(metrics[key]) for key in ("sensitivity", "specificity", "precision", "accuracy", "balanced_accuracy")],
        number(metrics["pr_auc"]), number(metrics["roc_auc"]), json.dumps(metrics["confusion_matrix"])]


def render(bundle):
    study, plan, result, audit, pairs = (bundle[key] for key in ("study", "plan", "result", "audit", "pairs"))
    pilot_passed = pairs[42]["report"]["pilot_success"]
    robust = result["decision"].get("robust_development_success", False)
    outcome = ("The source-allocation candidate met the predefined repeated-seed development criteria." if robust else
        "The source-allocation candidate did not establish a robust development improvement.")
    outcome += (" The pilot failed its original gates; conditional repeat seeds were not run." if not pilot_passed else
        " The pilot passed and the predefined conditional repeats were completed.")
    sections = ["# Source-allocation study results", outcome,
        "The objective is fewer non-melanoma false alarms while preserving at least 95% melanoma sensitivity. "
        "All outcomes are reused development evidence. The published model is unchanged, and no model was automatically promoted.",
        f"Completed {eastern(bundle['completion'].get('completed_at'))} (America/New_York). "
        + file_link("Frozen experiment plan", study / "experiment_plan.json") + "; "
        + file_link("Study decision", study / "study_result.json") + ".",
        "## Training-only hypothesis and exposure",
        "Preregistered hypothesis (a hypothesis, not an established causal finding): " + plan["hypothesis"],
        "This next hypothesis was formulated after previous development outcomes were known. Its numerical source weights "
        "are derived deterministically from fitting metadata only; that restriction does not erase the influence of earlier "
        "development results on choosing which hypothesis to investigate.",
        "The existing control allocates source mass using known patient counts with recorded lesion IDs as a fallback. "
        "DERM has patient identifiers, whereas HAM and BCN do not. The candidate counts recorded lesion IDs consistently "
        "when allocating source mass within each binary class. Both arms retain 25% melanoma exposure and identical "
        "patient-uniform, then lesion-uniform, then photo-uniform sampling conditional on source and class. "
        "Only source allocation changes; architecture, loss, initialization seed, preprocessing, training budget and selection rules remain matched.",
        "This is a research choice between counting conventions, not correction of a proven software bug or estimation of clinical prevalence. "
        "DERM lesion IDs are image proxies; using a common recorded-ID basis does not make the units biologically equivalent.",
        table(["Source", "Class", "Images", "Recorded lesion IDs", "Known patients", "Patient units", "Images missing patient"],
            [[r["source"], "MEL" if r["target"] else "Non-MEL", r["images"], r["recorded_lesion_ids"],
              r["known_patient_ids"] if r["images_with_known_patient"] else "unavailable", r["patient_units"], r["images_missing_patient"]]
             for r in audit["source_class_counts"]]),
        table(["Source", "Class", "Control source share", "Candidate source share", "Control planned draws", "Candidate planned draws", "Expected mass ratio"],
            [[r["source"], "MEL" if r["target"] else "Non-MEL", percent(r["control_probability_given_class"]),
              percent(r["candidate_probability_given_class"]), r["control_planned_draws"], r["candidate_planned_draws"],
              f"{r['candidate_to_control_expected_mass_ratio']:.3f}×"] for r in audit["source_mass_comparison"]])]
    patients = audit["expected_mass_summaries"]["all_classes"]["patient_units"]
    derm_positive = next(r for r in audit["source_class_counts"] if r["source"] == "DERM12345" and r["target"] == 1)
    derm_ratios = {r["target"]: r["candidate_to_control_expected_mass_ratio"] for r in audit["source_mass_comparison"] if r["source"] == "DERM12345"}
    sections += [f"The candidate increases DERM negative expected exposure {derm_ratios[0]:.3f}× and melanoma exposure {derm_ratios[1]:.3f}×. "
        f"DERM's {derm_positive['recorded_lesion_ids']} positive recorded IDs represent {derm_positive['known_patient_ids']} known positive patients. "
        f"Global effective patient units fall from {patients['control']['effective_units_conditional']:.1f} to "
        f"{patients['candidate']['effective_units_conditional']:.1f}; the maximum patient-unit probability rises from "
        f"{patients['control']['maximum_unit_probability']:.6f} to {patients['candidate']['maximum_unit_probability']:.6f}. "
        "Both other sources receive less melanoma and non-melanoma exposure. Global patient contributions are not equal or unchanged. "
        "Effective units measure sampling concentration and are not counts of independent people.",
        file_link("Full fitting-only allocation audit", study / "audit/source_allocation_audit.json") + "; "
        + file_link("Per-image expected exposure", study / "audit/fit_expected_exposure.csv") + ".",
        "## Evaluation integrity and reused control",
        "The seed-42 control reuses the verified November 4 completed run and cached predictions. Its scored outcomes had already been seen "
        "before this study; this is not newly blinded control inference. Its historical calibration threshold is retained. "
        "This is a matched cached-reference comparison, not contemporaneous control retraining. Verified initialization, recipe, runtime "
        "and schedule equivalence support the comparison but do not remove training randomness or historical development selection. "
        "The fresh candidate's operating policy is frozen after separate calibration and before its scored inference. "
        "This prospective ordering for the new candidate does not make the repeatedly inspected scoring cohort fresh confirmation.",
        "Original fitting/model-selection and calibration/scoring groups are unchanged. Checkpoints are selected only on inner model-selection "
        "direct-head specificity at 95% sensitivity. Disjoint calibration groups set a 97.5% empirical sensitivity threshold; "
        "scored sensitivity must still reach 95%. For the matched arms, checkpoint and threshold selection do not use final scored labels. "
        "The natural reference was historically selected using the reused original validation cohort. "
        "Known patients and lesions remain grouped where identities permit; absent identities prevent a complete patient-independence claim.",
        "Inference uses one 300-pixel view and sigmoid of the mean clipped direct-head image logits per recorded lesion ID. "
        "No score blending, temperature search or scored-label threshold adjustment is performed.",
        table(["Role", "Source", "Images", "Recorded lesion IDs", "Melanoma IDs", "Groups", "Known positive patients"],
            [[r["role"], r["source"], r["images"], r["lesion_ids"], r["melanoma_ids"], r["groups"],
              "unavailable" if r["known_positive_patients"] is None else r["known_positive_patients"]] for r in bundle["cohorts"]]),
        "The candidate must reduce false positives by at least 20% against both the matched control and natural reference, "
        "add no total melanoma misses, and improve overall and balanced accuracy. Each source must lose at most 3 percentage "
        "points of sensitivity and at most one detection, and at most 3 points of specificity. The no-extra-miss rule may "
        "be stricter than the nominal 95% sensitivity target. Failed candidates do not trigger relaxed gates or an unlimited search."]

    metric_headers = ["Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"]
    for seed, pair in pairs.items():
        report = pair["report"]
        sections += [f"## Matched scored results, seed {seed}",
            "Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC is reported as average precision (AP). "
            "A non-melanoma false positive can include another skin cancer; a negative melanoma decision is not general cancer clearance.",
            table(metric_headers, [metric_row(LABELS[arm], report["scoring"][arm]["metrics"]) for arm in ARMS]),
            table(["Source"] + metric_headers,
                [[source] + metric_row(LABELS[arm], report["scoring"][arm]["by_source"][source])
                 for source in sorted(report["scoring"]["control"]["by_source"]) for arm in ARMS]),
            "Frozen thresholds: " + "; ".join(f"{LABELS[arm]} {report['thresholds'][arm]:.9g}" for arm in ARMS) + ". "
            + file_link("Frozen operating policy", study / f"seed_{seed}/frozen_operating_policy.json") + "."]
        failed_rows = []
        for reference, comparison in report["comparisons"].items():
            failures = [key.replace("_", " ") for key, passed in comparison["gates"].items() if not passed]
            failures += [source + ": " + key.replace("_", " ") for source, value in comparison["by_source"].items()
                         for key, passed in value["checks"].items() if not passed]
            failed_rows.append([LABELS[reference], percent(comparison["false_positive_reduction_fraction"]),
                "pass" if comparison["passed"] else "fail", "; ".join(failures) or "none"])
        sections += [table(["Comparator", "FP reduction", "Joint gate", "Failed checks"], failed_rows)]
        ci_rows = []
        for reference, compared in report["bootstrap"]["comparisons"].items():
            ci_rows.append([LABELS[reference], *[interval(compared[key]) for key in
                ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change")],
                interval(compared["false_positive_reduction_fraction"], "% relative FP reduction"),
                compared["specificity_change"]["valid_replicates"]])
        sections += [table(["Comparator", "Sensitivity change 95% CI", "Specificity change 95% CI", "Accuracy change 95% CI",
            "Balanced accuracy change 95% CI", "FP reduction 95% CI", "Valid replicates"], ci_rows)]

    sections += ["The 2,000 paired group-bootstrap replicates resample calibration and scoring groups separately and refit the "
        "97.5% threshold in each replicate. They condition on fitted models and do not capture all training variability or "
        "erase repeated development inspection. The independent verifier recomputes point metrics and checks saved bootstrap settings "
        "and bindings without independently rerunning the bootstrap intervals.",
        "Completed seeds: " + ", ".join(map(str, result["completed_seeds"])) + ". Unattempted conditional seeds: "
        + (", ".join(map(str, result["unattempted_seeds"])) or "none") + ". "
        "A passing pilot authorizes only matched seeds 137 and 314. Robust acceptance additionally requires every seed's "
        "sensitivity/source/no-extra-miss/accuracy guards, positive bootstrap specificity lower bounds, and mean paired FP reduction "
        "of at least 20% against both references. Repeated seeds are not additional independent patients.",
        "## All attempted stage candidates, budget and runtime"]
    decision_checks = [[LABELS[reference], key.replace("_", " "), passed]
        for reference, compared in result["decision"].get("comparisons", {}).items()
        for key, passed in compared.get("checks", {}).items()]
    if decision_checks:
        sections.insert(-1, table(["Robust decision comparator", "Check", "Passed"], decision_checks))
    if result["decision"].get("reason"):
        sections.insert(-1, "Saved study decision: " + result["decision"]["reason"])
    checkpoint_rows, epoch_rows, budget_rows, runtime_rows, exposure_rows, artifact_links = [], [], [], [], [], []
    new_seconds = 0.
    for seed, pair in pairs.items():
        for arm, record in pair["arms"].items():
            label = LABELS[arm] + (" (reused Nov 4)" if record["reused"] else "")
            selected = record["selection"]["selected"]
            for stage in record["selection"]["candidates"]:
                chosen = stage["sha256"] == selected["sha256"]
                checkpoint_rows.append([seed, label, stage["stage"], stage["epoch_one_based"], number(stage["score"]),
                    "selected" if chosen else "not selected: lower selection specificity or frozen tie rule", stage["sha256"]])
            for row in record["history"]:
                epoch_rows.append([seed, label, row["stage"], int(row["epoch"]) + 1, number(float(row["val_operating_score"])),
                    number(float(row["val_lesion_pr_auc"])), number(float(row["val_lesion_roc_auc"]))])
            for stage, budget in record["budgets"].items():
                budget_rows.append([seed, label, stage, budget["epochs"], budget["microbatches"], budget["optimizer_updates"],
                    budget["optimizer_update_shortfall"], budget["image_draws"]])
            for phase, attempts in record["attempts"].items():
                for index, attempt in enumerate(attempts, 1):
                    elapsed = attempt.get("elapsed_seconds")
                    if not record["reused"] and elapsed is not None:
                        new_seconds += elapsed
                    runtime_rows.append([seed, label, phase, index, eastern(attempt.get("started_at")), eastern(attempt.get("finished_at")),
                        "not recorded" if elapsed is None else f"{elapsed / 60:.2f}", attempt.get("status", "unknown")])
            exposure_rows.extend([seed, label, row["source"], row["target"], row["draws"]] for row in record["exposure"]["class_source"])
            artifact_links.append(f"Seed {seed}, {label}: " + "; ".join([
                file_link("Selection", record["directory"] / "selection.json"),
                file_link("Selected checkpoint", local_path(selected["checkpoint"])),
                file_link("Configuration", record["run"] / "run_config.json"),
                file_link("Consumed exposure", record["run"] / "sampling_exposure_consumed.json"),
                file_link("Resumable run artifacts", record["run"]),
                file_link("Calibration predictions", record["directory"] / "calibration/predictions.csv"),
                file_link("Scored predictions", record["directory"] / "scoring/predictions.csv")]) + ".")
    sections += [table(["Seed", "Arm", "Stage candidate", "Best epoch", "Selection specificity at 95%", "Decision", "SHA256"], checkpoint_rows),
        table(["Seed", "Arm", "Stage", "Epoch", "Selection specificity at 95%", "Selection AP", "Selection ROC AUC"], epoch_rows),
        "All trained epochs and both retained stage candidates are shown. Final stage choice uses only inner model selection; "
        "scored performance does not change the selected checkpoint.",
        table(["Seed", "Arm", "Stage", "Epochs", "Microbatches", "Applied updates", "Skipped updates", "Image draws"], budget_rows),
        "Each matched arm uses two head and four fine-tuning epochs, 1,000 microbatches per epoch, physical batch four and "
        "gradient accumulation four: 24,000 image draws and 1,500 nominal updates. Automatic mixed precision may skip "
        "an optimizer application after overflow; applied updates and consumed batches are reported separately. "
        "EfficientNetV2B1, LayerNorm heads, BCE without smoothing, diagnosis loss weight 0.25, and the same unknown-metadata median remain fixed.",
        table(["Seed", "Arm", "Phase", "Attempt", "Started Eastern", "Finished Eastern", "Recorded elapsed minutes", "Status"], runtime_rows),
        f"Newly executed recorded phase time totals {new_seconds / 60:.2f} minutes; historical seed-42 control runtime is excluded. "
        "This sum excludes orchestration, verification and any unrecorded interruption gaps. Recorded elapsed durations and wall-clock "
        "timestamps are presented as saved and are not rewritten to force agreement.",
        table(["Seed", "Arm", "Source", "Melanoma target", "Consumed draws"], exposure_rows),
        "## Historical baseline and limits",
        f"The clean natural development reference is checkpoint {NATURAL_SHA}. Its historical run used 77,312 microbatches "
        "and checkpoint selection on the reused original validation cohort. It is an absolute development performance target; "
        "the matched cached-reference comparison holds the specified recipe fixed while changing source allocation. The shorter pilot, different sampling and selection "
        "cohort prevent attributing differences from the natural reference solely to source allocation.",
        f"The archived v0.1 release is checkpoint {RELEASE_SHA}, with historical ancestry exposed to later validation/test images. "
        "It is not the clean natural reference and does not initialize either matched arm. Both matched arms start from ImageNet. "
        "The published checkpoint and historical artifacts are preserved.",
        "The completed SIIM pilot and capped hard-negative pilot failed their original operating gates. Geometry screens did not "
        "support the optional resize/border experiment. Frozen-head, feature-fusion and ensemble searches are not repeated here. "
        "This study instead tests source mass calculated from fitting metadata; no SIIM images or hard-negative weights are added.",
        "No genuinely eligible untouched independent cohort was established. Test/HIBA and protected external images were not evaluated. "
        "A new partition of previously inspected data is not fresh confirmation. Source differences, uncertain labels, incomplete identities "
        "and limited independent positive-patient support remain limits on interpretation."]
    if not robust:
        candidate = pairs[42]["report"]["scoring"]["candidate"]["metrics"]
        sections += [f"The pilot candidate produced {candidate['false_positives']} false positives and {candidate['false_negatives']} "
            "missed melanoma IDs. The unresolved bottleneck remains reliable separation of melanoma from non-melanoma at high sensitivity "
            "across sources. This bounded result does not isolate label uncertainty, acquisition effects, capacity or training budget as a cause, "
            "and it does not establish technological impossibility."]
    else:
        sections += ["The accepted repeated-seed result supports this bounded development comparison only. It does not establish "
            "clinical readiness or independent population performance."]
    verification = bundle["verification"]
    sections += ["## Verification and reproducibility",
        f"Independent verification passed {verification['checks_performed']} checks across "
        f"{verification['artifact_hashes_checked']} hashed artifacts and {verification['completion_markers_checked']} completion markers. "
        "The report renderer rechecks the critical records it uses against those verified hashes. "
        + file_link("Independent verification", study / "final_verification.json") + "."]
    if bundle.get("software"):
        sections += [table(["Software check", "Tests", "Passed", "Log"],
            [[row["name"], row.get("tests", "not recorded"), row["passed"], file_link("Log", local_path(row["log"], study))]
             for row in bundle["software"]["checks"]]),
            "Software-suite counts may overlap and must not be added as unique tests. Software checks are not predictive-performance evidence."]
    sections += [file_link("Study completion", study / "study_complete.json") + "; "
        + file_link("Report provenance", study / "report_provenance.json") + ".", *artifact_links]
    return "\n\n".join(sections) + "\n"


def write_report(study=DEFAULT_STUDY, destination=DEFAULT_REPORT):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower() != ".md":
        raise ValueError("Report destination must be a Markdown file inside the archive workspace.")
    bundle = load_evidence(study)
    text = render(bundle)
    encoded = text.encode("utf-8")
    sha = hashlib.sha256(encoded).hexdigest()
    if destination.exists() and destination.read_bytes() != encoded:
        raise ValueError("Existing differing report is preserved; use an explicitly revised destination.")
    provenance = {"report_path": str(destination), "report_sha256": sha,
        "evidence_sha256": bundle["evidence_sha256"], "renderer_sha256": file_hash(Path(__file__)),
        "independent_verification_passed": True, "publication_or_promotion": False,
        "clinical_confirmation": False, "bootstrap_independently_rerun_by_renderer": False}
    provenance_path = Path(study) / "report_provenance.json"
    if provenance_path.exists() and read_json(provenance_path) != provenance:
        raise ValueError("Existing differing report provenance is preserved.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded)
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = write_report(args.study, args.report)
    print(json.dumps({key: result[key] for key in ("report_path", "report_sha256", "publication_or_promotion")}, indent=2))
