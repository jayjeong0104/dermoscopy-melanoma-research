"""Render verified increased-auxiliary study evidence; never infer, fit or recalibrate."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from write_source_allocation_report import (ROOT, CONTROL_ORIGIN, NATURAL_SHA, RELEASE_SHA,
    VerifiedRecords, eastern, file_hash, file_link, fingerprint, interval, local_path,
    number, percent, read_json, table)
from write_positive_tail_report import validate_bundle as original_validate_bundle

DEFAULT_STUDY = ROOT / "artifacts/bcn_aux_weight_20261106"
DEFAULT_REPORT = ROOT / "BCN_AUX_WEIGHT_STUDY_20261106.md"
LABELS = {"control": "Matched control", "candidate": "Double auxiliary weight", "natural_reference": "Natural reference"}
ARMS = tuple(LABELS)


def selection_support(rows):
    groups = {}
    for row in rows:
        key = (row["source"], row["lesion_id"]); target = int(float(row["target"]))
        if row["study_role"] != "model_selection" or target not in (0, 1): raise ValueError("Invalid inner-selection cohort.")
        if key in groups and groups[key] != target: raise ValueError("Conflicting inner-selection lesion labels.")
        groups[key] = target
    positives = sum(groups.values()); negatives = len(groups) - positives
    if not positives or not negatives: raise ValueError("Inner selection needs both classes.")
    sources = {}
    for source in sorted({key[0] for key in groups}):
        counts = Counter(value for key, value in groups.items() if key[0] == source)
        sources[source] = {"melanoma": counts[1], "non_melanoma": counts[0]}
    return {"melanoma": positives, "non_melanoma": negatives, "by_source_support_only": sources}


def inner_metrics(record, support):
    selected = record["selection"]["selected"]
    rows = [row for row in record["history"] if row["stage"] == selected["stage"]
        and int(row["epoch"]) + 1 == selected["epoch_one_based"]]
    if len(rows) != 1: raise ValueError("Selected epoch missing or duplicated in inner history.")
    row = rows[0]; sensitivity = float(row["val_lesion_recall"]); specificity = float(row["val_lesion_specificity"])
    p, n = support["melanoma"], support["non_melanoma"]
    tp, tn = round(sensitivity * p), round(specificity * n); fp, fn = n - tn, p - tp
    if not all((math.isclose(tp / p, sensitivity, abs_tol=1e-12), math.isclose(tn / n, specificity, abs_tol=1e-12),
            math.isclose(specificity, selected["score"], abs_tol=1e-12), 0 <= tp <= p, 0 <= tn <= n)):
        raise ValueError("Inner rates do not reconstruct exact cohort confusion counts.")
    precision = tp / (tp + fp) if tp + fp else 0.
    if not math.isclose(precision, float(row["val_lesion_precision"]), abs_tol=1e-12): raise ValueError("Inner precision differs from reconstructed counts.")
    result = {"sensitivity": sensitivity, "specificity": specificity, "precision": precision,
        "accuracy": (tp + tn) / (p + n), "balanced_accuracy": (sensitivity + specificity) / 2,
        "pr_auc": float(row["val_lesion_pr_auc"]), "roc_auc": float(row["val_lesion_roc_auc"]),
        "confusion_matrix": [[tn, fp], [fn, tp]], "false_positives": fp}
    if any(not math.isfinite(result[key]) or not 0 <= result[key] <= 1 for key in
            ("sensitivity", "specificity", "precision", "accuracy", "balanced_accuracy", "pr_auc", "roc_auc")):
        raise ValueError("Invalid inner metric.")
    return result


def validate_bundle(bundle):
    original_validate_bundle(bundle)
    audit, gradient = bundle["audit"], bundle["gradient"]
    if (audit.get("original_auxiliary_removal_gate_passed") is not False
            or audit.get("intervention_selected_after_fitting_audit") is not True
            or audit.get("candidate_justification") != "post_audit_local_alignment"
            or audit.get("auxiliary_treatment") != "double_auxiliary_loss_v1"):
        raise ValueError("Post-audit candidate selection or original failed removal gate is misrepresented.")
    if (bundle["plan"].get("auxiliary_treatment") != "double_auxiliary_loss_v1"
            or bundle["plan"].get("diagnosis_loss_weights") != {"control": .25, "candidate": .5}):
        raise ValueError("Fixed auxiliary weight treatment differs.")
    if (gradient.get("status") != "complete" or gradient.get("training_only") is not True
            or gradient.get("optimizer_steps") != 0 or gradient.get("auxiliary_ablation_relevance_gate_passed") is not False):
        raise ValueError("Gradient evidence must retain the failed original removal gate without optimizer updates.")
    for seed, pair in bundle["pairs"].items():
        report = pair["report"]
        for arm, record in pair["arms"].items():
            config = record["config"]
            if config.get("diagnosis_loss_weight") != (.5 if arm == "candidate" else .25): raise ValueError("Auxiliary loss weight differs.")
            if any(key.startswith(("auxiliary_", "border_")) for key in config):
                raise ValueError("Original trainer gained an unplanned adapter field.")
            inner_metrics(record, bundle["support"])
        if not pair["gate"]["passed"]:
            if report.get("bcn_specificity_strictly_higher_vs_control") is not None: raise ValueError("Unscored BCN gate is undefined.")
        else:
            original = all(item["passed"] for item in report["comparisons"].values())
            scoring = report["scoring"]
            bcn = scoring["candidate"]["by_source"]["BCN20000"]["specificity"] > scoring["control"]["by_source"]["BCN20000"]["specificity"]
            if (report.get("original_primary_gates_passed") != original or report.get("bcn_specificity_strictly_higher_vs_control") != bcn
                    or report["pilot_success"] != (original and bcn)): raise ValueError("Joint BCN acceptance gate differs.")


def load_evidence(study=DEFAULT_STUDY):
    study = Path(study).resolve(); reader = VerifiedRecords(study)
    complete = reader.json(study / "study_complete.json")
    plan, result = (reader.json(study / name) for name in ("experiment_plan.json", "study_result.json"))
    reader.json(study / "audit/audit_complete.json"); audit = reader.json(study / "audit/audit.json")
    linked = {}
    for key in ("remaining_audit", "gradient_audit", "gradient_plan", "gradient_marker"):
        path = local_path(audit[key + "_path"]); linked[key] = reader.json(path)
        if reader.used[path] != audit[key + "_sha256"]: raise ValueError("Bound fitting-audit reference changed.")
    support = selection_support(reader.rows(study / "data/model_selection_manifest.csv"))
    if (support["melanoma"], support["non_melanoma"]) != (173, 2296): raise ValueError("Pinned inner-selection support differs.")
    baseline = reader.json(study / "baseline/baseline_verification.json")
    if baseline.get("checkpoint_sha256") != NATURAL_SHA: raise ValueError("Natural reference lineage differs.")
    pairs = {}
    for seed in result.get("completed_seeds", []):
        pair = study / f"seed_{seed}"; report = reader.json(pair / "report.json"); gate = reader.json(pair / "inner_selection_gate.json")
        policy = reader.json(pair / "frozen_operating_policy.json") if gate.get("passed") else None; arms = {}
        for arm in ("control", "candidate"):
            directory = pair / arm; reused = seed == 42 and arm == "control"; external = None
            if reused:
                external = reader.json(directory / "external_control.json"); directory = local_path(external["origin_control_directory"])
                if external.get("reuse_kind") != "external_completed_control" or directory != CONTROL_ORIGIN.resolve(): raise ValueError("Unplanned historical control.")
            elif not gate.get("passed") and any((directory / name).exists() for name in
                    ("calibration", "scoring", "calibration.attempts.json", "scoring.attempts.json", "scoring_policy_binding.json")):
                raise ValueError("Inner-rejected pair has fresh outer evidence.")
            training = reader.json(directory / "training_complete.json"); run = local_path(training["run_dir"])
            if run.parent != (directory / "training").resolve(): raise ValueError("Run escapes training arm.")
            path = directory / "selection.json"; selection = reader.json(path)
            if gate[arm + "_selection_sha256"] != reader.used[path.resolve()] or selection.get("calibration_or_scoring_used") is not False:
                raise ValueError("Checkpoint selection binding or scope differs.")
            phases = ("training", "calibration", "scoring") if gate.get("passed") else ("training",)
            arms[arm] = {"directory": directory, "run": run, "reused": reused, "external": external, "selection": selection,
                "history": reader.rows(run / "training_history.csv"), "config": reader.json(run / "run_config.json"),
                "attempts": {phase: reader.json(directory / f"{phase}.attempts.json")["attempts"] for phase in phases},
                "budgets": {stage: reader.json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")},
                "exposure": reader.json(run / "sampling_exposure_consumed.json")}
        pairs[int(seed)] = {"report": report, "gate": gate, "policy": policy, "arms": arms}
    software = reader.json(study / "software_verification.json")
    if not software.get("checks") or not all(row.get("passed") is True for row in software["checks"]): raise ValueError("Software verification failed.")
    for key, json_record in (("logs_sha256", False), ("attempt_records_sha256", True)):
        for name, expected in software.get(key, {}).items():
            path = local_path(name, study); reader.json(path) if json_record else reader.text(path)
            if reader.used[path] != expected: raise ValueError("Software evidence hash changed.")
    if any(row.get("log") not in software.get("logs_sha256", {}) for row in software["checks"]): raise ValueError("Unbound software log.")
    bundle = {"study": study, "completion": complete, "plan": plan, "result": result, "audit": audit,
        "remaining": linked["remaining_audit"], "gradient": linked["gradient_audit"], "gradient_plan": linked["gradient_plan"],
        "support": support, "baseline": baseline, "pairs": pairs, "software": software, "verification": reader.verification,
        "evidence_sha256": {str(path): digest for path, digest in reader.used.items()}}
    validate_bundle(bundle); return bundle


def metric_table(values, label="Arm"):
    return table([label, "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC-AUC", "Confusion matrix [[TN,FP],[FN,TP]]"],
        [[name, *[percent(item[key]) for key in ("sensitivity", "specificity", "precision", "accuracy", "balanced_accuracy")],
            number(item["pr_auc"]), number(item["roc_auc"]), item["confusion_matrix"]] for name, item in values])


def render(bundle):
    study, plan, result, pairs = (bundle[key] for key in ("study", "plan", "result", "pairs"))
    remaining, gradient, support = (bundle[key] for key in ("remaining", "gradient", "support"))
    accepted = result["decision"].get("accepted", False)
    sections = ["# BCN false-positive audit and controlled auxiliary-loss experiment",
        "The fixed increased-auxiliary candidate " + ("established a repeated-seed development gain." if accepted else "was rejected under the predefined rules."),
        "These are reused development data. No independent clinical confirmation, automatic promotion or released-model replacement is established.",
        "Completed " + eastern(bundle["completion"].get("completed_at")) + ". " + file_link("Frozen plan", study / "experiment_plan.json") + "; " + file_link("Decision", study / "study_result.json") + ".",
        "## Fitting-only cause investigation",
        "Original fitting-only held-out-group OOF models supplied the error audit. Counts below describe historical diagnostic models, not new candidate performance. Non-melanoma includes other cancers. No labels were clinically readjudicated.",
        table(["Diagnosis", "All BCN OOF false positives", "Outside heavy-border category"],
            [[diagnosis, count, remaining["BCN_nonheavy_FP_diagnosis_counts"].get(diagnosis, 0)] for diagnosis, count in remaining["BCN_FP_diagnosis_counts"].items()]),
        table(["Historical BCN FP subset", "Recorded lesions", "Multiple views", "Every view positive", "Majority positive", "Mixed calls across views"],
            [[label, *[remaining[key][field] for field in ("n", "multiview", "all_views_positive", "majority_positive", "mixed_view_predictions")]]
                for label, key in (("All false positives", "BCN_FP_multiview_summary"), ("Outside heavy-border category", "BCN_nonheavy_FP_multiview_summary"))]),
        "Repeated high scores across lesion views weaken a single-photo outlier explanation. They do not distinguish morphology, magnification, device or label ambiguity. Probability agreement between heads does not establish gradient compatibility.",
        "## Local gradient diagnostic and fixed candidate",
        "At unchanged fitting-only OOF checkpoints, the diagnostic compared binary BCE gradients gB with weighted auxiliary CE gradients gA=.25*dCE at shared features and projection parameters. q=dot(gB,gA)/||gB||²; negative q indicates local opposition. No optimizer steps were taken.",
        "Original diagnostic rule for considering auxiliary removal (failed): " + bundle["gradient_plan"]["relevance_gate"],
        "The zero-weight proposal was rejected before training. The increased-weight hypothesis was selected after inspecting these fitting-only results; it was not preregistered by the original gradient diagnostic. The fixed weight 0.5 is a pragmatic pilot choice, not an estimated optimum or promised improvement. No outer labels selected it.",
        table(["Fold", "Stratum", "Gradient location", "Valid samples", "Mean cosine", "Mean q", "Opposing fraction", "Combined reversal fraction"],
            [[row["fold"], row["stratum"], location, row[location]["valid_count"], number(row[location]["mean_cosine"]), number(row[location]["mean_q"]),
                percent(row[location]["conflict_fraction"]), percent(row[location]["reversal_fraction"])]
                for row in gradient["groups"] if row["diagnosis"] == "ALL" for location in ("feature", "projection_parameters")]),
        "Diagnostic limitations: " + " ".join(gradient["limits"]),
        "The auxiliary directions aligned on average with sampled false-positive and melanoma gradients in both folds. Counterevidence matters: true-negative gradients opposed the binary objective in fold 0, while fold 1 differed. Increasing auxiliary strength may create new false positives. The table retains these true-negative groups; enriched samples are not population estimates.",
        "Only auxiliary diagnosis loss weight changes from 0.25 to 0.5. Both arms use the unchanged original trainer, full model topology, sampling, preprocessing, augmentation, BCE, optimizer, fresh ImageNet initialization, 2 head plus 4 fine-tuning epochs and all 24,000 image draws. The auxiliary output is trained in both arms; this study evaluates the direct melanoma head and establishes no clinical diagnosis claim. Seed 42 reuses the fixed verified historical control.",
        "## Evaluation and stopping rules",
        "Checkpoint selection maximizes inner specificity at95% sensitivity with earliest-stage/epoch ties. Strict improvement over matched control is required before fresh calibration/scoring. Separate calibration groups set a global97.5%-recall threshold, frozen before scoring. Protected test/HIBA/external cohorts remain unused.",
        "Acceptance requires ≥20% fewer false positives versus both control and natural reference, ≥95% scored melanoma sensitivity, no extra total melanoma misses, higher accuracy and balanced accuracy; each-source sensitivity/specificity loss≤3pp and extra misses≤1. BCN specificity must strictly increase. Only a full pilot pass authorizes exactly seeds137/314; every repeat must retain the safety/accuracy/source/BCN guards, mean FP reduction≥20%, and each paired specificity95%CI lower bound>0.",
        "Completed seeds: " + ", ".join(map(str, result["completed_seeds"])) + ". Unattempted seeds: " + (", ".join(map(str, result["unattempted_seeds"])) or "none") + ".",
        "Saved decision: " + str(result["decision"].get("reason", accepted)) + "."]
    for seed, pair in pairs.items():
        sections += [f"## Seed {seed}: descriptive aggregate inner selection",
            f"Support: {support['melanoma']} melanoma and {support['non_melanoma']} non-melanoma recorded lesion IDs. These same labels selected the checkpoint and inner operating threshold. Results are selection-biased, aggregate across sources, and not a separately calibrated sensitivity claim.",
            metric_table([(LABELS[arm], inner_metrics(record, support)) for arm, record in pair["arms"].items()])]
        if not pair["gate"]["passed"]:
            sections += ["The inner gate failed. No new calibration threshold, outer scored metrics, source-specific candidate operating results, or outer bootstrap was produced for this pair."]
            continue
        report = pair["report"]
        sections += [f"## Seed {seed}: separately calibrated development scoring",
            "PR-AUC is average precision (AP). Confusion matrices are [[TN,FP],[FN,TP]].",
            metric_table([(LABELS[arm], report["scoring"][arm]["metrics"]) for arm in ARMS])]
        for source in sorted(report["scoring"]["control"]["by_source"]):
            sections += ["Source: " + source, metric_table([(LABELS[arm], report["scoring"][arm]["by_source"][source]) for arm in ARMS])]
        sections += [table(["Comparator", "FP reduction", "Original gates", "Failed gates"], [[LABELS[reference], percent(item["false_positive_reduction_fraction"]),
            item["passed"], "; ".join(key for key, passed in item["gates"].items() if not passed) or "none"] for reference, item in report["comparisons"].items()]),
            "Added BCN specificity gate: " + ("pass" if report["bcn_specificity_strictly_higher_vs_control"] else "fail") + ".",
            table(["Comparator", "Sensitivity change95%CI", "Specificity change95%CI", "Accuracy change95%CI", "Balanced accuracy change95%CI", "Relative FP reduction95%CI"],
                [[LABELS[reference], *[interval(values[key]) for key in ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change")],
                    interval(values["false_positive_reduction_fraction"], "% relative")] for reference, values in report["bootstrap"]["comparisons"].items()]),
            "Frozen thresholds: " + "; ".join(LABELS[arm] + "=" + str(value) for arm, value in report["thresholds"].items()) + ". Frozen " + eastern(pair["policy"]["frozen_at"]) + ". Cached control scores predate this policy. This is explicitly reused evidence."]
    scored = [seed for seed, pair in pairs.items() if pair["gate"]["passed"]]
    sections += ["## Uncertainty and remaining bottleneck",
        ("For scored pairs only, 2,000 paired group-bootstrap replicates separately resampled calibration/scoring groups and refit thresholds. Intervals condition on fitted models and omit adaptive development selection. The independent verifier checks bindings and point metrics, not a second bootstrap." if scored else
         "No outer bootstrap was run. The single-seed inner results provide no independent or repeated-seed confidence interval. The failed gate prevented further evaluation."),
        "This tests one fixed auxiliary-loss increase. Local inference-mode gradient opposition is not proof of training-time causation, and a failed candidate does not identify whether morphology, acquisition variation or label uncertainty is the remaining primary limitation. Missing patient IDs and DERM image proxies limit independence. No eligible untouched confirmation cohort was established."]
    checkpoints, epochs, budgets, attempts, links = [], [], [], [], []; elapsed = 0.; runs = 0
    for seed, pair in pairs.items():
        for arm, record in pair["arms"].items():
            label = LABELS[arm] + (" (cached Nov4)" if record["reused"] else ""); runs += int(not record["reused"])
            selected = record["selection"]["selected"]
            for choice in record["selection"]["candidates"]: checkpoints.append([seed, label, choice["stage"], choice["epoch_one_based"], number(choice["score"]), "selected" if choice["sha256"] == selected["sha256"] else "not selected", choice["sha256"]])
            for row in record["history"]: epochs.append([seed, label, row["stage"], int(row["epoch"]) + 1, number(float(row["val_operating_score"])), number(float(row["val_lesion_pr_auc"])), number(float(row["val_lesion_roc_auc"]))])
            for stage, budget in record["budgets"].items(): budgets.append([seed, label, stage, *[budget[key] for key in ("epochs", "microbatches", "optimizer_updates", "optimizer_update_shortfall", "image_draws")]])
            for phase, records in record["attempts"].items():
                for index, attempt in enumerate(records, 1):
                    duration = attempt.get("elapsed_seconds")
                    if duration is not None and not record["reused"]: elapsed += duration
                    attempts.append([seed, label, phase, index, eastern(attempt.get("started_at")), eastern(attempt.get("finished_at")), "not recorded" if duration is None else f"{duration/60:.2f}", attempt["status"]])
            targets = [("Selection", record["directory"] / "selection.json"), ("Checkpoint", local_path(selected["checkpoint"])), ("Resumable run", record["run"]), ("Configuration", record["run"] / "run_config.json"), ("Consumed exposure", record["run"] / "sampling_exposure_consumed.json")]
            if pair["gate"]["passed"]: targets += [(role + " predictions", record["directory"] / role / "predictions.csv") for role in ("calibration", "scoring")]
            links.append(f"Seed {seed}, {label}: " + "; ".join(file_link(name, path) for name, path in targets) + ".")
    sections += ["## Attempted checkpoints, budgets and runtime",
        table(["Seed", "Arm", "Stage", "Best epoch", "Inner specificity@95%", "Selection", "SHA256"], checkpoints),
        table(["Seed", "Arm", "Stage", "Epoch", "Inner specificity@95%", "AP", "ROC-AUC"], epochs),
        table(["Seed", "Arm", "Stage", "Epochs", "Microbatches", "Applied updates", "Skipped updates", "Image draws"], budgets),
        table(["Seed", "Arm", "Phase", "Attempt", "Started Eastern", "Finished Eastern", "Recorded minutes", "Status"], attempts),
        f"New training runs: {runs}. Recorded new-phase time: {elapsed/60:.2f} minutes, excluding audit, verification and orchestration. Historical unfinished attempt statuses are retained if a process was interrupted.",
        "## Verification and saved artifacts",
        f"Independent verification passed {bundle['verification']['checks_performed']} checks across {bundle['verification']['artifact_hashes_checked']} hashed artifacts and {bundle['verification']['completion_markers_checked']} completion markers. This renderer rechecks every consumed input against that verification.",
        file_link("Final verification", study / "final_verification.json") + "; " + file_link("Fitting-only audit bindings", study / "audit/audit.json") + "; " + file_link("Report provenance", study / "report_provenance.json") + ".",
        "Clean natural reference SHA256: " + NATURAL_SHA + ". Its longer historical budget is not the matched causal comparison. Archived v0.1 SHA256: " + RELEASE_SHA + "; preserved and never used for initialization."]
    if bundle["software"]: sections += [table(["Software check", "Tests", "Passed", "Log"], [[row["name"], row.get("tests", "not recorded"), row["passed"], file_link("Log", local_path(row["log"], study))] for row in bundle["software"]["checks"]])]
    return "\n\n".join(sections + links) + "\n"


def write_report(study=DEFAULT_STUDY, destination=DEFAULT_REPORT):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower() != ".md": raise ValueError("Report destination must be Markdown inside archive.")
    bundle = load_evidence(study); encoded = render(bundle).encode("utf-8"); digest = hashlib.sha256(encoded).hexdigest()
    if destination.exists() and destination.read_bytes() != encoded: raise ValueError("Existing differing report is preserved.")
    provenance = {"report_path": str(destination), "report_sha256": digest, "renderer_sha256": file_hash(Path(__file__)),
        "evidence_sha256": bundle["evidence_sha256"], "independent_verification_passed": True, "publication_or_promotion": False,
        "clinical_confirmation": False, "unscored_seeds": bundle["result"]["unscored_seeds"], "bootstrap_independently_rerun_by_renderer": False,
        "descriptive_inner_results": {str(seed): {arm: inner_metrics(record, bundle["support"]) for arm, record in pair["arms"].items()} for seed, pair in bundle["pairs"].items()}}
    path = Path(study) / "report_provenance.json"
    if path.exists() and read_json(path) != provenance: raise ValueError("Existing differing report provenance is preserved.")
    destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(encoded)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"); return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT); args = parser.parse_args()
    value = write_report(args.study, args.report)
    print(json.dumps({key: value[key] for key in ("report_path", "report_sha256", "unscored_seeds")}, indent=2))
