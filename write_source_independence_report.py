"""Report the completed source/class independence study from verified artifacts only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import write_source_allocation_report as common

ROOT = common.ROOT
DEFAULT_STUDY = ROOT / "artifacts/source_independence_20261106"
DEFAULT_REPORT = ROOT / "SOURCE_INDEPENDENCE_STUDY_20261106.md"
LABELS = {"control": "Matched control", "candidate": "Source independent sampling",
          "natural_reference": "Clean natural reference"}


def load_evidence(study=DEFAULT_STUDY):
    study = Path(study).resolve()
    bound = common.VerifiedRecords(study)
    complete = bound.json(study / "study_complete.json")
    plan = bound.json(study / "experiment_plan.json")
    result = bound.json(study / "study_result.json")
    audit = bound.json(study / "audit/source_independence_audit.json")
    if not all(name in audit for name in ("metadata_audit", "diagnosis_standardization", "source_label_association")):
        raise ValueError("Cause audit lacks metadata, diagnosis-standardized errors or source-label evidence.")
    bound.json(study / "audit/audit_complete.json")
    baseline = bound.json(study / "baseline/baseline_verification.json")
    if baseline["checkpoint_sha256"] != common.NATURAL_SHA:
        raise ValueError("Unexpected natural reference lineage.")
    pairs = {}
    for seed in result["completed_seeds"]:
        directory = study / f"seed_{seed}"
        report = bound.json(directory / "report.json")
        policy = bound.json(directory / "frozen_operating_policy.json")
        arms = {}
        for arm in ("control", "candidate"):
            reused = seed == 42 and arm == "control"
            arm_dir = directory / arm
            if reused:
                reuse = bound.json(arm_dir / "external_control.json")
                arm_dir = common.local_path(reuse["origin_control_directory"])
                if reuse["reuse_kind"] != "external_completed_control" or arm_dir != common.CONTROL_ORIGIN.resolve():
                    raise ValueError("Unexpected cached control origin.")
            training = bound.json(arm_dir / "training_complete.json")
            run = common.local_path(training["run_dir"])
            if run.parent != (arm_dir / "training").resolve():
                raise ValueError("Run escapes its verified arm directory.")
            selection = bound.json(arm_dir / "selection.json")
            if selection.get("calibration_or_scoring_used") is not False:
                raise ValueError("Checkpoint selection used outer evaluation data.")
            arms[arm] = {"directory": arm_dir, "run": run, "reused": reused,
                "selection": selection, "history": bound.rows(run / "training_history.csv"),
                "config": bound.json(run / "run_config.json"),
                "budgets": {stage: bound.json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")},
                "attempts": {phase: bound.json(arm_dir / f"{phase}.attempts.json")["attempts"]
                             for phase in ("training", "calibration", "scoring")},
                "exposure": bound.json(run / "sampling_exposure_consumed.json")}
        pairs[seed] = {"report": report, "policy": policy, "arms": arms}
    common.validate_completed_records(complete, plan, result, pairs, audit)
    software = bound.json(study / "software_verification.json")
    if not software.get("checks") or not all(x.get("passed") is True for x in software["checks"]):
        raise ValueError("Software checks are incomplete or failed.")
    for name, sha in software["logs_sha256"].items():
        path = common.local_path(name, study)
        bound.text(path)
        if bound.used[path] != sha:
            raise ValueError("Software log binding differs.")
    if any(x.get("log") not in software["logs_sha256"] for x in software["checks"]):
        raise ValueError("Software check lacks a bound log.")
    return {"study": study, "completion": complete, "plan": plan, "result": result,
            "audit": audit, "pairs": pairs, "software": software, "verification": bound.verification,
            "evidence_sha256": {str(p): sha for p, sha in bound.used.items()}}


def render(bundle):
    study, result, audit, pairs = (bundle[k] for k in ("study", "result", "audit", "pairs"))
    robust = result["decision"].get("robust_development_success", False)
    pilot = pairs[42]["report"]["pilot_success"]
    text = ["# Source independent sampling study results",
        ("The candidate met the predefined repeated-seed development criteria." if robust else
         "The candidate did not establish a robust development improvement under the predefined criteria."),
        ("The pilot passed and its two conditional matched repeats were completed." if pilot else
         "The pilot failed; the predefined conditional repeat seeds were not run."),
        "The goal is fewer false positives while preserving at least 95% melanoma sensitivity. "
        "All results use repeatedly inspected development data; they do not establish independent clinical performance. "
        "No released model was replaced or published.",
        f"Completed {common.eastern(bundle['completion']['completed_at'])}. "
        + common.file_link("Frozen plan", study / "experiment_plan.json") + ".",
        "## Cause investigation and intervention",
        "The confirmed implementation property is a source-label association in training exposure: the original sampler "
        "allocates different source shares to the melanoma and non-melanoma classes. This is not by itself proof that "
        "the model exploits source appearance, or that the association causes its diagnostic errors. The previous "
        "source-allocation intervention strengthened that association while moving false alarms in the corresponding "
        "directions. This new hypothesis was chosen after those development results were known.",
        "The numerical candidate weights use fitting metadata only. For each source, q = 0.75 × control negative-source "
        "weight + 0.25 × control melanoma-source weight. Both classes use the same q. This makes expected melanoma "
        "exposure 25% within every source, preserves expected total source exposure, and retains the original conditional "
        "patient-to-lesion-to-photo sampler. Integer stage quotas can change a source total by one draw. "
        "Architecture, losses, initialization, preprocessing, and training budget are matched. Source identity is not "
        "required as a model input at inference."]
    associations = audit["source_label_association"]
    prior_rows, signal_rows = [], []
    for arm, details in associations.items():
        for row in details["source_rows"]:
            prior_rows.append([arm, row["source"], row["negative_draws"], row["melanoma_draws"],
                               row["total_draws"], common.percent(row["p_melanoma_given_source"])])
        signal_rows.append([arm, common.number(details["source_only_roc_auc"]),
                            common.number(details["source_only_ap"]), common.number(details["mutual_information_bits"])])
    text += [common.table(["Recipe", "Source", "Non-MEL draws", "MEL draws", "Total draws", "MEL fraction"], prior_rows),
        common.table(["Recipe", "Source-only ROC AUC", "Source-only AP", "Mutual information bits"], signal_rows),
        "Source-only metrics above predict training-draw labels from dataset identity alone. They are sampler "
        "descriptions, not measured diagnostic performance of the image model.",
        common.file_link("Fitting-only metadata and OOF error audit", study / "audit/source_independence_audit.json") + ". "
        "OOF predictions exclude the scored fitting groups from model fitting and checkpoint selection, but have "
        "already been inspected in development. Diagnosis-standardized differences remain associations: acquisition, "
        "case difficulty, uncertain labels and incomplete patient identities are not causally separated by this audit."]
    if "diagnosis_standardization" in audit:
        standard = audit["diagnosis_standardization"]
        text += [common.table(["Source", "Shared-diagnosis negative IDs", "Raw OOF FPR", "Diagnosis-standardized OOF FPR"],
            [[x["source"], x["support"], common.percent(x["raw_fpr"]), common.percent(x["standardized_fpr"])]
             for x in standard["by_source"]]),
            "The same pooled diagnosis weights are applied to " + ", ".join(standard["common_diagnoses"]) +
            ". These are descriptive fitting-only error rates from two different fold models and their saved thresholds, "
            "not final-model sensitivity or specificity."]
    if "metadata_audit" in audit:
        metadata = audit["metadata_audit"]
        text += [f"The mapping audit found {metadata['mapping_disagreements']} binary-target/diagnosis disagreements "
                 f"among {metadata['images']} fitting images. Consistent encoding does not establish clinical label correctness."]
    if "oof_summary" in audit:
        summary = audit["oof_summary"]
        text += [f"The historical OOF audit missed {summary['false_negatives']} of {summary['positive_ids']} "
            f"melanoma IDs, giving {common.percent(1-summary['false_negatives']/summary['positive_ids'])} descriptive "
            "sensitivity. That audit did not meet the 95% target; it supplies diagnostic evidence for this experiment, "
            "not a successful model result."]
    text += [
        "## Evaluation rules",
        "The seed-42 matched control reuses its verified November 4 checkpoint and cached predictions. Its outcomes "
        "were already known, so this is not a newly blinded or contemporaneously trained control. Fresh matched repeat "
        "pairs, if authorized by all pilot gates, use seeds 137 and 314. All matched models start from ImageNet; no "
        "historical project checkpoint initializes them.",
        "Fitting, inner checkpoint selection, calibration and scoring groups retain their established identities. "
        "Checkpoint selection uses inner direct-head specificity at 95% sensitivity. Separate calibration fixes "
        "a 97.5% empirical sensitivity threshold before fresh scored inference. The same 300-pixel single-view recipe "
        "aggregates image scores as sigmoid of the mean clipped logits per recorded lesion ID. There is no scored-label "
        "threshold adjustment, source-specific threshold, ensemble or score-blending search.",
        "Acceptance requires at least 20% fewer false positives against both matched control and natural reference, "
        "at least 95% scored sensitivity, no additional total misses, and higher overall and balanced accuracy. "
        "Each source may lose at most 3 percentage points of sensitivity and one detection, and at most 3 points "
        "of specificity. No-extra-miss acceptance is stricter than the nominal 95% sensitivity target. "
        "Failed experiments retain these rules.",
        "## Scored development results",
        "Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC is average precision (AP). Non-melanoma includes "
        "some other skin cancers; this binary task does not determine whether a lesion is harmless."]
    headers = ["Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "PR-AUC AP", "ROC AUC", "Confusion matrix"]
    for seed, pair in pairs.items():
        report = pair["report"]
        text += [f"### Seed {seed}", common.table(headers, [common.metric_row(LABELS[a], report["scoring"][a]["metrics"]) for a in LABELS])]
        source_rows = []
        for source in sorted(report["scoring"]["control"]["by_source"]):
            for arm in LABELS:
                source_rows.append([source, *common.metric_row(LABELS[arm], report["scoring"][arm]["by_source"][source])])
        text += [common.table(["Source", *headers], source_rows),
                 "Frozen thresholds: " + "; ".join(f"{LABELS[a]} {v:.9g}" for a, v in pair["policy"]["thresholds"].items()) + "."]
        decisions, uncertainty = [], []
        for reference, comparison in report["comparisons"].items():
            failed = [name for name, value in comparison["gates"].items() if not value]
            for source, detail in comparison["by_source"].items():
                failed += [source + ": " + name for name, value in detail["checks"].items() if not value]
            decisions.append([LABELS[reference], common.percent(comparison["false_positive_reduction_fraction"]),
                              comparison["passed"], "; ".join(failed) or "none"])
            ci = report["bootstrap"]["comparisons"][reference]
            uncertainty.append([LABELS[reference], *[common.interval(ci[k]) for k in
                ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change")],
                common.interval(ci["false_positive_reduction_fraction"], "% relative reduction")])
        text += [common.table(["Reference", "FP reduction", "All gates pass", "Failed gates"], decisions),
                 common.table(["Reference", "Sensitivity change 95% CI", "Specificity change 95% CI", "Accuracy change 95% CI", "Balanced accuracy change 95% CI", "FP reduction 95% CI"], uncertainty)]
    text += ["Intervals use 2,000 paired group-bootstrap replicates, separately resampling calibration and scoring "
        "groups and refitting the fixed calibration rule. They condition on fitted models, omit full training and "
        "adaptive research variation, and cannot turn reused development data into independent confirmation. "
        "The verifier recomputes point metrics and checks interval bindings without independently rerunning the bootstrap.",
        f"Completed seeds: {result['completed_seeds']}. Unattempted conditional seeds: {result['unattempted_seeds']}.",
        "## Attempted models and reproducibility"]
    stages, epochs, budgets, runtime, exposure, links = [], [], [], [], [], []
    new_seconds = 0.
    for seed, pair in pairs.items():
        for arm, record in pair["arms"].items():
            label = LABELS[arm] + (" (cached)" if record["reused"] else "")
            selected = record["selection"]["selected"]
            for row in record["selection"]["candidates"]:
                stages.append([seed, label, row["stage"], row["epoch_one_based"], common.number(row["score"]),
                               "selected" if row["sha256"] == selected["sha256"] else "not selected", row["sha256"]])
            for row in record["history"]:
                epochs.append([seed, label, row["stage"], int(float(row["epoch"])) + 1,
                               row.get("val_operating_score"), row.get("val_lesion_pr_auc"), row.get("val_lesion_roc_auc")])
            for stage, row in record["budgets"].items():
                budgets.append([seed, label, stage, row["microbatches"], row["optimizer_updates"],
                                row["optimizer_update_shortfall"], row["image_draws"]])
            for phase, attempts in record["attempts"].items():
                for attempt, row in enumerate(attempts, 1):
                    seconds = float(row.get("elapsed_seconds", 0))
                    if not record["reused"]:
                        new_seconds += seconds
                    runtime.append([seed, label, phase, attempt, common.eastern(row.get("started_at")),
                                    common.eastern(row.get("finished_at")), f"{seconds/60:.2f}", row.get("status")])
            exposure += [[seed, label, row["source"], row["target"], row["draws"]] for row in record["exposure"]["class_source"]]
            links.append(f"Seed {seed}, {label}: " + "; ".join([
                common.file_link("Selected checkpoint", common.local_path(selected["checkpoint"])),
                common.file_link("Resumable run", record["run"]),
                common.file_link("Configuration", record["run"] / "run_config.json"),
                common.file_link("Calibration predictions", record["directory"] / "calibration/predictions.csv"),
                common.file_link("Scored predictions", record["directory"] / "scoring/predictions.csv")]) + ".")
    text += [common.table(["Seed", "Arm", "Stage", "Best epoch", "Selection specificity at 95%", "Decision", "SHA256"], stages),
        common.table(["Seed", "Arm", "Stage", "Epoch", "Selection specificity at 95%", "Selection AP", "Selection ROC AUC"], epochs),
        common.table(["Seed", "Arm", "Stage", "Microbatches", "Applied updates", "Skipped updates", "Image draws"], budgets),
        "Each run uses two head and four fine-tuning epochs, 1,000 microbatches per epoch, batch four and gradient "
        "accumulation four: 24,000 image draws and 1,500 nominal updates. Mixed-precision overflow can skip an update; "
        "consumed batches and actual optimizer applications are reported separately.",
        common.table(["Seed", "Arm", "Phase", "Attempt", "Started Eastern", "Finished Eastern", "Recorded minutes", "Status"], runtime),
        f"New recorded training/inference phase time totals {new_seconds/60:.2f} minutes, excluding cached control time and orchestration.",
        common.table(["Seed", "Arm", "Source", "Melanoma target", "Consumed draws"], exposure),
        "## Interpretation and remaining limits",
        "This experiment tests one sampler mechanism. Even a passing result would not establish a single exclusive "
        "cause, while a failure would reject this intervention under the tested budget without proving technological "
        "impossibility. Source acquisition, difficulty and label quality remain entangled in the available data. "
        "Medical labels were not changed without adjudication.",
        "The clean natural reference used a substantially longer training budget and historical reused-validation "
        "selection; it is an absolute development benchmark rather than the causally matched control. Its checkpoint "
        f"SHA256 is {common.NATURAL_SHA}. The archived v0.1 checkpoint {common.RELEASE_SHA} belongs to the historical "
        "exposed lineage and initializes neither matched arm. Failed SIIM diversity, capped hard-negative exposure, "
        "recorded-lesion source allocation, frozen-head, fusion and ensemble studies remain failures under their own rules.",
        "Known patients and lesions remain grouped where identifiers permit. HAM and BCN patient identifiers are "
        "missing, and DERM lesion IDs include image proxies. No genuinely eligible untouched independent cohort "
        "was established; no test/HIBA or protected external images were evaluated.",
        "## Verification"]
    v = bundle["verification"]
    text += [f"Independent saved-artifact verification passed {v['checks_performed']} checks across "
        f"{v['artifact_hashes_checked']} hashes and {v['completion_markers_checked']} completion markers.",
        common.table(["Software check", "Tests", "Passed", "Log"], [[x["name"], x.get("tests"), x["passed"],
            common.file_link("Log", common.local_path(x["log"], study))] for x in bundle["software"]["checks"]]),
        "Suite counts may overlap; software checks are not evidence of predictive improvement.",
        common.file_link("Final verification", study / "final_verification.json") + "; "
        + common.file_link("Report provenance", study / "report_provenance.json") + ".", *links]
    return "\n\n".join(text) + "\n"


def write_report(study=DEFAULT_STUDY, destination=DEFAULT_REPORT):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower() != ".md":
        raise ValueError("Report destination must be Markdown inside the archive workspace.")
    bundle = load_evidence(study)
    encoded = render(bundle).encode("utf-8")
    sha = hashlib.sha256(encoded).hexdigest()
    provenance = {"report_path": str(destination), "report_sha256": sha,
        "evidence_sha256": bundle["evidence_sha256"], "renderer_sha256": common.file_hash(Path(__file__)),
        "common_renderer_sha256": common.file_hash(Path(common.__file__)),
        "independent_verification_passed": True, "publication_or_promotion": False,
        "clinical_confirmation": False, "bootstrap_independently_rerun_by_renderer": False}
    marker = Path(study) / "report_provenance.json"
    if destination.exists() and destination.read_bytes() != encoded:
        raise ValueError("Existing differing report is preserved.")
    if marker.exists() and common.read_json(marker) != provenance:
        raise ValueError("Existing differing report provenance is preserved.")
    destination.write_bytes(encoded)
    marker.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = write_report(args.study, args.report)
    print(json.dumps({k: result[k] for k in ("report_path", "report_sha256", "publication_or_promotion")}, indent=2))
