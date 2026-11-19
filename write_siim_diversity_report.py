"""Render verified completed SIIM results locally, without inference or selection."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re

import pandas as pd

from artifact_io import atomic_output
from compare_model_runs import file_hash
from foundation_common import ROOT, fingerprint, runtime_path, save_json
from run_siim_diversity_study import verify_marker

DEFAULT_STUDY = ROOT / "artifacts/siim_diversity_20261104"
DEFAULT_REPORT = ROOT / "SIIM_DIVERSITY_STUDY_20261104.md"
ARM_NAMES = {"control": "Matched control", "siim": "SIIM addition", "natural_reference": "Natural reference"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_path(value):
    value = str(value).replace("\\", "/")
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", value)
    if os.name == "nt" and match:
        return Path(match.group(1).upper() + ":/" + match.group(2))
    return runtime_path(value)


def load_evidence(study):
    study = Path(study).resolve()
    if not (study / "study_complete.json").is_file():
        raise ValueError("A completed study is required before writing its result report.")
    completion = verify_marker(study, "study_complete.json")
    if completion.get("status") != "complete":
        raise ValueError("The study is not complete.")
    plan, result = read_json(study / "experiment_plan.json"), read_json(study / "study_result.json")
    evidence = {study / "study_complete.json": file_hash(study / "study_complete.json")}
    for name, expected in plan["input_sha256"].items():
        path = ROOT / name.replace("\\", "/")
        if not path.resolve().is_relative_to(ROOT.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Frozen study input changed: {name}")
        evidence[path] = expected
    for name, expected in plan["code_sha256"].items():
        path = study / "code_snapshot" / name
        if file_hash(path) != expected:
            raise ValueError(f"Frozen study source snapshot changed: {name}")
        evidence[path] = expected
    data_completion = verify_marker(study / "data", "data_complete.json")
    integrity = data_completion["image_verification"]
    if integrity.get("status") != "complete" or integrity["images_verified"] != integrity["total_images"] or integrity["bytes_verified"] != integrity["total_expected_bytes"]:
        raise ValueError("Preparation image verification is incomplete.")
    software = read_json(study / "software_verification.json")
    evidence[study / "software_verification.json"] = file_hash(study / "software_verification.json")
    for name, expected in software["logs_sha256"].items():
        path = study / name
        if not path.resolve().is_relative_to(study) or file_hash(path) != expected:
            raise ValueError(f"Software verification log changed: {name}")
        evidence[path] = expected
    evidence[study / "preparation_tests.log"] = file_hash(study / "preparation_tests.log")
    baseline = read_json(study / "baseline/baseline_verification.json")
    for row in baseline["verified_artifact_bindings"]:
        path = ROOT / row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Verified baseline artifact changed: {row['file']}")
        evidence[path] = row["sha256"]
    for name, expected in baseline["reviews_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Baseline review changed: {name}")
        evidence[ROOT / name] = expected
    baseline_run = ROOT / baseline["baseline_run"]
    config = read_json(baseline_run / "run_config.json")
    epochs = sum(len(pd.read_csv(baseline_run / f"training_{stage}.csv")) for stage in ("head", "finetune"))
    rows = len(pd.read_csv(baseline_run / "train_split.csv", usecols=["image_id"]))
    baseline_batches = (config.get("steps_per_epoch") or math.ceil(rows / config["batch_size"])) * epochs
    prior_path = ROOT / "artifacts/progress_review_20261007/natural_comparison_v2/development_report.json"
    if prior_path not in evidence:
        raise ValueError("Prior comparison lacks baseline verification binding.")
    pairs = {}
    for seed in result["completed_seeds"]:
        directory = study / f"seed_{seed}"
        verify_marker(directory, "pair_complete.json")
        report = read_json(directory / "report.json")
        if report.get("seed") != seed or report.get("plan_fingerprint") != fingerprint(plan):
            raise ValueError("Pair report is not bound to its seed and frozen plan.")
        arms = {}
        for arm in ("control", "siim"):
            arm_dir = directory / arm
            marker = verify_marker(arm_dir, "training_complete.json")
            run = local_path(marker["run_dir"]).resolve()
            if not run.is_relative_to((arm_dir / "training").resolve()):
                raise ValueError("Training run escapes the declared study arm.")
            selection = read_json(arm_dir / "selection.json")
            selected = local_path(selection["selected"]["checkpoint"])
            if file_hash(selected) != selection["selected"]["sha256"]:
                raise ValueError("Selected checkpoint changed.")
            arms[arm] = {"selection": selection, "run": run, "config": read_json(run / "run_config.json"),
                "exposure": read_json(run / "sampling_exposure_consumed.json"),
                "budgets": {stage: read_json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")},
                "attempts": {phase: read_json(arm_dir / f"{phase}.attempts.json")["attempts"]
                    for phase in ("training", "calibration", "scoring")}}
            details = arms[arm]
            if details["exposure"]["status"] != "consumed_completed_epochs":
                raise ValueError("Exposure report does not describe completed epochs.")
            if details["exposure"]["draws"] != sum(b["image_draws"] for b in details["budgets"].values()):
                raise ValueError("Consumed exposure and measured stage budgets disagree.")
        pairs[int(seed)] = {"report": report, "arms": arms}
    if not pairs or 42 not in pairs:
        raise ValueError("Completed study is missing its pilot result.")
    return {"study": study, "completion": completion, "plan": plan, "result": result,
        "baseline": baseline, "baseline_microbatches": baseline_batches, "prior": read_json(prior_path),
        "data": read_json(study / "data/data_audit.json"), "data_completion": data_completion,
        "software": software, "pairs": pairs,
        "evidence_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in evidence.items()}}


def percent(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def number(value):
    return "n/a" if value is None else f"{value:.4f}"


def table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]])


def matrix(metrics):
    return f"[[{metrics['true_negatives']}, {metrics['false_positives']}], [{metrics['false_negatives']}, {metrics['true_positives']}]]"


def interval(summary):
    if summary["lower_95"] is None:
        return "not estimable"
    return f"{100 * summary['lower_95']:+.2f} to {100 * summary['upper_95']:+.2f} pp"


def remaining_bottleneck(bundle):
    """Describe saved operating failures without retuning or asserting their cause."""
    paragraphs = []
    for seed, pair in sorted(bundle["pairs"].items()):
        report = pair["report"]
        candidate = report["scoring"]["siim"]
        metrics = candidate["metrics"]
        failures = []
        for reference, comparison in report["comparisons"].items():
            rejected = [name.replace("_", " ") for name, passed in comparison["gates"].items() if not passed]
            if rejected:
                failures.append(f"against {ARM_NAMES[reference]}: " + ", ".join(rejected))
        if failures:
            paragraphs.append(f"Seed {seed} failed " + "; ".join(failures) + ".")
        calibration_sensitivity = report["calibration"]["siim"]["metrics"]["sensitivity"]
        if metrics["sensitivity"] < report["scoring_sensitivity_target"]:
            paragraphs.append(f"Seed {seed} reached {percent(calibration_sensitivity)} calibration sensitivity but "
                f"{percent(metrics['sensitivity'])} scored sensitivity, missing {metrics['false_negatives']} of "
                f"{metrics['positive_support']} scored melanoma IDs. The calibration target did not carry over "
                "to the separate scoring groups. This observed shortfall does not identify its cause.")
        failed_fp = [ARM_NAMES[name] for name, comparison in report["comparisons"].items()
            if not comparison["gates"]["false_positives_reduced_at_least_20_percent"]]
        if failed_fp:
            prefix = "Despite meeting the scored sensitivity target, " if metrics["sensitivity"] >= report["scoring_sensitivity_target"] else "Alongside that sensitivity shortfall, "
            paragraphs.append(prefix + f"seed {seed} produced {metrics['false_positives']} false positives and failed "
                f"the required reduction against {', '.join(failed_fp)}. Specificity at high recall remains "
                "insufficient under the frozen policy; this result alone does not separate ranking limitations "
                "from conservative calibration, and no scored-data threshold adjustment was made.")
        sources = candidate["by_source"]
        evaluable = [(name, value) for name, value in sources.items() if value["specificity"] is not None]
        if evaluable:
            worst_name, worst = min(evaluable, key=lambda item: (item[1]["specificity"], item[0]))
            maximum_misses = max(value["false_negatives"] for value in sources.values())
            missed = ", ".join(f"{name} {value['false_negatives']}/{value['positive_support']}"
                for name, value in sorted(sources.items()) if value["false_negatives"] == maximum_misses)
            paragraphs.append(f"Seed {seed}'s lowest source specificity was {worst_name} at "
                f"{percent(worst['specificity'])} ({worst['false_positives']} false positives). "
                f"The largest source miss count was {missed} melanoma IDs. Counts reflect the recorded "
                "lesion units and the patient-group limitations above.")
    for reference, comparison in bundle["result"]["decision"].get("comparisons", {}).items():
        if "checks" in comparison:
            rejected = [name.replace("_", " ") for name, passed in comparison["checks"].items() if not passed]
            if rejected:
                paragraphs.append(f"The repeat decision against {ARM_NAMES[reference]} also failed: "
                    + ", ".join(rejected) + ".")
    selections = []
    for seed, pair in sorted(bundle["pairs"].items()):
        for arm, details in pair["arms"].items():
            selected = details["selection"]["selected"]
            fine = next(row for row in details["selection"]["candidates"] if row["stage"] == "finetune")
            planned = details["budgets"]["finetune"]["epochs"]
            boundary = "the last planned epoch" if fine["epoch_one_based"] == planned else "before the last planned epoch"
            selections.append(f"seed {seed} {ARM_NAMES[arm]} selected {selected['stage']} epoch "
                f"{selected['epoch_one_based']}; its best fine-tuning epoch was {fine['epoch_one_based']}/{planned}, {boundary}")
    paragraphs.append("Budget observation: " + "; ".join(selections) + ". A best checkpoint at the budget "
        "boundary is an observation, not evidence that more training would improve the scored outcome. "
        "This short pilot does not rule out a benefit from SIIM with longer training; the declared stopping rule still applies.")
    if bundle["result"]["decision"].get("robust_development_success"):
        paragraphs.append("No preregistered development acceptance gate remained failed. Independent confirmation "
            "on new, representative patients remains unresolved.")
    return paragraphs


def render_report(bundle, link):
    """Pure renderer accepting verified aggregate records and a link formatter."""
    study, plan, result, pairs = bundle["study"], bundle["plan"], bundle["result"], bundle["pairs"]
    baseline, data = bundle["baseline"], bundle["data"]
    derm = {row["study_role"]: row for row in data["partition_counts"]
        if row["source"] == "DERM12345" and row["study_role"] in {"calibration", "scored"}}
    derm_note = "DERM lesion IDs are image proxies."
    if set(derm) == {"calibration", "scored"}:
        scored, calibration = derm["scored"], derm["calibration"]
        derm_note += (f" Its {scored['melanoma_ids']} scored melanoma IDs come from "
            f"{scored['known_melanoma_patients']} known patients; calibration has "
            f"{calibration['melanoma_ids']} IDs from {calibration['known_melanoma_patients']} patients.")
        if scored["melanoma_ids"] and 1 / scored["melanoma_ids"] > .03:
            derm_note += " A single additional missed DERM ID exceeds the 3-percentage-point source limit."
    derm_note += " HAM and BCN lack complete patient identity."
    pilot = pairs[42]["report"]
    robust = bool(result["decision"].get("robust_development_success", False))
    if not pilot["pilot_success"]:
        conclusion = "The SIIM pilot did not pass the preregistered success criteria. The conditional repeat seeds were not run."
    elif robust:
        conclusion = "The SIIM addition passed the preregistered development criteria across all three matched seeds."
    else:
        conclusion = "The SIIM pilot passed, but the repeated comparisons did not establish the preregistered robust development result."
    sections = ["# SIIM diversity study results", conclusion + " The target is melanoma versus non-melanoma in clinical dermoscopy, with at least 95% sensitivity and fewer false alarms. These are reused development results; no clinical deployment or model replacement follows automatically.",
        f"Study completed {bundle['completion']['completed_at']}. " + link("Frozen experiment plan", study / "experiment_plan.json") + "; " + link("completion and decision", study / "study_result.json") + ".",
        "## Evaluation and comparison",
        "Both new arms start from ImageNet and use the same architecture, patient-aware sampling structure, initialization seed, training budget, and inner model-selection cohort. The intervention replaces 25% of each class's base-source exposure with SIIM data. Only the matched control isolates that intervention. The natural reference also differs in training duration, sampling allocation, and checkpoint-selection data.",
        "Original training groups are split 80% for fitting and 20% for checkpoint selection. Original validation groups are split once into calibration and scoring. Each model receives a threshold fitted only on calibration at 97.5% empirical sensitivity; scored sensitivity must still reach 95%. Scores use one image view and sigmoid of the mean clipped image logits per recorded lesion ID, without blend or temperature search. The natural reference was historically selected on this reused validation cohort.",
        table(["Role", "Source", "Recorded lesion IDs", "Melanoma IDs", "Split groups", "Known positive patients"],
            [[r["study_role"], r["source"], r["manifest_lesion_ids"], r["melanoma_ids"], r["split_groups"],
              r["known_melanoma_patients"] if r["known_patients"] else "unavailable"]
             for r in data["partition_counts"] if r["study_role"] in {"model_selection", "calibration", "scored"}]),
        derm_note + " " + link("Partition and identity audit", study / "data/data_audit.json") + ".",
        "## Matched scored results",
        "Confusion matrices are [[TN, FP], [FN, TP]]. A false positive means non-melanoma, which includes some other skin cancers. AP is average precision; ROC AUC summarizes ranking. These metrics use the fixed thresholds on scored groups, not thresholds optimized on those groups."]
    for seed, pair in sorted(pairs.items()):
        report, rows = pair["report"], []
        for arm in ("control", "siim", "natural_reference"):
            m = report["scoring"][arm]["metrics"]
            rows.append([ARM_NAMES[arm], percent(m["sensitivity"]), percent(m["specificity"]), percent(m["precision"]),
                percent(m["accuracy"]), percent(m["balanced_accuracy"]), number(m["pr_auc"]), number(m["roc_auc"]), matrix(m)])
        sections.extend([f"### Seed {seed}", table(["Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"], rows)])
        rows = []
        for source in sorted(report["scoring"]["siim"]["by_source"]):
            for arm in ("control", "siim", "natural_reference"):
                m = report["scoring"][arm]["by_source"][source]
                rows.append([source, ARM_NAMES[arm], percent(m["sensitivity"]), percent(m["specificity"]), percent(m["precision"]),
                    percent(m["accuracy"]), percent(m["balanced_accuracy"]), number(m["pr_auc"]), number(m["roc_auc"]), matrix(m)])
        sections.extend([table(["Source", "Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"], rows),
            "Frozen thresholds: " + "; ".join(f"{ARM_NAMES[a]} {v:.9g}" for a, v in report["thresholds"].items()) + ". "
            + link("Aggregate metrics and source breakdown", study / f"seed_{seed}/report.json") + "; "
            + link("frozen operating policy", study / f"seed_{seed}/frozen_operating_policy.json") + "."])
    sections += ["## Success criteria and uncertainty",
        "The SIIM arm must reduce false positives by at least 20% against both comparators while detecting at least 95% of scored melanomas, adding no total misses, and improving overall and balanced accuracy. Every source must lose at most 3 percentage points of sensitivity and at most one detection, whichever is stricter; specificity may fall by at most 3 points. A partial gain against only the matched control does not authorize expansion."]
    gates, intervals = [], []
    for seed, pair in sorted(pairs.items()):
        report = pair["report"]
        for reference in ("control", "natural_reference"):
            comparison = report["comparisons"][reference]
            failed = [name.replace("_", " ") for name, passed in comparison["gates"].items() if not passed]
            failed += [f"{source}: " + ", ".join(name.replace("_", " ") for name, passed in details["checks"].items() if not passed)
                for source, details in comparison["by_source"].items() if not details["passed"]]
            gates.append([seed, ARM_NAMES[reference], percent(comparison["false_positive_reduction_fraction"]),
                "pass" if comparison["passed"] else "fail", "; ".join(failed) or "none"])
            ci = report["bootstrap"]["comparisons"][reference]
            intervals.append([seed, ARM_NAMES[reference], interval(ci["sensitivity_change"]), interval(ci["specificity_change"]),
                interval(ci["accuracy_change"]), interval(ci["balanced_accuracy_change"]), ci["specificity_change"]["valid_replicates"]])
    sections += [table(["Seed", "Comparator", "FP reduction", "Joint gate", "Failed checks"], gates)]
    repeat_rows = []
    for reference, comparison in result["decision"].get("comparisons", {}).items():
        if "checks" in comparison:
            rejected = [name.replace("_", " ") for name, passed in comparison["checks"].items() if not passed]
            repeat_rows.append([ARM_NAMES[reference], percent(comparison.get("mean_paired_false_positive_reduction")),
                "pass" if comparison["passed"] else "fail", "; ".join(rejected) or "none"])
    if repeat_rows:
        sections.append(table(["Repeat comparator", "Mean paired FP reduction", "Repeat gate", "Failed repeat checks"], repeat_rows))
    sections += [
        table(["Seed", "Comparator", "Sensitivity change 95% CI", "Specificity change 95% CI", "Accuracy change 95% CI", "Balanced accuracy change 95% CI", "Valid replicates"], intervals),
        "Intervals resample calibration and scoring groups separately, pair all arms within each draw, and refit the 97.5% calibration threshold in each bootstrap replicate. They condition on fitted models and do not account for prior development selection. Repeated seeds are not pooled as independent copies of the same patients. The repeat rule requires each seed's primary/source gates and positive specificity interval, plus a mean paired false-positive reduction of at least 20% against both comparators.",
        f"Completed seeds: {', '.join(map(str, result['completed_seeds']))}. Unattempted conditional seeds: {', '.join(map(str, result['unattempted_seeds'])) or 'none'}. " + link("Saved study decision", study / "study_result.json") + ".",
        "## Remaining bottleneck", *remaining_bottleneck(bundle),
        "## Training stages and measured compute"]
    stages, times, hashes, exposure_rows, diversity = [], [], [], [], []
    for seed, pair in sorted(pairs.items()):
        for arm, details in pair["arms"].items():
            selected = details["selection"]["selected"]
            hashes.append([f"Seed {seed} {ARM_NAMES[arm]}", selected["sha256"]])
            for candidate in details["selection"]["candidates"]:
                stage, budget = candidate["stage"], details["budgets"][candidate["stage"]]
                stages.append([seed, ARM_NAMES[arm], stage, budget["epochs"], budget["microbatches"], budget["optimizer_updates"],
                    budget["optimizer_update_shortfall"], candidate["epoch_one_based"], number(candidate["score"]),
                    "yes" if candidate["stage"] == selected["stage"] else "no"])
            for phase, attempts in details["attempts"].items():
                for index, attempt in enumerate(attempts, 1):
                    elapsed = attempt.get("elapsed_seconds")
                    times.append([seed, ARM_NAMES[arm], phase, index, attempt["started_at"], attempt.get("finished_at", "not recorded"),
                        f"{elapsed / 60:.2f}" if elapsed is not None else "unknown", attempt["status"]])
            exposure = details["exposure"]
            for source in sorted({row["source"] for row in exposure["class_source"]}):
                counts = {int(r["target"]): int(r["draws"]) for r in exposure["class_source"] if r["source"] == source}
                exposure_rows.append([seed, ARM_NAMES[arm], source, counts.get(0, 0), counts.get(1, 0)])
            units, lesions = exposure["patient_units"], exposure["lesion_units"]
            diversity.append([seed, ARM_NAMES[arm], exposure["draws"], units["visited"], units["units"],
                f"{units['effective_units_expected']:.1f}", units["maximum_unit_draws"], lesions["visited"], lesions["units"], exposure["missing_patient_images"]])
    sections += [table(["Seed", "Arm", "Stage", "Epochs", "Microbatches", "Applied updates", "Skipped updates", "Best epoch", "Selection specificity", "Selected stage"], stages),
        "Checkpoint selection uses direct-head specificity at 95% sensitivity on the inner selection cohort. Ties retain the earliest epoch and then the head stage. Dynamic loss scaling may skip optimizer applications; consumed microbatches and applied updates are recorded separately.",
        table(["Seed", "Arm", "Phase", "Attempt", "Started UTC", "Finished UTC", "Minutes", "Status"], times),
        f"The historical natural reference consumed {bundle['baseline_microbatches']:,} microbatches. Each new arm has a budget of {plan['budget_per_run']['image_draws']:,} image draws over {plan['budget_per_run']['head_epochs']} head and {plan['budget_per_run']['fine_epochs']} fine-tuning epochs. Its lower compute budget and changed sampling/selection policy make the natural reference an absolute performance target, not the isolated causal comparator. Recorded attempt durations do not fill gaps from crashes that left no finish timestamp.",
        "Configuration: EfficientNetV2B1, 300-pixel input, physical batch 4, accumulation 4, mixed-float16, LayerNorm heads, binary cross-entropy, auxiliary diagnosis weight 0.25, unknown metadata using a shared saved training median, and one inference view. " + link("Frozen arguments and package versions", study / "experiment_plan.json") + ".",
        "## Data exposure and independence", table(["Seed", "Arm", "Source", "Non-melanoma draws", "Melanoma draws"], exposure_rows),
        table(["Seed", "Arm", "Total draws", "Patient units visited", "Patient units available", "Effective patient units expected", "Maximum draws per unit", "Lesion IDs visited", "Lesion IDs available", "Images without patient IDs"], diversity),
        "Patient units use known patient identity and fall back to lesion IDs where patient IDs are missing. Effective units summarize the planned sampling distribution; they are not counts of independent patients. Unsupported diagnoses remain masked in the auxiliary head while binary non-melanoma labels remain usable.",
        f"The prepared SIIM addition contains {data['eligible_siim_images']:,} images, including {data['siim_melanoma_images']:,} melanoma IDs from {data['siim_known_positive_patients']:,} known positive patients. Existing exact deduplication covers {data['cached_exact_duplicate_groups']:,} byte-identical groups and excludes {data['existing_exact_duplicate_exclusions']:,} redundant images. Retained SIIM has {data['sha256_overlap_entire_base']} known exact hash overlaps and {data['image_id_overlap_entire_base']} image-ID overlaps with the base cohort. Source-specific identifiers do not establish globally distinct people or rule out transformed copies.",
        "Acquisition resolution remains associated with SIIM labels; fixed source exposure does not remove this possible shortcut. The largest retained resolution groups are:",
        table(["SIIM resolution", "Images", "Melanoma images", "Melanoma fraction"],
            [[f"{r['width']} x {r['height']}", r["images"], r["melanomas"], percent(r["melanomas"] / r["images"])]
             for r in sorted(data["siim_resolution_distribution"], key=lambda r: -r["images"])[:6]]),
        "Source, class, diagnosis supervision, and resolution draw counts are preserved in each run's consumed exposure artifact. No eligible untouched independent confirmation cohort is established by the available records.",
        "## Previous experiments and provenance",
        "Earlier clean feature heads, fusion, and the fixed ensemble used 4,177 reused development lesion IDs and five-fold calibration at 95%. Their operating counts are not directly comparable to this study's separate scoring subset and 97.5% calibration target. The corrected B1 head produced more false alarms than the natural reference; corrected B1 plus PanDerm and the fixed equal ensemble missed the overall 95% sensitivity target."]
    old_rows = []
    for name, label in (("natural_saved", "Natural reference"), ("corrected_clean_b1", "Corrected B1 head"),
            ("corrected_clean_b1_plus_panderm", "Corrected B1 plus PanDerm"), ("equal_checkpoint_ensemble", "Fixed equal checkpoint ensemble")):
        m = bundle["prior"]["results"][name]["metrics"]
        old_rows.append([label, percent(m["sensitivity"]), m["false_positives"], m["false_negatives"], number(m["pr_auc"])])
    verified = bundle["data_completion"]["image_verification"]
    software = bundle["software"]
    native, wsl = software["native_full_suite"], software["wsl_final_focused_suite"]
    sections += [table(["Earlier candidate", "Sensitivity", "False positives", "Missed melanomas", "AP"], old_rows),
        link("Historical comparison", ROOT / "artifacts/progress_review_20261007/natural_comparison_v2/development_report.json") + "; "
        + link("baseline verification and completed experiment inventory", study / "baseline/baseline_verification.json") + ". The archived v0.1 release has a different checkpoint and contaminated local ancestry; it is not the natural development reference.",
        "The later frozen-feature study also tested a head on natural-checkpoint features, a natural-feature plus "
        "PanDerm head, and a corrected pure PanDerm head. All three missed the overall 95% sensitivity target, "
        "so none surpassed the natural checkpoint while satisfying that target. All 36 fits converged; the "
        "negative operating results therefore were not unfinished optimizer runs. This bounded family of "
        "head changes did not establish a general limit on representation learning. "
        + link("October 7 completed experiment review", ROOT / "PIPELINE_REVIEW_20261007.md") + ".",
        table(["Checkpoint", "SHA256"], [["Natural reference", baseline["checkpoint_sha256"]], *hashes]),
        "Software runtime: " + "; ".join(f"{name} {version}" for name, version in plan["runtime"]["packages"].items()) + ".",
        f"Preparation verified SHA256 and file size for all {verified['images_verified']:,} fitting/model-selection "
        f"image files, totaling {verified['bytes_verified']:,} bytes. It did not open original validation or test "
        "images; the later calibration/scoring workers separately verify their eligible image bytes before decoding. "
        + link("Preparation completion", study / "data/data_complete.json") + "; "
        + link("preparation regression checks", study / "preparation_tests.log") + ".",
        f"Software checks: {native['tests']} tests in the native full suite "
        f"({'passed' if native['passed'] else 'not recorded as passed'}), and {wsl['tests']} tests in the final "
        f"WSL focused suite ({'passed' if wsl['passed'] else 'not recorded as passed'}). These are separate "
        "runs with overlapping tests, not additive unique-test counts. "
        + native.get("note", "") + " " + link("Software verification and log hashes", study / "software_verification.json") + ".",
        "Completed artifacts and their recorded SHA256 bindings were checked before rendering. " + link("Study completion", study / "study_complete.json") + "; "
        + link("report input provenance", study / "report_provenance.json") + "."]
    for seed, pair in sorted(pairs.items()):
        for arm, details in pair["arms"].items():
            arm_dir = study / f"seed_{seed}" / arm
            sections.append(f"Seed {seed}, {ARM_NAMES[arm]}: " + "; ".join((
                link("checkpoint selection", arm_dir / "selection.json"), link("run configuration", details["run"] / "run_config.json"),
                link("consumed exposure", details["run"] / "sampling_exposure_consumed.json"),
                link("training completion", arm_dir / "training_complete.json"),
                link("calibration inference", arm_dir / "calibration/inference_complete.json"),
                link("scoring inference", arm_dir / "scoring/inference_complete.json"))) + ".")
    return "\n\n".join(sections) + "\n"


def write_report(study=DEFAULT_STUDY, destination=DEFAULT_REPORT):
    bundle = load_evidence(study)
    destination = Path(destination).resolve()
    def link(label, path):
        relative = os.path.relpath(Path(path).resolve(), destination.parent).replace("\\", "/")
        return f"[{label}](<{relative}>)"
    text = render_report(bundle, link)
    if destination.exists() and destination.read_text(encoding="utf-8") != text:
        raise ValueError("Refusing to overwrite a different existing report; choose another destination.")
    if not destination.exists():
        with atomic_output(destination) as temporary:
            temporary.write_text(text, encoding="utf-8")
    evidence = {"report": destination.relative_to(ROOT).as_posix(), "report_sha256": file_hash(destination),
        "writer_sha256": file_hash(Path(__file__)), "study_completion_sha256": file_hash(Path(study) / "study_complete.json"),
        "input_sha256": bundle["evidence_sha256"], "model_inference": False, "score_selection": False}
    save_json(Path(study) / "report_provenance.json", evidence)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(write_report(args.study, args.report))
