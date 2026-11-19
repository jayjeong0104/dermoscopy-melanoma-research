"""Render the verified bounded budget fallback, including unscored inner rejects."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from write_source_allocation_report import (ROOT, CONTROL_ORIGIN, NATURAL_SHA, RELEASE_SHA,
    VerifiedRecords, eastern, file_hash, file_link, fingerprint, interval, local_path,
    metric_row, number, percent, read_json, table)


DEFAULT_STUDY = ROOT / "artifacts/budget_extension_20261106"
DEFAULT_REPORT = ROOT / "BUDGET_EXTENSION_STUDY_20261106.md"
LABELS = {"control": "Short matched control", "candidate": "Extended budget", "natural_reference": "Natural reference"}
ARMS = tuple(LABELS)


def validate_pair(seed, pair, plan):
    report, gate, arms = pair["report"], pair["gate"], pair["arms"]
    control, candidate = (arms[arm]["selection"]["selected"] for arm in ("control", "candidate"))
    expected = candidate["score"] > control["score"] and candidate["stage"] == "finetune" and candidate["epoch_one_based"] > 4
    if (gate.get("passed") is not expected or gate.get("control_score") != control["score"]
            or gate.get("candidate_score") != candidate["score"]
            or gate.get("selected_candidate_stage") != candidate["stage"]
            or gate.get("selected_candidate_epoch") != candidate["epoch_one_based"]
            or gate.get("calibration_or_scoring_used") is not False):
        raise ValueError("Inner-selection gate disagrees with the fixed rule or selected checkpoints.")
    if report.get("seed") != seed or report.get("plan_fingerprint") != fingerprint(plan):
        raise ValueError("Pair report does not match its frozen plan and seed.")
    if (report.get("selection_gate") != gate or report.get("inner_selection_gate_passed") is not expected
            or report.get("outer_evaluation_skipped") is not (not expected)):
        raise ValueError("Pair report misstates its inner gate or outer evaluation.")
    if not expected:
        if report.get("pilot_success") is not False or report.get("comparisons") != {}:
            raise ValueError("An unscored pair cannot claim scored success or comparisons.")
        if any(key in report for key in ("calibration", "scoring", "thresholds", "bootstrap")) or pair.get("policy") is not None:
            raise ValueError("An inner-rejected pair must not contain invented outer metrics or thresholds.")
    else:
        policy = pair.get("policy")
        if (not policy or policy.get("target") != .975 or policy.get("scored_labels_used") is not False
                or policy.get("thresholds") != report.get("thresholds")):
            raise ValueError("Scored pair lacks its frozen calibration-only policy.")
        if seed == 42 and policy.get("reused_control_scoring_predates_this_policy") is not True:
            raise ValueError("Historical pilot-control chronology must be disclosed.")
        if set(report.get("scoring", {})) != set(ARMS):
            raise ValueError("A scored pair is missing matched or natural reference metrics.")
        bootstrap = report.get("bootstrap", {})
        if bootstrap.get("requested_replicates") != 2000 or bootstrap.get("conditional_on_fitted_models") is not True:
            raise ValueError("Unexpected uncertainty protocol.")


def validate_bundle(bundle):
    complete, result, plan, activation, pairs = (bundle[key] for key in ("completion", "result", "plan", "activation", "pairs"))
    if complete.get("status") != "complete":
        raise ValueError("Budget study is not complete.")
    if activation.get("first_pilot_success") is not False:
        raise ValueError("Fallback is permitted only after failure of the first pilot.")
    if result.get("independent_confirmation") is not False or result.get("automatic_promotion") is not False:
        raise ValueError("Unsupported independent confirmation or promotion claim.")
    completed = result.get("completed_seeds")
    if completed not in ([42], [42, 137, 314]) or set(pairs) != set(completed):
        raise ValueError("Completed training pairs differ from the bounded seed set.")
    for seed, pair in pairs.items():
        validate_pair(seed, pair, plan)
    unscored = [seed for seed in completed if not pairs[seed]["gate"]["passed"]]
    if result.get("unscored_seeds") != unscored:
        raise ValueError("Unscored seed disclosure differs from inner gate decisions.")
    pilot_passed = pairs[42]["report"]["pilot_success"]
    if pilot_passed:
        if completed != [42, 137, 314] or result.get("unattempted_seeds") != []:
            raise ValueError("Passing pilot requires exactly both conditional repeat trainings.")
    elif completed != [42] or result.get("unattempted_seeds") != [137, 314]:
        raise ValueError("Failed pilot must stop without conditional repeats.")
    robust = result["decision"].get("robust_development_success", False)
    if robust and (unscored or not pilot_passed):
        raise ValueError("An inner-rejected or failed-pilot study cannot claim a robust gain.")


def load_evidence(study=DEFAULT_STUDY):
    study = Path(study).resolve()
    reader = VerifiedRecords(study)
    completion = reader.json(study / "study_complete.json")
    if completion.get("status") != "complete":
        raise ValueError("Budget study is not complete.")
    plan, result = (reader.json(study / name) for name in ("experiment_plan.json", "study_result.json"))
    activation = reader.json(study / "fallback_activation.json")
    intent_path = local_path(plan["program_intent"]["path"])
    intent = reader.json(intent_path)
    if reader.used[intent_path] != plan["program_intent"]["sha256"] or activation["program_intent_sha256"] != reader.used[intent_path]:
        raise ValueError("Fallback program-intent binding differs.")
    baseline = reader.json(study / "baseline/baseline_verification.json")
    if baseline.get("checkpoint_sha256") != NATURAL_SHA:
        raise ValueError("Natural reference lineage differs.")
    pairs = {}
    for seed in result.get("completed_seeds", []):
        pair_dir = study / f"seed_{seed}"
        report = reader.json(pair_dir / "report.json")
        gate = reader.json(pair_dir / "inner_selection_gate.json")
        policy = reader.json(pair_dir / "frozen_operating_policy.json") if gate.get("passed") else None
        arms = {}
        for arm in ("control", "candidate"):
            directory, reused = pair_dir / arm, seed == 42 and arm == "control"
            if reused:
                external = reader.json(directory / "external_control.json")
                directory = local_path(external["origin_control_directory"])
                if external.get("reuse_kind") != "external_completed_control" or directory != CONTROL_ORIGIN.resolve():
                    raise ValueError("Unplanned cached control origin.")
            else:
                external = None
                if not gate.get("passed") and any((directory / role).exists() for role in ("calibration", "scoring")):
                    raise ValueError("Inner-rejected pair has unexpected fresh outer inference artifacts.")
            training = reader.json(directory / "training_complete.json")
            run = local_path(training["run_dir"])
            if run.parent != (directory / "training").resolve():
                raise ValueError("Training run escapes its verified arm.")
            selection_path = directory / "selection.json"
            selection = reader.json(selection_path)
            if gate[arm + "_selection_sha256"] != reader.used[selection_path.resolve()]:
                raise ValueError("Inner gate is bound to a different selection artifact.")
            if selection.get("calibration_or_scoring_used") is not False:
                raise ValueError("Checkpoint selection used outer labels.")
            phases = ("training", "calibration", "scoring") if gate.get("passed") else ("training",)
            attempts = {phase: reader.json(directory / f"{phase}.attempts.json")["attempts"] for phase in phases}
            arms[arm] = {"directory": directory, "run": run, "reused": reused, "external": external,
                "selection": selection, "history": reader.rows(run / "training_history.csv"),
                "config": reader.json(run / "run_config.json"), "attempts": attempts,
                "budgets": {stage: reader.json(run / f"sampling_budget_{stage}.json") for stage in ("head", "finetune")},
                "exposure": reader.json(run / "sampling_exposure_consumed.json"),
                "callback_policy": None if reused else reader.json(run / "callback_policy.json")}
        pairs[int(seed)] = {"report": report, "gate": gate, "policy": policy, "arms": arms}
    software = None
    if (study / "software_verification.json").exists():
        software = reader.json(study / "software_verification.json")
        if not software.get("checks") or not all(row.get("passed") is True for row in software["checks"]):
            raise ValueError("Software checks have not all passed.")
        for name, sha in software.get("logs_sha256", {}).items():
            path = local_path(name, study)
            reader.text(path)
            if reader.used[path] != sha:
                raise ValueError("Software-log hash differs.")
        if any(row.get("log") not in software.get("logs_sha256", {}) for row in software["checks"]):
            raise ValueError("Software evidence omits a log binding.")
    bundle = {"study": study, "completion": completion, "plan": plan, "result": result,
        "activation": activation, "intent": intent, "baseline": baseline, "pairs": pairs,
        "verification": reader.verification, "software": software,
        "evidence_sha256": {str(path): sha for path, sha in reader.used.items()}}
    validate_bundle(bundle)
    return bundle


def render(bundle):
    study, plan, result, pairs = (bundle[key] for key in ("study", "plan", "result", "pairs"))
    robust = result["decision"].get("robust_development_success", False)
    pilot_inner = pairs[42]["gate"]["passed"]
    if not pilot_inner:
        outcome = "The fixed budget extension was rejected at inner model selection. No new calibration or scored inference was run for the pilot."
    elif robust:
        outcome = "The fixed budget extension met the predefined repeated-seed development criteria."
    else:
        outcome = "The fixed budget extension did not establish a robust development improvement."
    sections = ["# Fixed budget-extension study results", outcome,
        "The objective remains fewer false positives with at least 95% melanoma sensitivity. These are development experiments, "
        "not independent clinical confirmation. The published model is unchanged.",
        f"Completed {eastern(bundle['completion'].get('completed_at'))} (America/New_York). "
        + file_link("Frozen plan", study / "experiment_plan.json") + "; "
        + file_link("Study decision", study / "study_result.json") + ".",
        "## Predeclared trigger and hypothesis",
        "This is the single fixed fallback in a program declared before the source-independence candidate's calibration/scored outcomes. "
        "It activates only if that first pilot fails. The source-independence and budget trials remain separate comparisons; "
        "their outcomes are not pooled, and the fallback does not use source-independence weights.",
        "Hypothesis, not established cause: " + plan["hypothesis"],
        "The original short control's falling training loss and rising selection AP motivated testing additional optimization. "
        "Those observations do not prove undertraining. The program permits this one extended budget and conditional matched repeats, "
        "with at most six new training runs across both studies. It does not authorize another budget, threshold or architecture search.",
        file_link("Frozen two-study program", local_path(plan["program_intent"]["path"])) + "; "
        + file_link("Fallback activation", study / "fallback_activation.json") + "; "
        + file_link("Separate source-independence pilot results", local_path(bundle["activation"]["first_study"]) / "seed_42/report.json") + ".",
        "## Controlled training change",
        "Both arms start from fresh ImageNet initialization with the original control's source/class weights, 25% melanoma mass, "
        "and unchanged patient→lesion→photo conditional sampling. Architecture, losses, preprocessing and metadata policy remain fixed. "
        "The extended arm is a fresh training run, not a continuation from a selected checkpoint.",
        "The extended schedule preserves the original two head epochs (8,000 draws) and first four fine-tuning epochs (16,000 draws) exactly. "
        "It appends 32,000 fixed fine-tuning draws using the original fine seed plus 1,000,003, yielding two head plus twelve fine epochs "
        "and 56,000 total draws. Prefix and append source/class quotas are rounded separately; the combined fine stage is not rerounded.",
        "Both recipes use 1,000 microbatches per epoch, physical batch four and accumulation four. The short control has 24,000 draws "
        "and 1,500 nominal optimizer updates; the extended arm has 56,000 draws and 3,500 nominal updates. Actual consumed batches "
        "and mixed-precision skipped updates are reported below.",
        "ReduceLROnPlateau retains the fixed original rule: monitor inner specificity, patience one head/two fine, factor 0.4, "
        "minimum learning rate 1e-7. Early-stopping patience cannot truncate the bounded run. More epochs can cause more applications "
        "of this same rule. Exact draw prefixes, initialization and scheduler policy do not guarantee bitwise-identical GPU optimization trajectories.",
        "The seed-42 short control is the verified November 4 run and cached predictions, whose outcomes were already known. "
        "It is not contemporaneously retrained. Later authorized seeds have fresh matched short controls. Historical development "
        "selection remains a limitation despite the preserved comparison recipe.",
        "## Inner gate and stopping decisions",
        "A candidate proceeds to separate calibration/scoring only if its selected checkpoint has strictly higher inner-selection "
        "specificity at 95% sensitivity than the matched short control AND is a fine-tuning checkpoint after epoch four. "
        "An inner-rejected pair has no new outer predictions or predictive-performance claim. "
        "The longer run offers more checkpoint-selection opportunities; passing this gate is not independent confirmation."]
    gate_rows = []
    for seed, pair in pairs.items():
        gate = pair["gate"]
        gate_rows.append([seed, number(gate["control_score"]), number(gate["candidate_score"]),
            gate["selected_candidate_stage"], gate["selected_candidate_epoch"], "pass" if gate["passed"] else "reject",
            "performed" if gate["passed"] else "not performed"])
    sections += [table(["Seed", "Control inner specificity", "Candidate inner specificity", "Selected stage", "Selected epoch", "Inner gate", "New outer evaluation"], gate_rows),
        "Completed training-pair seeds: " + ", ".join(map(str, result["completed_seeds"])) + ". Unscored seeds: "
        + (", ".join(map(str, result["unscored_seeds"])) or "none") + ". Unattempted conditional seeds: "
        + (", ".join(map(str, result["unattempted_seeds"])) or "none") + ".",
        "Only a pilot passing every original outer acceptance gate authorizes seeds 137 and 314. Both repeat training pairs must "
        "then finish, even if one fails its inner gate. An unscored repeat prevents robust acceptance."]
    if result["decision"].get("reason"):
        sections.append("Saved decision: " + result["decision"]["reason"])
    any_scored = False
    headers = ["Arm", "Sensitivity", "Specificity", "Precision", "Accuracy", "Balanced accuracy", "AP", "ROC AUC", "Confusion matrix"]
    for seed, pair in pairs.items():
        if not pair["gate"]["passed"]:
            sections += [f"### Seed {seed}: outer evaluation omitted",
                "No candidate scoring sensitivity, specificity, precision, accuracy, balanced accuracy, PR-AUC/AP, ROC-AUC, "
                "confusion matrix or bootstrap interval is available for this pair. These quantities are not estimated from "
                "inner selection scores or borrowed from another candidate."]
            continue
        any_scored = True
        report = pair["report"]
        sections += [f"## Matched scored results, seed {seed}",
            "Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC is average precision (AP). Non-melanoma includes other skin cancers; "
            "a negative melanoma decision is not general cancer clearance.",
            table(headers, [metric_row(LABELS[arm], report["scoring"][arm]["metrics"]) for arm in ARMS]),
            table(["Source"] + headers, [[source] + metric_row(LABELS[arm], report["scoring"][arm]["by_source"][source])
                for source in sorted(report["scoring"]["control"]["by_source"]) for arm in ARMS]),
            "Frozen thresholds: " + "; ".join(f"{LABELS[arm]} {report['thresholds'][arm]:.9g}" for arm in ARMS) + ". "
            + file_link("Operating policy", study / f"seed_{seed}/frozen_operating_policy.json") + ". "
            + "Policy frozen " + eastern(pair["policy"].get("frozen_at")) + " (America/New_York), before fresh scored inference. "
            + ("The reused pilot control's scoring predictions predate this policy." if seed == 42 else "Both repeat arms use fresh inference." )]
        failures, intervals = [], []
        for reference, comparison in report["comparisons"].items():
            reasons = [key.replace("_", " ") for key, passed in comparison["gates"].items() if not passed]
            reasons += [source + ": " + key.replace("_", " ") for source, source_result in comparison["by_source"].items()
                        for key, passed in source_result["checks"].items() if not passed]
            failures.append([LABELS[reference], percent(comparison["false_positive_reduction_fraction"]),
                "pass" if comparison["passed"] else "fail", "; ".join(reasons) or "none"])
        for reference, compared in report["bootstrap"]["comparisons"].items():
            intervals.append([LABELS[reference], *[interval(compared[key]) for key in
                ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change")],
                interval(compared["false_positive_reduction_fraction"], "% relative FP reduction"), compared["specificity_change"]["valid_replicates"]])
        sections += [table(["Comparator", "FP reduction", "Joint gate", "Failed checks"], failures),
            table(["Comparator", "Sensitivity change 95% CI", "Specificity change 95% CI", "Accuracy change 95% CI", "Balanced accuracy change 95% CI", "FP reduction 95% CI", "Replicates"], intervals)]
    if len(pairs) == 3 and not result["unscored_seeds"]:
        sections += ["## Repeated-seed decision",
            "Robust development acceptance requires every seed to preserve the sensitivity, source, no-extra-miss and accuracy guards; "
            "mean paired false-positive reduction of at least 20% versus each reference; and a positive specificity-change bootstrap "
            "lower bound for every seed. The pilot's 20% reduction gate remains the trigger for repeats.",
            table(["Comparator", "Mean FP reduction", "Robust gate", "Failed checks"],
                [[LABELS[reference], percent(value["mean_paired_false_positive_reduction"]), "pass" if value["passed"] else "fail",
                  "; ".join(key.replace("_", " ") for key, passed in value["checks"].items() if not passed) or "none"]
                 for reference, value in result["decision"]["comparisons"].items()])]
    sections += ["## Evaluation policy and interpretation",
        "The original fit/selection/calibration/scoring partitions remain fixed. For evaluated pairs, thresholds are fitted only "
        "on separate calibration groups at 97.5% empirical melanoma sensitivity and frozen before every fresh scored inference. "
        "The cached pilot control retains its original threshold and earlier score cache; no newly blinded control inference is claimed. "
        "New candidate checkpoints are selected using inner model selection only, and scored labels never choose their thresholds.",
        "Scored acceptance requires at least 95% melanoma sensitivity, at least 20% fewer false positives versus both matched short control "
        "and natural reference, no additional total melanoma misses, and higher overall and balanced accuracy. Every source may lose "
        "at most 3 percentage points of sensitivity and at most one detection, with at most a 3-point specificity loss. "
        "These rules were not relaxed after a failed inner or outer result."]
    if any_scored:
        sections += ["The 2,000 paired group-bootstrap replicates resample calibration and scoring groups separately and refit thresholds. "
            "Intervals condition on fitted models and do not capture all training variability, additional checkpoint-selection opportunities, "
            "or repeated development inspection. The independent verifier checks saved bootstrap settings and bindings without independently "
            "rerunning the intervals. Repeated seeds are not additional independent patients."]
    else:
        sections += ["No outer bootstrap was run because every attempted pair stopped at inner selection. The planned 2,000-replicate "
            "bootstrap applies only to pairs that actually undergo outer evaluation; no uncertainty interval is invented for an unscored model."]

    stage_rows, epoch_rows, budgets, runtimes, callbacks, exposures, links = [], [], [], [], [], [], []
    new_seconds, new_runs = 0., 0
    for seed, pair in pairs.items():
        for arm, record in pair["arms"].items():
            label = LABELS[arm] + (" (cached Nov 4)" if record["reused"] else "")
            selected = record["selection"]["selected"]
            new_runs += int(not record["reused"])
            for candidate in record["selection"]["candidates"]:
                stage_rows.append([seed, label, candidate["stage"], candidate["epoch_one_based"], number(candidate["score"]),
                    "selected" if candidate["sha256"] == selected["sha256"] else "not selected by fixed inner criterion", candidate["sha256"]])
            for row in record["history"]:
                epoch_rows.append([seed, label, row["stage"], int(row["epoch"])+1, number(float(row["val_operating_score"])),
                    number(float(row["val_lesion_pr_auc"])), number(float(row["val_lesion_roc_auc"])),
                    f"{float(row['learning_rate']):.8g}"])
            for stage, value in record["budgets"].items():
                budgets.append([seed, label, stage, value["epochs"], value["microbatches"], value["optimizer_updates"],
                    value["optimizer_update_shortfall"], value["image_draws"]])
            for phase, attempts in record["attempts"].items():
                for index, attempt in enumerate(attempts, 1):
                    elapsed = attempt.get("elapsed_seconds")
                    if not record["reused"] and elapsed is not None:
                        new_seconds += elapsed
                    runtimes.append([seed, label, phase, index, eastern(attempt.get("started_at")), eastern(attempt.get("finished_at")),
                        "not recorded" if elapsed is None else f"{elapsed/60:.2f}", attempt.get("status", "unknown")])
            if record["callback_policy"]:
                for stage, policy in record["callback_policy"]["stages"].items():
                    callbacks.append([seed, label, stage, policy["plateau_patience"], policy["plateau_factor"],
                        policy["minimum_learning_rate"], policy["early_stopping_patience"], "saved callback policy"])
            else:
                callbacks.append([seed, label, "both", "head 1; fine 2", .4, "1e-7", "head 3; fine 5", "historical frozen trainer rule; no new callback file"])
            exposures.extend([seed, label, row["source"], row["target"], row["draws"]] for row in record["exposure"]["class_source"])
            targets = [file_link("Selection", record["directory"] / "selection.json"),
                file_link("Selected checkpoint", local_path(selected["checkpoint"])),
                file_link("Configuration", record["run"] / "run_config.json"),
                file_link("Resumable run", record["run"]), file_link("Consumed exposure", record["run"] / "sampling_exposure_consumed.json")]
            if pair["gate"]["passed"]:
                targets += [file_link("Calibration predictions", record["directory"] / "calibration/predictions.csv"),
                            file_link("Scored predictions", record["directory"] / "scoring/predictions.csv")]
            links.append(f"Seed {seed}, {label}: " + "; ".join(targets) + ".")
    sections += ["## Every attempted stage and epoch",
        table(["Seed", "Arm", "Stage candidate", "Best epoch", "Inner specificity at 95%", "Decision", "SHA256"], stage_rows),
        table(["Seed", "Arm", "Stage", "Epoch", "Inner specificity at 95%", "Inner AP", "Inner ROC AUC", "Learning rate"], epoch_rows),
        "## Actual budget, scheduler and runtime",
        table(["Seed", "Arm", "Stage", "Epochs", "Microbatches", "Applied updates", "Skipped updates", "Image draws"], budgets),
        table(["Seed", "Arm", "Stage", "LR patience", "Factor", "Minimum LR", "Early-stop patience", "Evidence"], callbacks),
        table(["Seed", "Arm", "Phase", "Attempt", "Started Eastern", "Finished Eastern", "Recorded minutes", "Status"], runtimes),
        f"This fallback executed {new_runs} new training runs. Newly executed recorded phase time totals {new_seconds/60:.2f} minutes; "
        "historical control time is excluded. Recorded elapsed times and wall-clock timestamps are preserved as saved, without forcing agreement. "
        "The sum excludes orchestration/verification and unrecorded interruption gaps.",
        table(["Seed", "Arm", "Source", "Melanoma target", "Consumed draws"], exposures),
        "## Limits on causal and clinical conclusions",
        f"The clean natural reference ({NATURAL_SHA}) used 77,312 historical microbatches and checkpoint selection on reused original "
        "validation data. It is a development performance target, not a matched budget-control experiment. Differences from it also reflect "
        "sampling, fitting/selection cohorts and training duration. The archived v0.1 checkpoint " + RELEASE_SHA + " has historically exposed "
        "ancestry and is not used for initialization or substituted as the clean reference.",
        "Known patients and recorded lesions remain grouped wherever identities permit. HAM/BCN patient identities are incomplete and "
        "DERM lesion IDs are image proxies. No genuinely eligible untouched independent confirmation cohort was established. Test/HIBA and "
        "protected external images were not evaluated; a new split of inspected data would not be fresh confirmation."]
    if not pilot_inner:
        sections += ["The bounded result rejects this fixed extension before outer evaluation. It does not estimate whether the unscored "
            "candidate would reduce clinical false alarms, prove that all longer training is ineffective, or establish a technological limit. "
            "The unresolved bottleneck remains high-sensitivity discrimination across sources."]
    elif not robust:
        sections += ["The completed comparison did not satisfy all requirements for a robust gain. It does not establish that insufficient "
            "training was the root cause, or isolate acquisition effects, label uncertainty and model representation as alternative causes. "
            "The predefined program stops without an additional search."]
    else:
        sections += ["The repeated result supports this bounded development comparison only. Additional optimization is supported for this "
            "recipe, but independent clinical performance and a general causal explanation remain unestablished."]
    verified = bundle["verification"]
    sections += ["## Verification and artifacts",
        f"Independent verification passed {verified['checks_performed']} checks across {verified['artifact_hashes_checked']} hashed artifacts "
        f"and {verified['completion_markers_checked']} completion markers. The renderer rechecks critical inputs against the verifier's saved hashes. "
        + file_link("Independent verification", study / "final_verification.json") + "."]
    if bundle.get("software"):
        sections += [table(["Software check", "Tests", "Passed", "Log"],
            [[row["name"], row.get("tests", "not recorded"), row["passed"], file_link("Log", local_path(row["log"], study))]
             for row in bundle["software"]["checks"]]),
            "Overlapping software suites are not additive unique tests or predictive-performance evidence."]
    sections += [file_link("Study completion", study / "study_complete.json") + "; "
        + file_link("Report provenance", study / "report_provenance.json") + ".", *links]
    return "\n\n".join(sections) + "\n"


def write_report(study=DEFAULT_STUDY, destination=DEFAULT_REPORT):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower() != ".md":
        raise ValueError("Report destination must be a Markdown file inside the archive workspace.")
    bundle = load_evidence(study)
    encoded = render(bundle).encode("utf-8")
    sha = hashlib.sha256(encoded).hexdigest()
    if destination.exists() and destination.read_bytes() != encoded:
        raise ValueError("Existing differing budget report is preserved.")
    provenance = {"report_path": str(destination), "report_sha256": sha,
        "renderer_sha256": file_hash(Path(__file__)), "evidence_sha256": bundle["evidence_sha256"],
        "independent_verification_passed": True, "publication_or_promotion": False,
        "clinical_confirmation": False, "unscored_seeds": bundle["result"]["unscored_seeds"],
        "bootstrap_independently_rerun_by_renderer": False}
    path = Path(study) / "report_provenance.json"
    if path.exists() and read_json(path) != provenance:
        raise ValueError("Existing differing budget report provenance is preserved.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    outcome = write_report(args.study, args.report)
    print(json.dumps({key:outcome[key] for key in ("report_path", "report_sha256", "unscored_seeds")}, indent=2))
