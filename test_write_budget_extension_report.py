"""Report unscored inner rejects honestly and preserve verified study provenance."""
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import write_budget_extension_report as writer


def metrics(fp):
    return {"sensitivity": 1., "specificity": (100-fp)/100, "precision": 10/(10+fp),
        "accuracy": (110-fp)/110, "balanced_accuracy": (1.+(100-fp)/100)/2,
        "pr_auc": .6, "roc_auc": .9, "confusion_matrix": [[100-fp, fp], [0, 10]],
        "false_positives": fp, "false_negatives": 0}


def example(study, scored=False):
    plan = {"hypothesis": "Fixed additional optimization may improve high-sensitivity specificity.",
        "program_intent": {"path": str(study/"intent.json"), "sha256": "pending"}}
    arms = {}
    for arm in ("control", "candidate"):
        directory = study/("historical_control" if arm == "control" else "seed_42/candidate")
        run = directory/"training/run_example"
        fine_epochs = 4 if arm == "control" else 12
        selected = {"stage": "finetune", "epoch_one_based": 3 if arm == "control" or not scored else 8,
            "score": .65 if arm == "control" else .7, "sha256": ("b" if arm == "control" else "c")*64,
            "checkpoint": str(run/"best_finetune_model.keras")}
        callback = {"stages": {stage: {"stage": stage, "monitor": "val_operating_score", "mode": "max",
            "plateau_patience": 1 if stage == "head" else 2, "plateau_factor": .4,
            "minimum_learning_rate": 1e-7, "early_stopping_patience": 3 if stage == "head" else fine_epochs,
            "budget_observer_unchanged": True} for stage in ("head", "finetune")}}
        arms[arm] = {"directory": directory, "run": run, "reused": arm == "control", "external": None,
            "selection": {"selected": selected, "candidates": [
                {"stage": "head", "epoch_one_based": 2, "score": .6, "sha256": "a"*64}, selected],
                "calibration_or_scoring_used": False},
            "history": [{"stage": stage, "epoch": epoch, "val_operating_score": .6+epoch*.001,
                "val_lesion_pr_auc": .4, "val_lesion_roc_auc": .8, "learning_rate": 1e-5}
                for stage, epochs in (("head", 2), ("finetune", fine_epochs)) for epoch in range(epochs)],
            "budgets": {stage: {"epochs": epochs, "microbatches": epochs*1000,
                "optimizer_updates": epochs*250, "optimizer_update_shortfall": 0, "image_draws": epochs*4000}
                for stage, epochs in (("head", 2), ("finetune", fine_epochs))},
            "config": {}, "callback_policy": None if arm == "control" else callback,
            "attempts": {phase: [{"started_at": "2026-11-06T17:00:00+00:00",
                "finished_at": "2026-11-06T17:30:00+00:00", "elapsed_seconds": 1800., "status": "complete"}]
                for phase in (("training", "calibration", "scoring") if scored else ("training",))},
            "exposure": {"class_source": [{"source": "DERM12345", "target": 1, "draws": 844}]}}
    gate = {"evaluated_at": "2026-11-06T17:45:00+00:00", "passed": scored,
        "control_score": .65, "candidate_score": .7, "selected_candidate_stage": "finetune",
        "selected_candidate_epoch": 8 if scored else 3, "control_selection_sha256": "pending",
        "candidate_selection_sha256": "pending", "calibration_or_scoring_used": False, "rule": "strict improvement and epoch >4"}
    report = {"seed": 42, "plan_fingerprint": writer.fingerprint(plan), "pilot_success": False,
        "inner_selection_gate_passed": scored, "outer_evaluation_skipped": not scored,
        "selection_gate": gate, "comparisons": {}}
    policy = None
    if scored:
        thresholds = {"control": .1, "candidate": .2, "natural_reference": .03}
        policy = {"target": .975, "scored_labels_used": False, "thresholds": thresholds,
            "reused_control_scoring_predates_this_policy": True, "frozen_at": "2026-11-06T17:50:00+00:00"}
        comparison = {"passed": False, "gates": {"false_positives_reduced_at_least_20_percent": False},
            "false_positive_reduction_fraction": -.5, "by_source": {"DERM12345": {
                "checks": {"recall_loss_at_most_3pp": True, "specificity_loss_at_most_3pp": False}}}}
        interval = {"lower_95": -.2, "upper_95": .01, "valid_replicates": 2000}
        report.update({"thresholds": thresholds, "scoring": {arm: {"metrics": metrics(fp),
            "by_source": {"DERM12345": metrics(fp), "HAM10000": metrics(fp)}}
            for arm, fp in (("control", 20), ("candidate", 30), ("natural_reference", 15))},
            "comparisons": {ref: copy.deepcopy(comparison) for ref in ("control", "natural_reference")},
            "bootstrap": {"requested_replicates": 2000, "conditional_on_fitted_models": True,
                "comparisons": {ref: {key: copy.deepcopy(interval) for key in
                    ("sensitivity_change", "specificity_change", "accuracy_change", "balanced_accuracy_change", "false_positive_reduction_fraction")}
                    for ref in ("control", "natural_reference")}}})
    return {"study": study, "completion": {"status": "complete", "completed_at": "2026-11-06T18:00:00+00:00"},
        "plan": plan, "result": {"decision": {"accepted": False, "reason": "Fixed candidate rejected."},
            "completed_seeds": [42], "unattempted_seeds": [137, 314], "unscored_seeds": [] if scored else [42],
            "independent_confirmation": False, "automatic_promotion": False},
        "activation": {"first_pilot_success": False, "first_study": str(study/"first"), "program_intent_sha256": "pending"},
        "intent": {"frozen_at": "2026-11-06T17:18:31+00:00"}, "baseline": {"checkpoint_sha256": writer.NATURAL_SHA},
        "pairs": {42: {"report": report, "gate": gate, "policy": policy, "arms": arms}},
        "verification": {"checks_performed": 10, "artifact_hashes_checked": 8, "completion_markers_checked": 3},
        "software": None, "evidence_sha256": {}}


def persist_example(bundle):
    """Save a small verified metadata tree; no model or image artifacts are created."""
    study = bundle["study"]
    paths = []
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
        paths.append(path)
        return writer.file_hash(path)
    intent_sha = save(study/"intent.json", bundle["intent"])
    bundle["plan"]["program_intent"]["sha256"] = intent_sha
    bundle["activation"]["program_intent_sha256"] = intent_sha
    pair = bundle["pairs"][42]
    pair["report"]["plan_fingerprint"] = writer.fingerprint(bundle["plan"])
    for arm, record in pair["arms"].items():
        directory, run = record["directory"], record["run"]
        selection_sha = save(directory/"selection.json", record["selection"])
        pair["gate"][arm+"_selection_sha256"] = selection_sha
        save(directory/"training_complete.json", {"run_dir": str(run)})
        for phase, attempts in record["attempts"].items():
            save(directory/f"{phase}.attempts.json", {"attempts": attempts})
        save(run/"run_config.json", record["config"])
        save(run/"sampling_exposure_consumed.json", record["exposure"])
        for stage, budget in record["budgets"].items():
            save(run/f"sampling_budget_{stage}.json", budget)
        if record["callback_policy"]:
            save(run/"callback_policy.json", record["callback_policy"])
        history = run/"training_history.csv"
        with history.open("w", newline="", encoding="utf-8") as stream:
            output = csv.DictWriter(stream, fieldnames=list(record["history"][0]))
            output.writeheader()
            output.writerows(record["history"])
        paths.append(history)
    save(study/"seed_42/control/external_control.json", {"reuse_kind": "external_completed_control",
        "origin_control_directory": str(pair["arms"]["control"]["directory"])})
    for name, key in (("study_complete.json", "completion"), ("experiment_plan.json", "plan"),
            ("study_result.json", "result"), ("fallback_activation.json", "activation"),
            ("baseline/baseline_verification.json", "baseline")):
        save(study/name, bundle[key])
    save(study/"seed_42/report.json", pair["report"])
    save(study/"seed_42/inner_selection_gate.json", pair["gate"])
    if pair["policy"]:
        save(study/"seed_42/frozen_operating_policy.json", pair["policy"])
    verification = {**bundle["verification"], "status": "passed", "issues": [],
        "checked_sha256": {str(path.relative_to(writer.ROOT)): writer.file_hash(path) for path in paths}}
    (study/"final_verification.json").write_text(json.dumps(verification), encoding="utf-8")


class BudgetExtensionReportTests(unittest.TestCase):
    def setUp(self):
        scratch = writer.ROOT/"artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_inner_rejection_does_not_invent_outer_metrics_or_uncertainty(self):
        bundle = example(self.directory)
        writer.validate_bundle(bundle)
        text = writer.render(bundle)
        self.assertIn("rejected at inner model selection", text)
        self.assertIn("No candidate scoring sensitivity", text)
        self.assertIn("No outer bootstrap was run", text)
        self.assertIn("Unscored seeds: 42", text)
        self.assertIn("Unattempted conditional seeds: 137, 314", text)
        self.assertNotIn("| Arm | Sensitivity |", text)
        self.assertNotIn("Frozen thresholds:", text)
        self.assertNotIn("Calibration predictions", text)
        self.assertIn("| 42 | Extended budget | finetune | 12 |", text)

    def test_scored_rejection_has_all_metrics_sources_intervals_and_chronology(self):
        bundle = example(self.directory, scored=True)
        writer.validate_bundle(bundle)
        text = writer.render(bundle)
        self.assertIn("did not establish a robust development improvement", text)
        self.assertIn("| DERM12345 | Extended budget |", text)
        self.assertIn("| HAM10000 | Extended budget |", text)
        self.assertIn("[[70, 30], [0, 10]]", text)
        self.assertIn("-20.00 to +1.00 pp", text)
        self.assertIn("specificity loss at most 3pp", text)
        self.assertIn("Policy frozen 2026-11-06T12:50:00-05:00", text)
        self.assertIn("scoring predictions predate this policy", text)

    def test_inner_rule_requires_strict_improvement_and_later_checkpoint(self):
        for score, epoch in ((.65, 8), (.64, 8), (.7, 4)):
            bundle = example(self.directory, scored=True)
            pair = bundle["pairs"][42]
            pair["arms"]["candidate"]["selection"]["selected"].update(score=score, epoch_one_based=epoch)
            pair["gate"].update(candidate_score=score, selected_candidate_epoch=epoch)
            with self.subTest(score=score, epoch=epoch), self.assertRaisesRegex(ValueError, "Inner-selection gate"):
                writer.validate_bundle(bundle)

    def test_unscored_pair_rejects_invented_metrics_thresholds_and_success(self):
        for key, value in (("scoring", {}), ("bootstrap", {}), ("thresholds", {}), ("pilot_success", True)):
            bundle = example(self.directory)
            bundle["pairs"][42]["report"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                writer.validate_bundle(bundle)

    def test_repeat_training_required_but_unscored_repeat_cannot_be_accepted(self):
        bundle = example(self.directory, scored=True)
        bundle["pairs"][42]["report"]["pilot_success"] = True
        with self.assertRaisesRegex(ValueError, "both conditional repeat"):
            writer.validate_bundle(bundle)
        bundle["result"].update(completed_seeds=[42, 137, 314], unattempted_seeds=[], unscored_seeds=[137])
        for seed, scored in ((137, False), (314, True)):
            pair = copy.deepcopy(example(self.directory, scored)["pairs"][42])
            pair["report"]["seed"] = seed
            bundle["pairs"][seed] = pair
        writer.validate_bundle(bundle)
        text = writer.render(bundle)
        self.assertIn("Seed 137: outer evaluation omitted", text)
        self.assertIn("Matched scored results, seed 314", text)
        bundle["result"]["decision"]["robust_development_success"] = True
        with self.assertRaisesRegex(ValueError, "cannot claim a robust gain"):
            writer.validate_bundle(bundle)

    def test_fallback_trigger_completion_and_plan_binding_are_required(self):
        for field in ("incomplete", "first_passed", "plan_mutation"):
            bundle = example(self.directory)
            if field == "incomplete":
                bundle["completion"]["status"] = "running"
            elif field == "first_passed":
                bundle["activation"]["first_pilot_success"] = True
            else:
                bundle["plan"]["hypothesis"] = "Changed after report."
            with self.subTest(field=field), self.assertRaises(ValueError):
                writer.validate_bundle(bundle)

    def test_complete_verified_tree_loads_and_mutation_or_outer_artifacts_fail(self):
        bundle = example(self.directory)
        persist_example(bundle)
        with patch.object(writer, "CONTROL_ORIGIN", bundle["pairs"][42]["arms"]["control"]["directory"]):
            loaded = writer.load_evidence(self.directory)
            self.assertEqual(loaded["result"]["unscored_seeds"], [42])
            self.assertGreater(len(loaded["evidence_sha256"]), 15)
            unexpected = self.directory/"seed_42/candidate/scoring"
            unexpected.mkdir()
            with self.assertRaisesRegex(ValueError, "unexpected fresh outer"):
                writer.load_evidence(self.directory)
            unexpected.rmdir()
            target = self.directory/"seed_42/inner_selection_gate.json"
            target.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after verification"):
                writer.load_evidence(self.directory)

    def test_missing_or_failed_verification_and_unverified_input_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            writer.load_evidence(self.directory)
        bundle = example(self.directory)
        persist_example(bundle)
        verification = self.directory/"final_verification.json"
        record = writer.read_json(verification)
        key = str((self.directory/"study_result.json").relative_to(writer.ROOT))
        record["checked_sha256"].pop(key)
        verification.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not independently hash-verified"):
            writer.load_evidence(self.directory)
        record["status"] = "failed"
        verification.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must have passed"):
            writer.load_evidence(self.directory)

    def test_report_provenance_is_idempotent_and_existing_files_preserved(self):
        destination = self.directory/"report.md"
        with patch.object(writer, "load_evidence", return_value=example(self.directory)):
            first = writer.write_report(self.directory, destination)
            self.assertEqual(first, writer.write_report(self.directory, destination))
            self.assertFalse(first["publication_or_promotion"])
            self.assertEqual(first["unscored_seeds"], [42])
            self.assertEqual(first["report_sha256"], writer.file_hash(destination))
            destination.write_text("preserve me", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserved"):
                writer.write_report(self.directory, destination)
            self.assertEqual(destination.read_text(), "preserve me")

    def test_external_destination_and_changed_provenance_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "inside"):
            writer.write_report(self.directory, writer.ROOT.parent/"outside.md")
        with patch.object(writer, "load_evidence", return_value=example(self.directory)):
            destination = self.directory/"report.md"
            writer.write_report(self.directory, destination)
            (self.directory/"report_provenance.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is preserved"):
                writer.write_report(self.directory, destination)

    def test_interpretation_retains_sampling_chronology_and_causal_limits(self):
        text = writer.render(example(self.directory))
        for phrase in ("not contemporaneously retrained", "before the source-independence candidate's calibration/scored outcomes",
                "more checkpoint-selection opportunities", "77,312 historical microbatches", "does not estimate whether",
                "No genuinely eligible untouched independent", "32,000 fixed fine-tuning draws", "25% melanoma mass",
                "The published model is unchanged", "historical control time is excluded", "Their outcomes are not pooled"):
            if phrase.startswith("Their"):
                phrase = phrase.lower()
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)
        self.assertIn(writer.RELEASE_SHA, text)
        self.assertIn(writer.NATURAL_SHA, text)


if __name__ == "__main__":
    unittest.main()
