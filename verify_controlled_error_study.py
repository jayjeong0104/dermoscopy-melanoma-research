"""Independent CPU verification of the completed training-error study artifacts.

Reads metadata, checkpoints and saved predictions, never original image bytes.
Does not import the trainer, sampler, audit decision code or evaluation code.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "artifacts/training_error_study_20261104"
KEYS = ["source", "lesion_id", "split_group_id", "target"]
IDENTITY = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis",
            "diagnosis_label_available", "sha256", "image_path"]
ARMS = ("control", "candidate", "natural_reference")
PINS = {
    "base_training_manifest.csv": "bd4cc681e851fac286966564fd4bcd5c05a6488722005020709966995afe79ab",
    "study_folds.csv": "1d506537385d8e1f429832a2ebc405b892c29bbb479288a103fbf6de835c2208",
    "calibration_manifest.csv": "1c53743927696e0cd8cecfbf0640c123bd5edb644bd2b6e17a0efaa3b7b1a4b8",
    "scored_manifest.csv": "c3ee4d8b0ee698a2915cd51e6e968de5d7d3bad20da3efb99eaa12d81a18a8c5",
    "model_selection_manifest.csv": "fa7f9b0669754785e8e7092ff0247bfe7818cbed468fa9576b9cd29d8fc7ff42",
    "partitions.csv": "a12f53024bf392924505f91c6a418a6b65de347deebe60d0cb9bafb56d296dc7",
}
NATURAL_SHA = "c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local(value, relative=ROOT):
    text = str(value).replace("\\", "/")
    if os.name == "nt" and text.startswith("/mnt/") and len(text) > 7 and text[6] == "/":
        text = text[5].upper() + ":/" + text[7:]
    elif os.name != "nt" and len(text) > 2 and text[1:3] == ":/":
        text = "/mnt/" + text[0].lower() + "/" + text[3:]
    path = Path(text)
    return (path if path.is_absolute() else relative / path).resolve()


def instant(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Evidence timestamps must have a timezone.")
    return result


def ordered(frame, columns=KEYS):
    return frame.sort_values(columns).reset_index(drop=True)


def threshold_for(truth, scores, recall):
    y, p = np.asarray(truth), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Calibration needs aligned binary classes.")
    if not 0 < recall <= 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid threshold input.")
    positives = np.sort(p[y == 1])
    return float(positives[len(positives) - math.ceil(recall * len(positives))])


def point_metrics(truth, scores, threshold=None, calls=None):
    y, p = np.asarray(truth, dtype=int), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not set(np.unique(y)) <= {0, 1}:
        raise ValueError("Metrics need aligned nonempty binary vectors.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predicted probability.")
    prediction = p >= threshold if calls is None else np.asarray(calls, dtype=bool)
    if prediction.shape != y.shape:
        raise ValueError("Decisions do not align.")
    positive = y == 1
    tp, fn = int((positive & prediction).sum()), int((positive & ~prediction).sum())
    fp, tn = int((~positive & prediction).sum()), int((~positive & ~prediction).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both = sensitivity is not None and specificity is not None
    return {"support": len(y), "positive_support": tp + fn, "negative_support": tn + fp,
        "true_positives": tp, "false_negatives": fn, "false_positives": fp, "true_negatives": tn,
        "recall": sensitivity, "sensitivity": sensitivity, "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else None,
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": .5 * (sensitivity + specificity) if both else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "brier_score": float(np.mean((p - y) ** 2))}


def operating_gates(candidate, reference):
    a, b = candidate["metrics"], reference["metrics"]
    sources = {}
    for source, current in candidate["by_source"].items():
        before = reference["by_source"][source]
        both = all(x[k] is not None for x in (current, before) for k in ("sensitivity", "specificity"))
        checks = {"source_has_both_classes": both,
            "recall_loss_at_most_3pp": bool(both and current["sensitivity"] >= before["sensitivity"] - .03 - 1e-12),
            "extra_false_negatives_at_most_one": current["false_negatives"] <= before["false_negatives"] + 1,
            "specificity_loss_at_most_3pp": bool(both and current["specificity"] >= before["specificity"] - .03 - 1e-12)}
        sources[source] = {"checks": checks, "passed": all(checks.values()),
            "false_negative_change": current["false_negatives"] - before["false_negatives"],
            "sensitivity_change": current["sensitivity"] - before["sensitivity"] if both else None,
            "specificity_change": current["specificity"] - before["specificity"] if both else None}
    checks = {"scoring_sensitivity_at_least_95_percent": a["sensitivity"] >= .95,
        "false_positives_reduced_at_least_20_percent": b["false_positives"] > 0 and 10*a["false_positives"] <= 8*b["false_positives"],
        "no_additional_total_false_negatives": a["false_negatives"] <= b["false_negatives"],
        "overall_accuracy_strictly_higher": a["accuracy"] > b["accuracy"],
        "balanced_accuracy_strictly_higher": a["balanced_accuracy"] > b["balanced_accuracy"],
        "all_source_regression_limits_pass": all(x["passed"] for x in sources.values())}
    return {"passed": all(checks.values()), "gates": checks, "by_source": sources,
        "false_positive_reduction_fraction": 1 - a["false_positives"] / b["false_positives"] if b["false_positives"] else None}


def aggregate_raw(images):
    p = np.clip(images.direct_probability.to_numpy(dtype=np.float32), 1e-6, 1-1e-6)
    rows = images[KEYS].copy()
    rows["logit"] = np.log(p/(1-p))
    means = rows.groupby(KEYS, sort=True).logit.mean()
    return (1/(1+np.exp(-means))).rename("recomputed_probability").reset_index()


def freeze_chronology(policy, binding, calibration_finished, scoring_started):
    """Evaluate recorded order, not filesystem modification timestamps."""
    frozen, bound = instant(policy["frozen_at"]), instant(binding["bound_at"])
    return (policy["scored_labels_used"] is False and binding["scored_labels_used_to_freeze"] is False and
        binding["frozen_at"] == policy["frozen_at"] and
        instant(calibration_finished) <= frozen <= bound <= instant(scoring_started))


class Verifier:
    def __init__(self, output=DEFAULT):
        self.output = Path(output).resolve()
        self.issues, self.hashes, self.markers = [], {}, set()
        self.checks = 0

    def check(self, condition, detail):
        self.checks += 1
        if not condition:
            self.issues.append(detail)
        return bool(condition)

    def digest(self, path):
        path = Path(path).resolve()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dcm", ".bmp", ".webp"}:
            raise ValueError("Verifier refuses original image access.")
        if path not in self.hashes:
            with path.open("rb") as stream:
                self.hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.hashes[path]

    def binding(self, path, expected, label):
        path = Path(path)
        return self.check(path.is_file() and self.digest(path) == expected, label)

    def marker(self, path, stack=None):
        path = Path(path).resolve()
        stack = set() if stack is None else stack
        if path in stack:
            raise ValueError("Cyclic completion marker.")
        if path in self.markers:
            return
        stack.add(path); self.markers.add(path)
        marker = read(path)
        self.check(bool(marker.get("outputs_sha256")), f"Empty completion bindings: {path}")
        for name, expected in marker.get("outputs_sha256", {}).items():
            target = (path.parent / name).resolve()
            if not self.check(target.is_relative_to(path.parent), f"Completion path escape: {path}/{name}"):
                continue
            if self.binding(target, expected, f"Completion content mismatch: {target}") and target.name.endswith("_complete.json"):
                self.marker(target, stack)
        stack.remove(path)

    def compare(self, actual, expected, label):
        if isinstance(actual, dict):
            for key, value in actual.items():
                if self.check(isinstance(expected, dict) and key in expected, f"{label}: missing {key}"):
                    self.compare(value, expected[key], f"{label}/{key}")
        elif isinstance(actual, float) and isinstance(expected, (float, int)):
            self.check(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), f"{label}: {actual!r} != {expected!r}")
        else:
            self.check(actual == expected, f"{label}: {actual!r} != {expected!r}")

    def same_rows(self, first, second, columns, label, sort=None):
        try:
            pd.testing.assert_frame_equal(ordered(first[columns], sort or columns), ordered(second[columns], sort or columns),
                check_dtype=False, rtol=0, atol=1e-12)
        except AssertionError as error:
            self.check(False, f"{label}: rows differ: {str(error)[:180]}")
        else:
            self.check(True, label)

    def frozen_plan(self, directory, name):
        plan = read(directory / name)
        for relative, expected in plan["input_sha256"].items():
            self.binding(local(relative), expected, f"Frozen input changed: {relative}")
        for name, expected in plan["code_sha256"].items():
            self.binding(ROOT/name, expected, f"Frozen code changed: {name}")
            self.binding(directory/"code_snapshot"/name, expected, f"Frozen snapshot changed: {name}")
        return plan

    def attempts(self, path):
        attempts = read(path)["attempts"]
        self.check(bool(attempts), f"Empty attempts: {path}")
        complete = [x for x in attempts if x.get("status") == "complete"]
        self.check(bool(complete) and attempts[-1] in complete, f"Phase not completed: {path}")
        for attempt in complete:
            self.check(attempt["exit_code"] == 0 and instant(attempt["started_at"]) <= instant(attempt["finished_at"]), f"Invalid phase chronology: {path}")
        return attempts

    def image_aggregation(self, directory, manifest, selected_sha, role):
        raw = pd.read_csv(directory/"predictions.csv")
        images = pd.read_csv(directory/"image_predictions.csv")
        self.same_rows(images, manifest, IDENTITY, f"{directory}: inference image identities", ["source", "image_id"])
        aggregate = aggregate_raw(images)
        self.same_rows(raw, manifest[KEYS].drop_duplicates(), KEYS, f"{directory}: lesion coverage")
        merged = raw.merge(aggregate, on=KEYS, validate="one_to_one", how="outer")
        error = float(np.max(np.abs(merged.direct_probability - merged.recomputed_probability)))
        self.check(not merged.isna().any().any() and error <= 3e-7, f"{directory}: noncanonical aggregation, max error {error}")
        plan = read(directory/"inference_plan.json")
        self.check(plan["model_sha256"] == selected_sha and plan["selection_checkpoint_sha256_verified"] is True,
            f"{directory}: inference used unselected model")
        self.check(plan["views"] == 1 and plan["image_size"] == 300 and plan["batch_size"] == 4 and
            plan["direct_aggregation"] == "sigmoid_mean_clipped_logit" and plan["clip"] == 1e-6 and
            plan["mixed_precision_policy"] == "mixed_float16" and plan["test_or_hiba_inference"] is False,
            f"{directory}: inference recipe changed")
        self.check(plan["study_role"] == role, f"{directory}: incorrect inference role")
        for name, expected in plan["code_sha256"].items():
            self.binding(directory/"code_snapshot"/name, expected, f"Inference snapshot changed: {directory}/{name}")
        return raw, images

    def training(self, directory, expected, plan_at, policy_path):
        marker = read(directory/"training_complete.json")
        run = local(marker["run_dir"])
        self.check(run.parent == (directory/"training").resolve(), f"Unexpected run directory: {run}")
        config = read(run/"run_config.json")
        self.check(config["weights"] == "imagenet" and config["warm_start_model"] is None and config["finalization_mode"] == "none",
            f"{run}: historical initialization or test finalization")
        self.check(config["checkpoint_metric"] == "lesion_operating" and config["selection_score"] == "direct" and
            config["minimum_operating_recall"] == .95, f"{run}: checkpoint objective changed")
        self.check(config["head_epochs"] == 2 and config["fine_tune_epochs"] == 4 and config["steps_per_epoch"] == 1000 and
            config["batch_size"] == 4 and config["gradient_accumulation_steps"] == 4, f"{run}: budget changed")
        self.binding(policy_path, config["sampling_policy_file_sha256"], f"{run}: policy changed")
        for name, frame in expected.items():
            self.same_rows(pd.read_csv(run/f"{name}_split.csv", low_memory=False), frame, IDENTITY,
                f"{run}: actual {name} split", ["source", "image_id"])
        attempts = self.attempts(directory/"training.attempts.json")
        self.check(instant(plan_at) <= min(instant(a["started_at"]) for a in attempts), f"{run}: training before registration")
        selected = read(directory/"selection.json")["selected"]
        self.check(local(selected["checkpoint"]).parent == run, f"{run}: selected checkpoint outside run")
        self.binding(local(selected["checkpoint"]), selected["sha256"], f"{run}: checkpoint bytes changed")
        history = pd.read_csv(run/"training_history.csv")
        self.check(np.isfinite(history.val_operating_score).all(), f"{run}: nonfinite selection metric")
        winner = history.iloc[int(np.argmax(history.val_operating_score.to_numpy()))]
        self.check(winner.stage == selected["stage"] and int(winner.epoch)+1 == selected["epoch_one_based"] and
            math.isclose(winner.val_operating_score, selected["score"], abs_tol=1e-12), f"{run}: checkpoint not selected by frozen rule")
        budgets = []
        for stage, epochs in (("head", 2), ("finetune", 4)):
            budget = read(run/f"sampling_budget_{stage}.json")
            part = history.loc[history.stage.eq(stage)]
            self.check(len(part) == epochs and budget["epochs"] == epochs and budget["microbatches"] == epochs*1000 and
                budget["image_draws"] == epochs*4000 and budget["nominal_optimizer_updates"] == epochs*250,
                f"{run}/{stage}: incomplete consumed budget")
            self.check(0 <= budget["optimizer_updates"] <= budget["nominal_optimizer_updates"] and
                budget["optimizer_update_shortfall"] == budget["nominal_optimizer_updates"]-budget["optimizer_updates"],
                f"{run}/{stage}: invalid applied optimizer count")
            self.check(part.iloc[-1].consumed_train_microbatches == budget["microbatches"] and
                part.iloc[-1].applied_optimizer_updates == budget["optimizer_updates"], f"{run}/{stage}: counters mismatch")
            budgets.append(budget)
        return {"run": run, "config": config, "selected": selected, "budgets": budgets,
            "attempts": attempts, "initialization": read(run/"model_initialization.json")}

    def audit(self, expected_fit):
        directory = self.output/"audit"
        plan = self.frozen_plan(directory, "audit_plan.json")
        marker = read(directory/"audit_complete.json")
        for name, expected in marker["input_sha256"].items():
            self.binding(directory/name, expected, f"Completed audit input changed: {name}")
        fit = pd.read_csv(directory/"fit_manifest.csv", low_memory=False)
        self.same_rows(fit, expected_fit, IDENTITY, "Audit is exactly original fitting pool", ["source", "image_id"])
        self.check(fit.study_role.eq("fit").all() and fit.original_fold.isin([2,3,4]).all(), "Audit contains protected roles")
        evidence = read(directory/"oof_evidence.json")
        self.binding(directory/"audit_plan.json", evidence["audit_plan_sha256"], "OOF plan mismatch")
        self.check(evidence["prediction_provider"] == "fresh_imagenet_b1_group_oof" and evidence["project_warm_start"] is False, "OOF provider changed")
        predictions = pd.read_csv(directory/"oof_predictions.csv")
        self.same_rows(predictions, fit[KEYS].drop_duplicates(), KEYS, "OOF lesion coverage")
        self.check(not predictions.duplicated(["source", "lesion_id"]).any() and set(predictions.oof_fold) == {0,1}, "OOF duplicated or missing fold")
        all_images, folds = [], []
        for fold in (0,1):
            sub = directory/f"fold_{fold}"
            pieces = {role: pd.read_csv(sub/f"{role}_manifest.csv", low_memory=False) for role in ("train", "selection", "oof")}
            self.same_rows(pd.concat(pieces.values()), fit, IDENTITY, f"OOF {fold} complete fitting partition", ["source", "image_id"])
            for i, first in enumerate(pieces):
                for second in list(pieces)[:i]:
                    for key in ("split_group_id", "lesion_id", "sha256", "image_id"):
                        self.check(not set(pieces[first][key]) & set(pieces[second][key]), f"OOF {fold}: {key} overlap")
            trained = self.training(sub, {"train": pieces["train"], "val": pieces["selection"], "test": pieces["oof"]},
                plan["preregistered_at"], sub/"sampling_policy.json")
            raw = {}
            for role in ("selection", "oof"):
                raw[role], image_rows = self.image_aggregation(sub/role, pieces[role], trained["selected"]["sha256"], "audit_"+role)
                self.attempts(sub/f"{role}.attempts.json")
                if role == "oof": all_images.append(image_rows.assign(oof_fold=fold))
            threshold = threshold_for(raw["selection"].target, raw["selection"].direct_probability, .95)
            scores = predictions.loc[predictions.oof_fold.eq(fold)]
            self.same_rows(scores, raw["oof"], KEYS+["direct_probability"], f"OOF {fold}: concatenated scores", KEYS)
            self.check(np.allclose(scores.audit_threshold, threshold, rtol=0, atol=1e-12) and
                np.array_equal(scores.prediction, (scores.direct_probability >= threshold).astype(int)), f"OOF {fold}: threshold or decisions mismatch")
            spec = next(x for x in evidence["folds"] if x["fold"] == fold)
            self.check(spec["checkpoint_sha256"] == trained["selected"]["sha256"] and
                abs(spec["diagnostic_threshold"]-threshold) < 1e-12, f"OOF {fold}: evidence mismatch")
            folds.append({"fold": fold, "heldout_images": len(pieces["oof"]), "threshold": threshold,
                "checkpoint_sha256": trained["selected"]["sha256"]})
        combined_images = pd.concat(all_images, ignore_index=True)
        self.same_rows(pd.read_csv(directory/"oof_image_predictions.csv"), combined_images,
            list(combined_images.columns), "OOF concatenated image scores", ["source", "image_id"])
        self.check(not combined_images.duplicated(["source", "image_id"]).any(), "OOF image assigned more than once")
        audited = pd.read_csv(directory/"audited_lesions.csv")
        self.same_rows(audited, predictions, KEYS+["oof_fold", "direct_probability", "audit_threshold", "prediction"],
            "Audit uses recorded OOF errors", KEYS)
        eligible = audited.target.eq(0) & audited.diagnosis.isin(["NV", "BKL"]) & audited.diagnosis_label_available.eq(1)
        fp = audited.target.eq(0) & audited.prediction.eq(1)
        useful = []
        for source, source_rows in audited.groupby("source"):
            good = []
            for fold in (0,1):
                rows = source_rows.loc[source_rows.oof_fold.eq(fold)]
                metric = point_metrics(rows.target, rows.direct_probability, calls=rows.prediction)
                good.append(metric["positive_support"] >= 10 and metric["negative_support"] >= 30 and metric["roc_auc"] >= .65)
            if all(good): useful.append(source)
        concentration = 0
        for source, indices in audited.groupby("source").groups.items():
            n = int(fp.loc[indices].sum()); e = int((fp & eligible).loc[indices].sum())
            concentration += int(n >= 20 and e >= .5*n)
        audit_gate = {"useful_within_source_ranking_in_both_folds": len(useful) >= 2,
            "sufficient_false_positives": int(fp.sum()) >= 100,
            "lookalikes_explain_overall_false_positives": bool(fp.sum() and (fp & eligible).sum()/fp.sum() >= .60),
            "lookalikes_explain_multiple_sources": concentration >= 2}
        report = read(directory/"audit_report.json")
        self.compare(audit_gate, report["hard_negative_gate"]["criteria"], "Independent audit justification")
        decision = read(directory/"audit_decision.json")
        self.check(all(audit_gate.values()) == decision["audit_candidate_gate_passed"] == report["hard_negative_gate"]["passes"], "Audit gate decision mismatch")
        self.binding(directory/"audit_complete.json", decision["audit_complete_sha256"], "Audit decision completion mismatch")
        weights = pd.read_csv(directory/decision["weights_file"])
        self.binding(directory/decision["weights_file"], decision["weights_sha256"], "Audit weight CSV changed")
        expected = audited[KEYS].assign(weight=1)
        hardness = audited.loc[eligible].groupby(["oof_fold", "source", "diagnosis"]).direct_probability.rank(method="average", pct=True)
        ranked = audited.loc[eligible, ["source", "lesion_id", "diagnosis"]].assign(hardness=hardness)
        for _, group in ranked.groupby(["source", "diagnosis"]):
            chosen = group.sort_values(["hardness", "source", "lesion_id"], ascending=[False,True,True]).head(math.floor(.2*len(group))).index
            expected.loc[chosen, "weight"] = 2
        self.same_rows(weights, expected, KEYS+["weight"], "Independently reproduced training weights", KEYS)
        for source, rows in weights.groupby("source"):
            self.check(int(rows.weight.eq(2).sum()) <= math.floor(.2*int(rows.target.eq(0).sum())), f"{source}: selected negative cap")
        return {"folds": folds, "audit_gates": audit_gate, "false_positives": int(fp.sum()),
            "eligible_false_positives": int((fp & eligible).sum()), "boosted_lesions": int(weights.weight.eq(2).sum())}, weights

    def sampling_pair(self, seed, fitting, training, weights):
        frame = fitting.sort_values(["source", "image_id"]).reset_index(drop=True).copy()
        def unit(row):
            p = row.patient_id
            missing = pd.isna(p) or str(p).strip().lower() in {"", "none", "nan", "null", "unknown"}
            return (str(row.source), "lesion", str(row.lesion_id)) if missing else (str(row.source), "patient", str(p).strip())
        frame["unit"] = [unit(r) for r in frame.itertuples()]
        base_probability = np.zeros(len(frame))
        source_weights = {}
        for label, mass in ((0,.75),(1,.25)):
            counts = frame.loc[frame.target.eq(label)].groupby("source").unit.nunique()
            source_weights[str(label)] = (counts/counts.sum()).to_dict()
            for source, rows in frame.loc[frame.target.eq(label)].groupby("source"):
                patients = rows.unit.nunique()
                lesions = rows.groupby("unit").lesion_id.transform("nunique").to_numpy()
                photos = rows.groupby(["unit", "lesion_id"]).image_id.transform("size").to_numpy()
                base_probability[rows.index] = mass*source_weights[str(label)][source]/patients/lesions/photos
        indexes = pd.MultiIndex.from_frame(frame[["source", "lesion_id"]])
        lesion_weight = weights.set_index(["source", "lesion_id"]).weight.reindex(indexes).to_numpy(float)
        weighted_probability = base_probability.copy()
        for _, rows in frame.loc[frame.target.eq(0)].groupby("source"):
            idx = rows.index.to_numpy(); values = base_probability[idx]*lesion_weight[idx]
            weighted_probability[idx] = values*(base_probability[idx].sum()/values.sum())
        schedules, result = {}, {}
        for arm, probability in (("control",base_probability),("candidate",weighted_probability)):
            policy = read(self.output/"policies"/f"{arm}_{seed}.json")
            self.compare(source_weights, policy["source_probabilities_given_class"], f"{arm}: source probability masses")
            self.check(np.allclose(probability, [x["expected_probability"] for x in policy["images"]], rtol=0, atol=1e-15), f"{arm}: expected probability mismatch")
            self.check([(x["source"],x["image_id"]) for x in policy["images"]] == list(zip(frame.source,frame.image_id)), f"{arm}: sampling image order changed")
            scheduled, stages = Counter(), {}
            for stage, spec in policy["stages"].items():
                indices = np.asarray(spec["draw_indices"],dtype=int)
                self.check(len(indices) == spec["epochs"]*spec["steps_per_epoch"]*spec["batch_size"] and
                    ((indices>=0)&(indices<len(frame))).all(), f"{arm}/{stage}: invalid schedule size/indices")
                rows = frame.iloc[indices]; stages[stage] = rows.reset_index(drop=True)
                counts = Counter(zip(rows.source,rows.target)); scheduled.update(counts)
                self.check(int(rows.target.sum()) == len(rows)//4, f"{arm}/{stage}: melanoma quota changed")
            schedules[arm] = stages
            exposure = read(training[arm]["run"]/"sampling_exposure_consumed.json")
            self.check(dict(scheduled) == {(x["source"],x["target"]):x["draws"] for x in exposure["class_source"]}, f"{arm}: consumed exposure differs from schedule")
            self.check(exposure["draws"] == 24000 == sum(scheduled.values()), f"{arm}: consumed draw total changed")
            result[arm] = {"draws": exposure["draws"], "class_source": exposure["class_source"]}
        for stage in schedules["control"]:
            a,b = schedules["control"][stage],schedules["candidate"][stage]
            self.check(Counter(zip(a.source,a.target)) == Counter(zip(b.source,b.target)), f"{stage}: class/source quotas differ")
            self.check(np.array_equal(a.target,b.target) and
                list(zip(a.loc[a.target.eq(1)].source,a.loc[a.target.eq(1)].image_id)) ==
                list(zip(b.loc[b.target.eq(1)].source,b.loc[b.target.eq(1)].image_id)), f"{stage}: actual melanoma draws changed")
        frame["base"],frame["candidate"] = base_probability, weighted_probability
        for key in (["unit"],["source","lesion_id"]):
            mass=frame.groupby(key)[["base","candidate"]].sum()
            self.check((mass.candidate/mass.base).between(.5-1e-12,2+1e-12).all(), f"{key}: expected contribution cap violated")
        return result

    def seed(self, seed, plan, fitting, weights, expected_splits):
        directory=self.output/f"seed_{seed}"
        report=read(directory/"report.json"); policy=read(directory/"frozen_operating_policy.json")
        self.check(policy["target"]==.975 and policy["scored_labels_used"] is False, "Calibration policy changed")
        frozen=instant(policy["frozen_at"])
        self.binding(self.output/"data/calibration_manifest.csv",policy["calibration_manifest_sha256"],"Calibration identity changed")
        training={arm:self.training(directory/arm,expected_splits,plan["preregistered_at"],self.output/"policies"/f"{arm}_{seed}.json")
            for arm in ("control","candidate")}
        self.check(training["control"]["initialization"]==training["candidate"]["initialization"]==read(directory/"matched_initialization.json")["initialization"],"Matched initialization differs")
        a,b=[read(training[arm]["run"]/"metadata_schema.json") for arm in ("control","candidate")]
        self.check(a==b,"Matched metadata schema differs")
        allowed={"output_root","sampling_policy_file","sampling_policy_file_sha256","resume_run_dir"}
        a,b=[{k:v for k,v in training[arm]["config"].items() if k not in allowed} for arm in ("control","candidate")]
        self.check(a==b,"Matched recipe differs beyond intervention paths")
        result={"training":{},"thresholds":{},"calibration":{},"scoring":{},"sampling":self.sampling_pair(seed,fitting,training,weights)}
        for arm,run in training.items():
            result["training"][arm]={"selected":run["selected"],"budgets":run["budgets"],"initialization_sha256":run["initialization"]["sha256"]}
            binding = read(directory/arm/"scoring_policy_binding.json")
            self.binding(directory/"frozen_operating_policy.json", binding["policy_sha256"], f"{arm}: scoring policy binding changed")
            cal_attempts = self.attempts(directory/arm/"calibration.attempts.json")
            scored_attempts = self.attempts(directory/arm/"scoring.attempts.json")
            cal_end = max(x["finished_at"] for x in cal_attempts if x.get("status") == "complete")
            scored_start = min(x["started_at"] for x in scored_attempts)
            self.check(freeze_chronology(policy, binding, cal_end, scored_start), f"{arm}: calibration/freeze/binding/scoring order invalid")
            training_end = max(instant(x["finished_at"]) for x in run["attempts"] if x.get("status") == "complete")
            self.check(training_end <= min(instant(x["started_at"]) for x in cal_attempts), f"{arm}: calibration before completed training")
        calibration=pd.read_csv(directory/"calibration_scores.csv")
        scoring=pd.read_csv(directory/"scoring_scores.csv")
        self.check(not set(calibration.split_group_id)&set(scoring.split_group_id),"Calibration/scoring group overlap")
        for role,frame in (("calibration",calibration),("scoring",scoring)):
            manifest=pd.read_csv(self.output/"data"/f"{'scored' if role=='scoring' else role}_manifest.csv",low_memory=False)
            self.same_rows(frame,manifest[KEYS].drop_duplicates(),KEYS,f"{role}: pinned lesion membership")
            for arm in ARMS:
                threshold=threshold_for(calibration.target,calibration[arm],.975)
                self.check(threshold==policy["thresholds"][arm]==report["thresholds"][arm],f"{arm}: frozen threshold mismatch")
                result["thresholds"][arm]=threshold
                current={"metrics":point_metrics(frame.target,frame[arm],threshold),"by_source":{}}
                for source,group in frame.groupby("source"):
                    current["by_source"][source]=point_metrics(group.target,group[arm],threshold)
                self.compare(current,report[role][arm],f"{role}/{arm} independent metrics")
                result[role][arm]=current
                if arm=="natural_reference":
                    raw=pd.read_csv(self.output/"baseline/natural_canonical_scores.csv")
                else:
                    raw,_=self.image_aggregation(directory/arm/role,manifest,training[arm]["selected"]["sha256"],"scored" if role=="scoring" else role)
                    attempts=self.attempts(directory/arm/f"{role}.attempts.json")
                    if role=="calibration":
                        self.check(max(instant(x["finished_at"]) for x in attempts if x.get("status")=="complete")<=frozen,
                            f"{arm}: freeze before calibration completion")
                    else:
                        self.check(frozen<=min(instant(x["started_at"]) for x in attempts),f"{arm}: scored inference before threshold freeze")
                merged=frame.merge(raw[KEYS+["direct_probability"]],on=KEYS,validate="one_to_one")
                self.check(len(merged)==len(frame) and np.array_equal(merged[arm],merged.direct_probability),f"{role}/{arm}: combined score mismatch")
        decisions=pd.read_csv(directory/"scored_decisions.csv")
        for arm in ARMS:
            rows=ordered(decisions.loc[decisions.arm.eq(arm)]); reference=ordered(scoring)
            self.same_rows(rows,reference,KEYS,f"{arm}: scored decision identities")
            self.check(np.array_equal(rows.prediction,(reference[arm]>=result["thresholds"][arm]).astype(int)),f"{arm}: saved decisions mismatch")
        result["comparisons"]={reference:operating_gates(result["scoring"]["candidate"],result["scoring"][reference]) for reference in ("control","natural_reference")}
        self.compare(result["comparisons"],report["comparisons"],"Independent operating gates")
        result["pilot_success"]=all(x["passed"] for x in result["comparisons"].values())
        self.check(result["pilot_success"]==report["pilot_success"],"Pilot acceptance differs")
        bootstrap=report["bootstrap"]
        self.check(bootstrap["seed"]==20261104 and bootstrap["requested_replicates"]==2000 and bootstrap["conditional_on_fitted_models"] is True,
            "Bootstrap configuration changed")
        self.check("calibration and scoring groups resampled separately" in bootstrap["method"] and "thresholds refitted at 97.5%" in bootstrap["method"],"Bootstrap declared method changed")
        for reference,metrics in bootstrap["comparisons"].items():
            for metric,bounds in metrics.items():
                self.check(0<=bounds["valid_replicates"]<=2000 and
                    (bounds["lower_95"] is None or bounds["lower_95"]<=bounds["upper_95"]),f"Invalid bootstrap bounds: {reference}/{metric}")
        result["bootstrap_configuration_verified_intervals_not_rerun"]=True
        return result

    def run(self):
        if not (self.output/"study_complete.json").exists():
            raise ValueError("Study not complete; final verification cannot run yet.")
        for path in sorted(self.output.rglob("*_complete.json")):
            self.marker(path)
        plan=self.frozen_plan(self.output,"experiment_plan.json")
        for name,expected in PINS.items():
            self.binding(self.output/"data"/name,expected,f"Pinned original partition changed: {name}")
        base=pd.read_csv(self.output/"data/base_training_manifest.csv",low_memory=False)
        fit=base.loc[base.study_role.eq("fit")].copy()
        selection=pd.read_csv(self.output/"data/model_selection_manifest.csv",low_memory=False)
        test=base.loc[base.original_fold.eq(0)].copy()
        calibration=pd.read_csv(self.output/"data/calibration_manifest.csv",low_memory=False)
        scoring=pd.read_csv(self.output/"data/scored_manifest.csv",low_memory=False)
        for name,frame,role in (("fit",fit,"fit"),("selection",selection,"model_selection"),("calibration",calibration,"calibration"),("scored",scoring,"scored")):
            # The original selection manifest uses role model_selection; confirm from frozen source.
            expected_role="selection" if name=="selection" and set(frame.study_role)=={"selection"} else role
            self.check(frame.study_role.eq(expected_role).all(),f"Unexpected {name} role")
        sets=[set(x.split_group_id) for x in (fit,selection,calibration,scoring,test)]
        for i in range(len(sets)):
            for j in range(i): self.check(not sets[i]&sets[j],f"Primary groups overlap: {i}/{j}")
        audit,weights=self.audit(fit)
        baseline=read(self.output/"baseline/baseline_verification.json")
        self.check(baseline["checkpoint_sha256"]==NATURAL_SHA,"Natural reference lineage changed")
        natural=ROOT/"artifacts/natural_lesion_20261006/training/run_20261006_174318/best_finetune_model.keras"
        self.binding(natural,NATURAL_SHA,"Natural reference checkpoint bytes changed")
        completion=read(self.output/"study_result.json")
        seeds=[int(x) for x in completion["completed_seeds"]]
        results={str(seed):self.seed(seed,plan,fit,weights,{"train":fit,"val":selection,"test":test}) for seed in seeds}
        authorized=results["42"]["pilot_success"]
        self.check(seeds==([42,137,314] if authorized else [42]),"Conditional repeats violated")
        self.check(completion["unattempted_seeds"]==([] if authorized else [137,314]),"Unattempted seed record differs")
        if not authorized:
            self.check(completion["decision"].get("accepted") is False,"Failed pilot accepted")
            self.check(not (self.output/"seed_137").exists() and not (self.output/"seed_314").exists(),"Unauthorized extra training output")
        else:
            comparisons={}
            for reference in ("control","natural_reference"):
                values=[results[str(seed)]["comparisons"][reference] for seed in seeds]
                checks={
                    "every_seed_sensitivity_and_source_limits":all(x["gates"]["scoring_sensitivity_at_least_95_percent"] and x["gates"]["all_source_regression_limits_pass"] for x in values),
                    "every_seed_no_extra_misses_and_higher_accuracies":all(x["gates"]["no_additional_total_false_negatives"] and x["gates"]["overall_accuracy_strictly_higher"] and x["gates"]["balanced_accuracy_strictly_higher"] for x in values),
                    "mean_paired_false_positive_reduction_at_least_20_percent":float(np.mean([x["false_positive_reduction_fraction"] for x in values]))>=.20-1e-12,
                    "every_seed_bootstrap_specificity_lower_bound_positive":all(read(self.output/f"seed_{seed}"/"report.json")["bootstrap"]["comparisons"][reference]["specificity_change"]["lower_95"]>0 for seed in seeds)}
                comparisons[reference]={"checks":checks,"passed":all(checks.values()),
                    "mean_paired_false_positive_reduction":float(np.mean([x["false_positive_reduction_fraction"] for x in values]))}
            self.compare(comparisons,completion["decision"]["comparisons"],"Independent repeat decision logic")
            self.check(completion["decision"]["robust_development_success"]==all(x["passed"] for x in comparisons.values()),"Repeat acceptance changed")
        self.check(completion["independent_confirmation"] is False and completion["automatic_promotion"] is False,"Unsupported confirmation or promotion claim")
        return {"audit":audit,"completed_seeds":seeds,"seeds":results,"repeats_authorized_by_recomputed_primary_gates":authorized}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args()
    verifier=Verifier(args.output)
    if not (verifier.output/"study_complete.json").exists():
        raise SystemExit("Study incomplete; no final verification written.")
    result={}
    try:
        result=verifier.run()
    except Exception as error:
        verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent saved-artifact recomputation; no original images, model inference, protected cohort scoring or threshold tuning.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha for p,sha in sorted(verifier.hashes.items())},
        "issues":verifier.issues,"limitations":["Bootstrap configuration and saved bounds checked; bootstrap intervals were not independently rerun.",
            "Saved optimizer counters and consumed schedules checked; gradients and image decoding were not replayed.",
            "Repeatedly inspected development cohorts remain development evidence; missing patient identifiers limit independence claims."]})
    destination=verifier.output/"final_verification.json"
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues: raise SystemExit(1)


if __name__=="__main__": main()
