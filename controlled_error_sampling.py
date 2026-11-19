"""Opt-in, bounded OOF-negative sampling; the completed SIIM sampler is unchanged."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import controlled_sampling as _base
from controlled_sampling import (canonical_frame, derive_base_source_weights, digest,
    expected_probabilities, initial_model_fingerprint, make_policy, remaining_draws,
    stage_budget_evidence, with_added_source)

WEIGHT_COLUMNS = ("source", "lesion_id", "split_group_id", "target", "weight")
BENIGN_DIAGNOSES = frozenset(("NV", "BKL", "DF", "VASC"))
KIND = "source_class_capped_oof_negative_v2"


def validate_weights(frame, weights, allowed_diagnoses=("NV", "BKL")):
    """Require complete lesion-level fitting identity and bounded eligible weights."""
    canonical = canonical_frame(frame)
    allowed = tuple(sorted(set(allowed_diagnoses)))
    if not allowed or not set(allowed) <= BENIGN_DIAGNOSES:
        raise ValueError("Only predeclared supported benign diagnoses can receive extra exposure.")
    if not set(WEIGHT_COLUMNS) <= set(weights) or weights.empty:
        raise ValueError("Hard-negative weights need every fitting lesion identity and weight.")
    saved = weights[list(WEIGHT_COLUMNS)].copy()
    if saved.isna().any().any() or saved.duplicated(["source", "lesion_id"]).any():
        raise ValueError("Missing or duplicate hard-negative lesion identities.")
    for name in ("source", "lesion_id", "split_group_id"):
        saved[name] = saved[name].astype(str)
        if saved[name].str.strip().eq("").any():
            raise ValueError("Blank hard-negative identity.")
    for name in ("target", "weight"):
        value = pd.to_numeric(saved[name], errors="raise")
        permitted = (0, 1) if name == "target" else (1, 2)
        if not value.isin(permitted).all():
            raise ValueError("Targets must be binary and hard-negative weights must be 1 or 2.")
        saved[name] = value.astype("int64")
    lesions = canonical.drop_duplicates(["source", "lesion_id"])
    columns = ["source", "lesion_id", "split_group_id", "target"]
    joined = lesions[columns + ["diagnosis", "diagnosis_label_available"]].merge(
        saved, on=columns, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all() or len(joined) != len(lesions):
        raise ValueError("Weights must exactly match fitting lesion labels and split groups.")
    selected = joined.weight.eq(2)
    eligible = joined.target.eq(0) & joined.diagnosis_label_available.eq(1) & joined.diagnosis.isin(allowed)
    if (selected & ~eligible).any():
        raise ValueError("Positive, unavailable-diagnosis or ineligible lesions cannot be boosted.")
    for source, part in joined.groupby("source"):
        maximum = int(np.floor(.20 * int(part.target.eq(0).sum())))
        if int(part.weight.eq(2).sum()) > maximum:
            raise ValueError(f"More than 20% of source {source} negative lesions were boosted.")
    return saved.sort_values(["source", "lesion_id"]).reset_index(drop=True), allowed


def weighted_probabilities(frame, source_weights, weights):
    """Multiply base lesion weight, then normalize only within negative sources.

    The base gives equal patient mass, then equal lesion and photo mass. Weighting
    by at most two bounds both expected patient and lesion probability increases
    by two, including missing-patient lesion fallbacks. It does not equalize the
    new patient mass, which would nullify mining for single-lesion patients.
    """
    original = expected_probabilities(frame, source_weights)
    by_lesion = weights.set_index(["source", "lesion_id"]).weight
    weight = by_lesion.reindex(pd.MultiIndex.from_frame(frame[["source", "lesion_id"]])).to_numpy(float)
    if not np.isfinite(weight).all():
        raise ValueError("Missing aligned lesion weights.")
    probabilities = original.copy()
    for source, group in frame.loc[frame.target.eq(0)].groupby("source"):
        rows = group.index.to_numpy()
        weighted = original[rows] * weight[rows]
        probabilities[rows] = weighted * (original[rows].sum() / weighted.sum())
    if not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("Weighted probabilities do not sum to one.")
    ratio = probabilities / original
    if not np.isfinite(ratio).all() or (ratio < .5 - 1e-12).any() or (ratio > 2 + 1e-12).any():
        raise ValueError("Capped negative exposure bounds were violated.")
    if not np.array_equal(probabilities[frame.target.eq(1)], original[frame.target.eq(1)]):
        raise ValueError("Melanoma exposure changed.")
    return probabilities


def make_error_policy(frame, source_weights, negative_weights, *, weights_sha256,
        seed=42, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=1000, batch_size=4,
        metadata_age_median, allowed_diagnoses=("NV", "BKL")):
    if not isinstance(weights_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", weights_sha256) is None:
        raise ValueError("The audited weights CSV must have a SHA256 binding.")
    weights, allowed = validate_weights(frame, negative_weights, allowed_diagnoses)
    # Constructing the original policy preserves every existing budget check.
    original = make_policy(frame, source_weights, seed=seed, head_epochs=head_epochs,
        fine_tune_epochs=fine_tune_epochs, steps_per_epoch=steps_per_epoch,
        batch_size=batch_size, metadata_age_median=metadata_age_median)
    canonical = canonical_frame(frame)
    probability = weighted_probabilities(canonical, source_weights, weights)
    policy = {key: value for key, value in original.items() if key != "content_sha256"}
    policy["version"], policy["kind"] = 2, KIND
    policy["negative_weights"] = {"csv_sha256": weights_sha256,
        "records": weights.to_dict("records"), "records_sha256": digest(weights.to_dict("records")),
        "allowed_diagnoses": list(allowed), "maximum_selected_fraction_per_source": .20,
        "minimum_weight": 1, "maximum_weight": 2}
    policy["images"] = canonical[["source", "image_id"]].assign(
        expected_probability=probability).to_dict("records")
    for stage, spec in policy["stages"].items():
        draws = _base.stage_draws(canonical, probability, source_weights, spec["seed"],
            spec["epochs"] * spec["steps_per_epoch"] * spec["batch_size"])
        spec["draw_indices"] = draws.tolist()
    policy["draw_rule"] = ("Exact unchanged class/source quotas; base patient/lesion/photo probabilities "
        "multiplied by audited lesion weights in [1,2] and renormalized within negative source only; "
        "all photos remain uniform within a lesion; unchanged melanoma draws and stage shuffle.")
    policy["content_sha256"] = digest(policy)
    return policy


def load_policy(path, frame):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("version") == 1:
        return _base.load_policy(path, frame)
    if policy.get("version") != 2 or policy.get("kind") != KIND or policy.get("positive_fraction") != .25:
        raise ValueError("Unsupported controlled error policy.")
    if policy.get("content_sha256") != digest({k: v for k, v in policy.items() if k != "content_sha256"}):
        raise ValueError("Controlled error policy content hash mismatch.")
    stages = policy["stages"]
    if set(stages) != {"head", "finetune"}:
        raise ValueError("Both controlled training stages are required.")
    head, fine = stages["head"], stages["finetune"]
    if any(head[key] != fine[key] for key in ("steps_per_epoch", "batch_size")):
        raise ValueError("Controlled stage budgets disagree.")
    weight_spec = policy["negative_weights"]
    if weight_spec.get("records_sha256") != digest(weight_spec["records"]):
        raise ValueError("Audited negative weight records changed.")
    expected = make_error_policy(frame, policy["source_probabilities_given_class"],
        pd.DataFrame(weight_spec["records"]), weights_sha256=weight_spec["csv_sha256"],
        allowed_diagnoses=weight_spec["allowed_diagnoses"], seed=head["seed"],
        head_epochs=head["epochs"], fine_tune_epochs=fine["epochs"],
        steps_per_epoch=head["steps_per_epoch"], batch_size=head["batch_size"],
        metadata_age_median=policy["metadata_age_median"])
    if policy != expected:
        raise ValueError("Policy metadata, audited weights, probabilities or schedules changed.")
    canonical = canonical_frame(frame)
    row_locations = pd.MultiIndex.from_frame(frame[["source", "image_id"]]).get_indexer(
        pd.MultiIndex.from_frame(canonical[["source", "image_id"]]))
    return policy, {stage: row_locations[np.asarray(spec["draw_indices"], dtype="int64")]
        for stage, spec in stages.items()}


def exposure_report(frame, policy, completed_epochs=None):
    report = _base.exposure_report(frame, policy, completed_epochs)
    if policy.get("version") == 2:
        canonical = canonical_frame(frame)
        original = expected_probabilities(canonical, policy["source_probabilities_given_class"])
        weighted = np.asarray([row["expected_probability"] for row in policy["images"]])
        rows = canonical.assign(base_probability=original, weighted_probability=weighted)
        bounds = {}
        for title, keys in (("patient", ["patient_unit"]), ("lesion", ["source", "lesion_id"])):
            masses = rows.groupby(keys)[["base_probability", "weighted_probability"]].sum()
            ratio = masses.weighted_probability / masses.base_probability
            bounds[title] = {"minimum_relative_probability": float(ratio.min()),
                "maximum_relative_probability": float(ratio.max())}
        report["negative_weighting"] = {"csv_sha256": policy["negative_weights"]["csv_sha256"],
            "boosted_lesions": sum(row["weight"] == 2 for row in policy["negative_weights"]["records"]),
            "expected_exposure_bounds": bounds,
            "note": "Expected contributions are bounded; realized draws are stochastic and separately recorded."}
    return report
