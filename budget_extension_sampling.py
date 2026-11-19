"""Fixed v3 control-budget extension with an exact original v1 schedule prefix.

This adapter changes neither source weights nor conditional sampling. It keeps
the original two head epochs and first four fine-tuning epochs, then appends
eight fine-tuning epochs. Original controlled-sampling APIs remain delegated.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import controlled_sampling as original


POLICY_VERSION = 3
POLICY_KIND = "control_budget_extension"
APPEND_SEED_OFFSET = 1_000_003
HEAD_EPOCHS = 2
BASE_FINE_EPOCHS = 4
EXTENDED_FINE_EPOCHS = 12
STEPS_PER_EPOCH = 1000
BATCH_SIZE = 4
BASE_FINE_DRAWS = BASE_FINE_EPOCHS * STEPS_PER_EPOCH * BATCH_SIZE
APPENDED_DRAWS = (EXTENDED_FINE_EPOCHS - BASE_FINE_EPOCHS) * STEPS_PER_EPOCH * BATCH_SIZE


def _fitting_guard(frame: pd.DataFrame) -> None:
    """Keep role metadata optional for trainer compatibility, strict when present."""
    if "study_role" in frame and not frame.study_role.eq("fit").all():
        raise ValueError("Budget extension may use only original fitting rows.")
    if "original_fold" in frame:
        folds = pd.to_numeric(frame.original_fold, errors="raise")
        if not folds.isin([2, 3, 4]).all():
            raise ValueError("Budget extension may use only original training folds 2, 3, 4.")
        if "split_group_id" in frame and frame.groupby("split_group_id").original_fold.nunique().gt(1).any():
            raise ValueError("A fitting group crosses original folds.")


def make_extended_policy(frame: pd.DataFrame, source_weights: dict, *, seed: int = 42,
                         metadata_age_median: float) -> dict:
    """Build the sole authorized 2+12 policy from the original control 2+4 policy."""
    _fitting_guard(frame)
    canonical = original.canonical_frame(frame)
    expected_weights = original.derive_base_source_weights(canonical)
    if source_weights != expected_weights:
        raise ValueError("Budget extension requires the original patient-unit control source weights.")
    base = original.make_policy(canonical, expected_weights, seed=seed, head_epochs=HEAD_EPOCHS,
        fine_tune_epochs=BASE_FINE_EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, batch_size=BATCH_SIZE,
        metadata_age_median=metadata_age_median)
    probability = original.expected_probabilities(canonical, expected_weights)
    append_seed = base["stages"]["finetune"]["seed"] + APPEND_SEED_OFFSET
    appended = original.stage_draws(canonical, probability, expected_weights, append_seed, APPENDED_DRAWS).tolist()
    prefix = base["stages"]["finetune"]["draw_indices"]
    if len(prefix) != BASE_FINE_DRAWS or len(appended) != APPENDED_DRAWS:
        raise AssertionError("Fixed extension draw budget differs.")
    policy = copy.deepcopy(base)
    policy.pop("content_sha256")
    policy["version"] = POLICY_VERSION
    policy["kind"] = POLICY_KIND
    policy["stages"]["finetune"]["epochs"] = EXTENDED_FINE_EPOCHS
    policy["stages"]["finetune"]["draw_indices"] = prefix + appended
    policy.update({"original_policy_content_sha256": base["content_sha256"],
        "original_finetune_draws": BASE_FINE_DRAWS,
        "base_finetune_prefix_sha256": original.digest(prefix),
        "appended_seed": append_seed, "appended_draws": APPENDED_DRAWS,
        "appended_draw_indices_sha256": original.digest(appended),
        "extension_rule": "Original v1 control two-head/four-fine schedule is preserved exactly. Append 32000 fine draws using original fine seed plus 1000003. Source/class quotas are rounded independently for the original prefix and appended block, not rerounded over 48000 fine draws."})
    policy["content_sha256"] = original.digest(policy)
    return policy


def make_budget_policy(frame: pd.DataFrame, source_weights: dict, *, seed: int = 42,
                       head_epochs: int = HEAD_EPOCHS, fine_tune_epochs: int = EXTENDED_FINE_EPOCHS,
                       steps_per_epoch: int = STEPS_PER_EPOCH, batch_size: int = BATCH_SIZE,
                       metadata_age_median: float) -> dict:
    """Trainer-compatible signature that refuses all alternate budget searches."""
    values = (head_epochs, fine_tune_epochs, steps_per_epoch, batch_size)
    fixed = (HEAD_EPOCHS, EXTENDED_FINE_EPOCHS, STEPS_PER_EPOCH, BATCH_SIZE)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values) or values != fixed:
        raise ValueError("Only the fixed two-head/twelve-fine, 1000-step, batch-four extension is supported.")
    return make_extended_policy(frame, source_weights, seed=seed, metadata_age_median=metadata_age_median)


make_policy = make_budget_policy


def load_policy(path: Path, frame: pd.DataFrame) -> tuple[dict, dict[str, np.ndarray]]:
    """Load original v1 unchanged, or fully reconstruct and verify the v3 extension."""
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("version") == 1:
        return original.load_policy(path, frame)
    if policy.get("version") != POLICY_VERSION or policy.get("kind") != POLICY_KIND:
        raise ValueError("Unsupported budget-extension sampling policy.")
    if policy.get("content_sha256") != original.digest({key: value for key, value in policy.items() if key != "content_sha256"}):
        raise ValueError("Budget-extension policy content hash mismatch.")
    try:
        expected = make_extended_policy(frame, policy["source_probabilities_given_class"],
            seed=policy["stages"]["head"]["seed"], metadata_age_median=policy["metadata_age_median"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Budget-extension identity, control weights or fixed budget is invalid.") from error
    if policy != expected:
        raise ValueError("Budget-extension metadata, prefix, append seed, provenance or schedule differs from recomputation.")
    canonical = original.canonical_frame(frame)
    locations = pd.MultiIndex.from_frame(frame[["source", "image_id"]]).get_indexer(
        pd.MultiIndex.from_frame(canonical[["source", "image_id"]]))
    if (locations < 0).any():
        raise ValueError("Budget-extension policy does not cover the fitting image identities.")
    return policy, {stage: locations[np.asarray(spec["draw_indices"], dtype="int64")]
                    for stage, spec in policy["stages"].items()}


def __getattr__(name):
    """Preserve existing sampling, budget counters, exposure and fingerprint APIs."""
    return getattr(original, name)


def __dir__():
    return sorted(set(globals()) | set(dir(original)))
