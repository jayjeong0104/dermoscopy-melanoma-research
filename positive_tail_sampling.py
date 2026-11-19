"""Fixed positive-group exposure with exact original negative draw preservation."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import controlled_sampling as original

POLICY_VERSION = 4
POLICY_KIND = "positive_tail_group_v1"


def canonical_fitting_frame(frame):
    if "study_role" in frame and not frame.study_role.eq("fit").all():
        raise ValueError("Positive-tail sampling requires fitting rows only.")
    if "original_fold" in frame and not pd.to_numeric(frame.original_fold).isin([2, 3, 4]).all():
        raise ValueError("Positive-tail rows must belong to original training folds.")
    canonical = original.canonical_frame(frame)
    positives = canonical.loc[canonical.target.eq(1)]
    if (positives.groupby(["source", "split_group_id"]).patient_unit.nunique().ne(1).any()
            or positives.groupby(["source", "patient_unit"]).split_group_id.nunique().ne(1).any()):
        raise ValueError("Positive split groups and original patient units must be one-to-one.")
    return canonical


def canonical_group_weights(frame, positive_group_weights):
    values = pd.DataFrame(positive_group_weights).copy()
    if "group_weight" not in values and "weight" in values:
        values["group_weight"] = values["weight"]
    keys = ["source", "split_group_id"]
    if not set(keys + ["group_weight"]) <= set(values) or values.empty:
        raise ValueError("Positive group weights are missing identities or group_weight.")
    if values[keys].isna().any().any() or values.duplicated(keys).any():
        raise ValueError("Positive group weights have missing or duplicate identities.")
    values[keys] = values[keys].astype(str)
    weights = pd.to_numeric(values.group_weight, errors="raise")
    if not weights.isin([1, 2]).all():
        raise ValueError("Positive group weights must be exactly one or two.")
    if "weight" in values and not pd.to_numeric(values.weight).eq(weights).all():
        raise ValueError("Weight alias differs from group_weight.")
    values["group_weight"] = weights.astype(int)
    expected = frame.loc[frame.target.eq(1), keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    result = values[keys + ["group_weight"]].sort_values(keys).reset_index(drop=True)
    if not result[keys].equals(expected):
        raise ValueError("Weights must contain exactly every fitting positive group, no negative-only groups.")
    for _, group in result.groupby("source"):
        if int(group.group_weight.eq(2).sum()) > int(np.floor(.20*len(group))):
            raise ValueError("At most twenty percent of positive groups per source may receive weight two.")
    return result


def expected_probabilities(frame, source_weights, positive_group_weights=None):
    if positive_group_weights is None:
        return original.expected_probabilities(frame, source_weights)
    canonical = canonical_fitting_frame(frame)
    if source_weights != original.derive_base_source_weights(canonical):
        raise ValueError("Positive-tail study must retain original control source weights.")
    groups = canonical_group_weights(canonical, positive_group_weights)
    probabilities = original.expected_probabilities(canonical, source_weights)
    for source, group in canonical.loc[canonical.target.eq(1)].groupby("source", sort=True):
        weights = groups.loc[groups.source.eq(source)].set_index("split_group_id").group_weight
        ratio = group.split_group_id.map(weights).to_numpy(dtype=float) * len(weights) / float(weights.sum())
        if np.any(ratio > 2 + 1e-12):
            raise ValueError("Positive group expected exposure exceeds the twofold cap.")
        probabilities[group.index] *= ratio
    if not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError("Positive-tail probabilities do not sum to one.")
    return probabilities


def make_policy(frame, source_weights, *, seed=42, head_epochs=2, fine_tune_epochs=4,
                steps_per_epoch=1000, batch_size=4, metadata_age_median, positive_group_weights=None):
    kwargs = dict(seed=seed, head_epochs=head_epochs, fine_tune_epochs=fine_tune_epochs,
        steps_per_epoch=steps_per_epoch, batch_size=batch_size, metadata_age_median=metadata_age_median)
    if positive_group_weights is None:
        return original.make_policy(frame, source_weights, **kwargs)
    if (head_epochs, fine_tune_epochs, steps_per_epoch, batch_size) != (2, 4, 1000, 4):
        raise ValueError("Positive-tail study has one fixed 2+4, 1000-step, batch-four budget.")
    canonical = canonical_fitting_frame(frame)
    groups = canonical_group_weights(canonical, positive_group_weights)
    probabilities = expected_probabilities(canonical, source_weights, groups)
    base = original.make_policy(canonical, source_weights, **kwargs)
    policy = copy.deepcopy(base)
    policy.pop("content_sha256")
    policy.update(version=POLICY_VERSION, kind=POLICY_KIND,
        positive_group_weights=groups.to_dict("records"),
        positive_group_weights_sha256=original.digest(groups.to_dict("records")),
        base_policy_content_sha256=base["content_sha256"], draw_coupling="common_random_numbers_original_v1",
        draw_rule="Reuse original v1 random-number streams and exact source/class quotas with weighted positive-group, uniform lesion, uniform photo probabilities. Assert all negative indices and every source/class position are unchanged.")
    policy["images"] = canonical[["source", "image_id"]].assign(expected_probability=probabilities).to_dict("records")
    targets, sources = canonical.target.to_numpy(), canonical.source.to_numpy()
    for stage, spec in policy["stages"].items():
        old = np.asarray(base["stages"][stage]["draw_indices"], dtype="int64")
        draws = original.stage_draws(canonical, probabilities, source_weights, spec["seed"], len(old))
        negative_positions = np.flatnonzero(targets[old] == 0)
        spec.update(draw_indices=draws.tolist(),
            original_negative_indices_sha256=original.digest(old[negative_positions].tolist()),
            original_negative_positions_sha256=original.digest(negative_positions.tolist()))
        if (not np.array_equal(draws[negative_positions], old[negative_positions])
                or not np.array_equal(targets[draws], targets[old])
                or not np.array_equal(sources[draws], sources[old])):
            raise AssertionError("Positive replacement changed protected original draws or positions.")
    policy["content_sha256"] = original.digest(policy)
    return policy


def load_policy(path, frame):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("version") == 1:
        return original.load_policy(path, frame)
    if (policy.get("version") != POLICY_VERSION or policy.get("kind") != POLICY_KIND
            or policy.get("content_sha256") != original.digest({k: v for k, v in policy.items() if k != "content_sha256"})):
        raise ValueError("Unsupported or modified positive-tail policy.")
    head, fine = policy["stages"]["head"], policy["stages"]["finetune"]
    expected = make_policy(frame, policy["source_probabilities_given_class"], seed=head["seed"],
        head_epochs=head["epochs"], fine_tune_epochs=fine["epochs"], steps_per_epoch=head["steps_per_epoch"],
        batch_size=head["batch_size"], metadata_age_median=policy["metadata_age_median"],
        positive_group_weights=policy["positive_group_weights"])
    if policy != expected:
        raise ValueError("Positive-tail persisted policy differs from deterministic recomputation.")
    canonical = canonical_fitting_frame(frame)
    locations = pd.MultiIndex.from_frame(frame[["source", "image_id"]]).get_indexer(
        pd.MultiIndex.from_frame(canonical[["source", "image_id"]]))
    return policy, {stage: locations[np.asarray(spec["draw_indices"], dtype="int64")]
                    for stage, spec in policy["stages"].items()}


def __getattr__(name):
    return getattr(original, name)
