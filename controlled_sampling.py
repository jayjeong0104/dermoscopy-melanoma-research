"""Bounded source/class/patient/lesion schedules for the controlled SIIM pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIAGNOSES = {"AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"}
METADATA_COLUMNS = ("source", "image_id", "sha256", "image_path", "lesion_id", "split_group_id",
                    "patient_id", "target", "diagnosis", "diagnosis_label_available", "width", "height")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(METADATA_COLUMNS) - set(frame)
    if missing or frame.empty:
        raise ValueError(f"Sampling metadata missing or empty: {sorted(missing)}")
    result = frame[list(METADATA_COLUMNS)].copy()
    for column in METADATA_COLUMNS:
        if column == "patient_id":
            result[column] = result[column].map(lambda x: None if pd.isna(x) or str(x).strip().lower()
                in {"", "nan", "none", "null", "unknown"} else str(x).strip())
            result[column] = result[column].astype(object).where(result[column].notna(), None)
        elif column in {"target", "diagnosis_label_available", "width", "height"}:
            values = pd.to_numeric(result[column], errors="raise")
            if not np.isfinite(values).all() or (values != values.astype("int64")).any():
                raise ValueError(f"Invalid integer sampling metadata: {column}")
            result[column] = values.astype("int64")
        else:
            if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
                raise ValueError(f"Missing sampling identity: {column}")
            result[column] = result[column].astype(str)
    if result.duplicated(["source", "image_id"]).any():
        raise ValueError("Duplicate sampling image identity.")
    if not result.target.isin([0, 1]).all() or not result.diagnosis_label_available.isin([0, 1]).all():
        raise ValueError("Binary targets and diagnosis masks must be 0 or 1.")
    known = result.diagnosis_label_available.eq(1)
    if (not result.loc[known, "diagnosis"].isin(DIAGNOSES).all()
            or not result.loc[~known, "diagnosis"].eq("UNKNOWN").all()
            or not result.target.eq(result.diagnosis.eq("MEL").astype(int)).all()):
        raise ValueError("Explicit melanoma targets or UNKNOWN diagnosis supervision are inconsistent.")
    if result[["width", "height"]].le(0).any().any():
        raise ValueError("Image dimensions must be positive.")
    result = result.sort_values(["source", "image_id"]).reset_index(drop=True)
    result["patient_unit"] = [json.dumps([s, "patient", p] if not pd.isna(p) else [s, "lesion", l])
        for s, p, l in zip(result.source, result.patient_id, result.lesion_id)]
    if result.groupby(["source", "lesion_id"])[["target", "diagnosis", "diagnosis_label_available",
            "split_group_id", "patient_unit"]].nunique(dropna=False).ne(1).any().any():
        raise ValueError("A lesion crosses labels, patients or split groups.")
    if result.groupby("patient_unit").split_group_id.nunique().ne(1).any():
        raise ValueError("A known patient crosses split groups.")
    return result


def derive_base_source_weights(base_fit: pd.DataFrame) -> dict:
    """Freeze source masses using fitting-only patient units (lesion fallback)."""
    frame = canonical_frame(base_fit)
    result = {}
    for target in (0, 1):
        counts = frame.loc[frame.target.eq(target)].groupby("source").patient_unit.nunique()
        if counts.empty:
            raise ValueError("Both fitting classes are required.")
        result[str(target)] = {str(s): float(n / counts.sum()) for s, n in counts.items()}
    return result


def with_added_source(base_weights: dict, source: str = "SIIM_ISIC_2020", fraction: float = .25) -> dict:
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Added source fraction must be between zero and one.")
    if any(source in weights for weights in base_weights.values()):
        raise ValueError("The added source is already present in base weights.")
    return {label: {**{name: float(weight * (1. - fraction)) for name, weight in weights.items()},
                    source: float(fraction)} for label, weights in base_weights.items()}


def expected_probabilities(frame: pd.DataFrame, source_weights: dict) -> np.ndarray:
    """Return canonical-row probabilities, uniform patient then lesion then photo."""
    if set(source_weights) != {"0", "1"}:
        raise ValueError("Source weights must specify both binary classes.")
    probabilities = np.zeros(len(frame), dtype="float64")
    for target, class_mass in ((0, .75), (1, .25)):
        sub = frame.loc[frame.target.eq(target)]
        weights = source_weights[str(target)]
        if set(weights) != set(sub.source) or not weights:
            raise ValueError("Source/class weights do not match fitting strata.")
        values = np.asarray(list(weights.values()), dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any() or not np.isclose(values.sum(), 1., atol=1e-12, rtol=0):
            raise ValueError("Source/class probabilities must be positive and sum to one.")
        for source, group in sub.groupby("source", sort=True):
            patients = group.patient_unit.nunique()
            lesions = group.groupby("patient_unit").lesion_id.transform("nunique").to_numpy()
            photos = group.groupby(["patient_unit", "lesion_id"]).image_id.transform("size").to_numpy()
            probabilities[group.index] = class_mass * weights[source] / patients / lesions / photos
    if not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("Image sampling probabilities do not sum to one.")
    return probabilities


def _quotas(weights: np.ndarray, total: int) -> np.ndarray:
    real = np.asarray(weights, dtype=float) * total
    counts = np.floor(real).astype("int64")
    # Stable tie handling gives reproducible source allocations.
    order = np.argsort(-(real - counts), kind="stable")
    counts[order[:total - int(counts.sum())]] += 1
    return counts


def stage_draws(frame: pd.DataFrame, probabilities: np.ndarray, source_weights: dict,
                seed: int, draw_count: int) -> np.ndarray:
    if draw_count < 1 or draw_count % 4:
        raise ValueError("A bounded stage must have positive draws divisible by four for exactly 25% MEL.")
    rng = np.random.default_rng(seed)
    pieces = []
    for target, count in ((0, 3 * draw_count // 4), (1, draw_count // 4)):
        weights = source_weights[str(target)]
        sources = sorted(weights)
        quotas = _quotas(np.asarray([weights[s] for s in sources]), count)
        for source, quota in zip(sources, quotas):
            rows = frame.index[frame.target.eq(target) & frame.source.eq(source)].to_numpy()
            conditional = probabilities[rows] / probabilities[rows].sum()
            pieces.append(rng.choice(rows, size=int(quota), replace=True, p=conditional))
    draws = np.concatenate(pieces).astype("int64")
    rng.shuffle(draws)
    return draws


def make_policy(frame: pd.DataFrame, source_weights: dict, *, seed: int = 42,
                head_epochs: int = 2, fine_tune_epochs: int = 4, steps_per_epoch: int = 1000,
                batch_size: int = 4, metadata_age_median: float) -> dict:
    canonical = canonical_frame(frame)
    probabilities = expected_probabilities(canonical, source_weights)
    if not np.isfinite(metadata_age_median) or not 0 <= metadata_age_median <= 100:
        raise ValueError("Shared unknown-metadata age median must be within [0,100].")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1
           for x in (seed, head_epochs, fine_tune_epochs, steps_per_epoch, batch_size)):
        raise ValueError("Seed and bounded stage budgets must be positive integers.")
    stages = {}
    for stage, epochs, stage_seed in (("head", head_epochs, seed), ("finetune", fine_tune_epochs, seed + 1000003)):
        draws = stage_draws(canonical, probabilities, source_weights, stage_seed, epochs * steps_per_epoch * batch_size)
        stages[stage] = {"epochs": epochs, "steps_per_epoch": steps_per_epoch, "batch_size": batch_size,
                         "seed": stage_seed, "draw_indices": draws.tolist()}
    images = canonical[["source", "image_id"]].assign(expected_probability=probabilities).to_dict("records")
    policy = {"version": 1, "kind": "source_class_patient_lesion_photo", "positive_fraction": .25,
        "metadata_sha256": digest(canonical[list(METADATA_COLUMNS)].to_dict("records")),
        "metadata_age_median": float(metadata_age_median), "source_probabilities_given_class": source_weights,
        "images": images, "stages": stages,
        "draw_rule": "Exact class quota; largest-remainder source quotas within class; independent patient/lesion/photo weighted draws then stage shuffle."}
    policy["content_sha256"] = digest(policy)
    return policy


def load_policy(path: Path, frame: pd.DataFrame) -> tuple[dict, dict[str, np.ndarray]]:
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("content_sha256") != digest({k: v for k, v in policy.items() if k != "content_sha256"}):
        raise ValueError("Sampling policy content hash mismatch.")
    if policy.get("version") != 1 or policy.get("kind") != "source_class_patient_lesion_photo" or policy.get("positive_fraction") != .25:
        raise ValueError("Unsupported controlled sampling policy.")
    stages = policy["stages"]
    if set(stages) != {"head", "finetune"}:
        raise ValueError("Both controlled training stages must be specified.")
    head, fine = stages["head"], stages["finetune"]
    if any(head[key] != fine[key] for key in ("steps_per_epoch", "batch_size")):
        raise ValueError("Controlled stages disagree on their batch budget.")
    expected = make_policy(frame, policy["source_probabilities_given_class"], seed=head["seed"],
        head_epochs=head["epochs"], fine_tune_epochs=fine["epochs"], steps_per_epoch=head["steps_per_epoch"],
        batch_size=head["batch_size"], metadata_age_median=policy["metadata_age_median"])
    if policy != expected:
        raise ValueError("Sampling policy metadata, probabilities or persisted draws do not match fitting data.")
    canonical = canonical_frame(frame)
    row_locations = pd.MultiIndex.from_frame(frame[["source", "image_id"]]).get_indexer(
        pd.MultiIndex.from_frame(canonical[["source", "image_id"]]))
    return policy, {stage: row_locations[np.asarray(spec["draw_indices"], dtype="int64")]
                    for stage, spec in stages.items()}


def remaining_draws(policy: dict, aligned_draws: dict[str, np.ndarray], stage: str, completed_epochs: int) -> np.ndarray:
    spec = policy["stages"][stage]
    if not isinstance(completed_epochs, (int, np.integer)) or not 0 <= completed_epochs <= spec["epochs"]:
        raise ValueError("Invalid sampling resume epoch.")
    offset = completed_epochs * spec["steps_per_epoch"] * spec["batch_size"]
    return aligned_draws[stage][offset:]


def initial_model_fingerprint(model) -> dict:
    """Hash model variables only, before optimizer creation or any training update."""
    hasher = hashlib.sha256()
    variables = []
    for variable in model.variables:
        values = np.ascontiguousarray(variable.numpy())
        spec = {"name": str(getattr(variable, "path", variable.name)),
                "shape": list(values.shape), "dtype": str(values.dtype)}
        header = json.dumps(spec, sort_keys=True).encode()
        hasher.update(len(header).to_bytes(8, "little"))
        hasher.update(header)
        hasher.update(values.tobytes())
        variables.append(spec)
    return {"sha256": hasher.hexdigest(), "variables": variables,
            "scope": "Initial model variable names, shapes, dtypes and bytes, including layer random-generator state; optimizer state excluded."}


def stage_budget_evidence(policy: dict, stage: str, consumed_microbatches: int,
                          optimizer_updates: int, accumulation_steps: int) -> dict:
    spec = policy["stages"][stage]
    microbatches = spec["epochs"] * spec["steps_per_epoch"]
    if accumulation_steps < 1 or spec["steps_per_epoch"] % accumulation_steps:
        raise ValueError("Controlled stage has a partial gradient-accumulation epoch.")
    if consumed_microbatches != microbatches:
        raise ValueError(f"Controlled {stage} batch budget incomplete: {consumed_microbatches}, expected {microbatches}.")
    expected = microbatches // accumulation_steps
    if not 0 <= optimizer_updates <= expected:
        raise ValueError("Invalid applied optimizer-update count.")
    return {"stage": stage, "epochs": spec["epochs"], "microbatches": microbatches,
        "optimizer_updates": optimizer_updates, "nominal_optimizer_updates": expected,
        "optimizer_update_shortfall": expected - optimizer_updates,
        "image_draws": microbatches * spec["batch_size"], "policy_content_sha256": policy["content_sha256"],
        "note": "Budget counts consumed batches; dynamic loss scaling can skip optimizer applications. Updates captured before restoring the selected checkpoint."}


def exposure_report(frame: pd.DataFrame, policy: dict, completed_epochs: dict[str, int] | None = None) -> dict:
    canonical = canonical_frame(frame)
    probability = np.asarray([row["expected_probability"] for row in policy["images"]])
    counts = np.zeros(len(canonical), dtype="int64")
    for stage, spec in policy["stages"].items():
        epochs = spec["epochs"] if completed_epochs is None else completed_epochs.get(stage, 0)
        if not 0 <= epochs <= spec["epochs"]:
            raise ValueError("Invalid completed sampling epochs.")
        used = spec["draw_indices"][:epochs * spec["steps_per_epoch"] * spec["batch_size"]]
        counts += np.bincount(used, minlength=len(canonical))
    working = canonical.assign(expected_probability=probability, draws=counts)
    total = int(counts.sum())
    def table(columns):
        rows = working.groupby(columns, dropna=False).agg(images=("image_id", "size"),
            expected_probability=("expected_probability", "sum"), draws=("draws", "sum")).reset_index()
        rows["observed_fraction"] = rows.draws / total if total else 0.
        return rows.to_dict("records")
    def independence(key):
        grouped = working.groupby(key).agg(expected=("expected_probability", "sum"), draws=("draws", "sum"))
        return {"units": len(grouped), "visited": int(grouped.draws.gt(0).sum()),
            "effective_units_expected": float(1. / np.square(grouped.expected).sum()),
            "maximum_unit_probability": float(grouped.expected.max()),
            "minimum_unit_probability": float(grouped.expected.min()), "maximum_unit_draws": int(grouped.draws.max())}
    return {"status": "planned_schedule" if completed_epochs is None else "consumed_completed_epochs",
        "draws": total, "class_source": table(["target", "source"]),
        "diagnosis_supervision": table(["source", "target", "diagnosis_label_available"]),
        "resolution_class": table(["source", "width", "height", "target"]),
        "patient_units": independence("patient_unit"), "lesion_units": independence(["source", "lesion_id"]),
        "missing_patient_images": int(canonical.patient_id.isna().sum()),
        "limitation": "Missing patients use lesion IDs; neither patient aliases across sources nor biological lesion identity is established. Source quotas do not remove within-source resolution/label associations."}
