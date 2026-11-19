"""Candidate adapter: retain the complete model and set auxiliary CE weight to zero.

Only parsing/validation are adapted. The original model builder, sampler, compiler,
optimizer, preprocessing, callbacks and random calls are used without replacement.
This module does not authorize a study; its caller must bind the audit and plan.
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
from pathlib import Path


TREATMENT = "zero_auxiliary_loss_v1"
RECIPE_FIELDS = ("auxiliary_treatment", "auxiliary_training_wrapper_sha256")
FIXED_RECIPE = {
    "backbone": "efficientnetv2b1", "image_size": 300, "batch_size": 4,
    "steps_per_epoch": 1000, "head_epochs": 2, "fine_tune_epochs": 4,
    "fine_tune_layers": 100, "learning_rate": .0003, "fine_tune_learning_rate": .00001,
    "weight_decay": .00001, "dropout_rate": .35, "head_normalization": "layernorm",
    "training_metadata_policy": "unknown", "metadata_modality_dropout": 0.,
    "risk_features": "image_only", "risk_loss": "bce", "focal_gamma": 1.5,
    "binary_target": "melanoma", "label_smoothing": 0., "diagnosis_loss_weight": 0.,
    "sampling_alpha": .5, "positive_sampling_fraction": .25,
    "sampling_unit": "image", "sampling_mass_unit": "image", "hard_negative_weights": None,
    "checkpoint_metric": "lesion_operating", "skip_keras_validation": True,
    "selection_score": "direct", "freeze_batch_norm": False,
    "archive_epoch_checkpoints": False, "tta_scheme": "d4_v2", "require_gpu": True,
    "test_fold": 0, "validation_fold": 5, "sample_fraction": 1.,
    "minimum_operating_recall": .95, "tta_transforms": 1,
    "data_workers": 2, "prefetch_batches": 1, "gradient_accumulation_steps": 4,
    "finalization_mode": "none", "evaluation_batch_size": 2, "mixed_precision": "auto",
    "weights": "imagenet", "warm_start_model": None, "reset_risk_head": False,
    "val_size": .15, "test_size": .15,
}


def recipe_config():
    return {"auxiliary_treatment": TREATMENT,
        "auxiliary_training_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def require_recipe(saved):
    if saved.get("diagnosis_loss_weight") != 0. or any(
            saved.get(key) != value for key, value in recipe_config().items()):
        raise ValueError("Zero-auxiliary resume recipe differs from the bound adapter.")


def require_fixed_args(args):
    differences = {key: getattr(args, key, "<missing>") for key, value in FIXED_RECIPE.items()
        if not hasattr(args, key) or getattr(args, key) != value}
    if differences or args.seed not in (42, 137, 314):
        raise ValueError("Zero-auxiliary adapter requires the fixed clean recipe: " + str(differences))
    if args.sampling_policy_file is None or args.fold_assignments is None:
        raise ValueError("Zero-auxiliary adapter requires the fixed V1 sampling policy and folds.")
    policy = json.loads(Path(args.sampling_policy_file).read_text(encoding="utf-8"))
    if (policy.get("version") != 1 or policy.get("kind") != "source_class_patient_lesion_photo"
            or policy.get("positive_fraction") != .25):
        raise ValueError("Zero-auxiliary adapter requires the unchanged V1 sampling policy.")


def candidate_args(original_parse):
    args = original_parse()
    require_fixed_args(args)
    if args.resume_run_dir is not None:
        require_recipe(json.loads((Path(args.resume_run_dir) / "run_config.json").read_text(encoding="utf-8")))
    for key, value in recipe_config().items():
        setattr(args, key, value)
    return args


def validate_candidate(args, original_validate):
    require_fixed_args(args)
    require_recipe(vars(args))
    # Preserve every existing validator except its >0 auxiliary-weight restriction.
    # The actual args are never altered: run configuration and compile_model see 0.
    check = copy(args)
    check.diagnosis_loss_weight = .25
    original_validate(check)


def main():
    import train_multitask as training
    original_parse, original_validate = training.parse_args, training.validate_args
    training.parse_args = lambda: candidate_args(original_parse)
    training.validate_args = lambda args: validate_candidate(args, original_validate)
    try:
        training.main()
    finally:
        training.parse_args, training.validate_args = original_parse, original_validate


if __name__ == "__main__":
    main()
