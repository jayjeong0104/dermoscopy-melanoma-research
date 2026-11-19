"""Candidate-only adapter: original trainer with one fixed image preprocessing change."""
from __future__ import annotations

import json

import bcn_border_preprocessing as border


def candidate_args(original_parse):
    args = original_parse()
    recipe = border.recipe_config()
    # This adapter is intentionally limited to the bounded, nonfinalizing study.
    if (args.binary_target != "melanoma" or args.image_size != 300
            or args.finalization_mode != "none" or args.sampling_policy_file is None
            or args.warm_start_model is not None or args.training_metadata_policy != "unknown"):
        raise ValueError("Border adapter requires the fixed clean controlled melanoma study recipe.")
    if args.resume_run_dir is not None:
        saved = json.loads((args.resume_run_dir / "run_config.json").read_text(encoding="utf-8"))
        border.require_recipe(saved)
    for key, value in recipe.items():
        setattr(args, key, value)
    return args


def main():
    import train_multitask as training
    original_parse = training.parse_args
    original_resize = border.install(training)
    training.parse_args = lambda: candidate_args(original_parse)
    try:
        training.main()
    finally:
        training.parse_args = original_parse
        training.resize_and_normalize_image = original_resize


if __name__ == "__main__":
    main()
