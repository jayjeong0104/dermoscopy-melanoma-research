"""Use a prefix-preserving budget policy and fixed original LR plateau patience."""
from __future__ import annotations

import json
from pathlib import Path
import sys


def configure_callbacks(callbacks, run_dir, stage, patience, reduce_lr_type):
    if stage not in {"head", "finetune"}:
        raise ValueError("Unsupported budget-extension training stage.")
    expected_early = {"head": {3}, "finetune": {5, 12}}[stage]
    if patience not in expected_early:
        raise ValueError("Unplanned early-stopping patience.")
    plateau = [callback for callback in callbacks if isinstance(callback, reduce_lr_type)]
    if len(plateau) != 1:
        raise ValueError("Exactly one LR plateau controller is required.")
    callback = plateau[0]
    callback.patience = 1 if stage == "head" else 2
    record = {"stage": stage, "monitor": callback.monitor, "mode": callback.mode,
        "plateau_patience": callback.patience, "plateau_factor": float(callback.factor),
        "minimum_learning_rate": float(callback.min_lr), "early_stopping_patience": patience,
        "budget_observer_unchanged": True}
    if record["monitor"] != "val_operating_score" or record["mode"] != "max" or record["plateau_factor"] != .4 or record["minimum_learning_rate"] != 1e-7:
        raise ValueError("Original LR policy differs from the preregistered recipe.")
    path = Path(run_dir) / "callback_policy.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "version": 1, "kind": "original_plateau_patience_with_bounded_training", "stages": {}}
    if stage in existing["stages"] and existing["stages"][stage] != record:
        raise ValueError("Saved callback policy changed on resume.")
    existing["stages"][stage] = record
    from foundation_common import save_json
    save_json(path, existing)
    return callbacks


def main():
    import controlled_sampling as original_sampler
    import budget_extension_sampling as sampler
    sys.modules["controlled_sampling"] = sampler
    original_callbacks = None
    try:
        import train_multitask as training
        original_callbacks = training.training_callbacks

        def callbacks(run_dir, stage, patience, *args, **kwargs):
            result = original_callbacks(run_dir, stage, patience, *args, **kwargs)
            return configure_callbacks(result, run_dir, stage, patience,
                training.tf.keras.callbacks.ReduceLROnPlateau)

        training.training_callbacks = callbacks
        training.main()
    finally:
        if original_callbacks is not None:
            training.training_callbacks = original_callbacks
        sys.modules["controlled_sampling"] = original_sampler


if __name__ == "__main__":
    main()
