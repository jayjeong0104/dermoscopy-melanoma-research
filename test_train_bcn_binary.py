"""CPU checks that a zero auxiliary weight preserves topology and binary learning."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

import train_bcn_binary as adapter
import train_multitask as training


ROOT = Path(__file__).resolve().parent


def tiny_model():
    image = tf.keras.Input((3,), name="image")
    shared = tf.keras.layers.Dense(4, activation="tanh", name="shared")(image)
    binary = tf.keras.layers.Dense(1, activation="sigmoid", name="high_risk")(shared)
    diagnosis = tf.keras.layers.Dense(8, activation="softmax", name="diagnosis")(shared)
    return tf.keras.Model(image, {"high_risk": binary, "diagnosis": diagnosis}, name="tiny_two_head")


def compiled(weight):
    model = tiny_model()
    training.compile_model(model, learning_rate=.01, weight_decay=0., label_smoothing=0.,
        diagnosis_loss_weight=weight, risk_loss_name="bce", focal_gamma=1.5)
    return model


class ZeroAuxiliaryTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)
        self.policy = self.directory / "policy.json"
        self.policy.write_text(json.dumps({"version": 1, "kind": "source_class_patient_lesion_photo", "positive_fraction": .25}), encoding="utf-8")
        self.manifest = self.directory / "manifest.csv"
        self.manifest.write_text("source,image_id\n", encoding="utf-8")
        self.folds = self.directory / "folds.csv"
        self.folds.write_text("source,image_id,fold\n", encoding="utf-8")
        tf.keras.mixed_precision.set_global_policy("float32")

    def tearDown(self):
        self.temp.cleanup()

    def args(self, **changes):
        values = dict(adapter.FIXED_RECIPE, manifest=self.manifest, fold_assignments=self.folds,
            sampling_policy_file=self.policy, seed=42, resume_run_dir=None,
            output_root=self.directory, fit_verbose=2)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_adds_only_two_bound_fields_and_retains_actual_zero(self):
        args = self.args(); before = vars(args).copy()
        configured = adapter.candidate_args(lambda: args)
        self.assertIs(configured, args)
        self.assertEqual({k: vars(args)[k] for k in before}, before)
        self.assertEqual(set(vars(args)) - set(before), set(adapter.RECIPE_FIELDS))
        self.assertEqual({k: vars(args)[k] for k in adapter.RECIPE_FIELDS}, adapter.recipe_config())
        adapter.validate_candidate(args, training.validate_args)
        self.assertEqual(args.diagnosis_loss_weight, 0.)

    def test_original_validation_receives_only_a_copy_with_point25(self):
        args = adapter.candidate_args(lambda: self.args())
        before = copy.deepcopy(vars(args)); seen = []
        def validator(value):
            seen.append(value)
            self.assertIsNot(value, args)
            self.assertEqual(value.diagnosis_loss_weight, .25)
            self.assertEqual({k: v for k, v in vars(value).items() if k != "diagnosis_loss_weight"},
                {k: v for k, v in before.items() if k != "diagnosis_loss_weight"})
        adapter.validate_candidate(args, validator)
        self.assertEqual(len(seen), 1)
        self.assertEqual(vars(args), before)
        with self.assertRaisesRegex(FileNotFoundError, "Manifest"):
            invalid = adapter.candidate_args(lambda: self.args(manifest=self.directory / "absent.csv"))
            adapter.validate_candidate(invalid, training.validate_args)

    def test_rejects_nonzero_or_nonfinite_weights_and_other_recipes(self):
        for weight in (.25, -.01, .01, 1., float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "fixed clean"):
                adapter.candidate_args(lambda: self.args(diagnosis_loss_weight=weight))
        for key, value in {"warm_start_model": Path("old.keras"), "finalization_mode": "in_process",
                "image_size": 224, "risk_features": "fused", "head_epochs": 3,
                "training_metadata_policy": "provided", "risk_loss": "focal", "weights": "none",
                "label_smoothing": .02, "seed": 999, "freeze_batch_norm": True}.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter.candidate_args(lambda: self.args(**{key: value}))
        self.policy.write_text(json.dumps({"version": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "V1"):
            adapter.candidate_args(lambda: self.args())

    def test_resume_requires_zero_and_exact_treatment_and_wrapper_hash(self):
        run = self.directory / "run_test"; run.mkdir()
        saved = {"diagnosis_loss_weight": 0., **adapter.recipe_config()}
        path = run / "run_config.json"; path.write_text(json.dumps(saved), encoding="utf-8")
        args = adapter.candidate_args(lambda: self.args(resume_run_dir=run))
        adapter.validate_candidate(args, training.validate_args)
        for key in saved:
            for invalid in ({k: v for k, v in saved.items() if k != key}, {**saved, key: "changed"}):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "resume recipe"):
                    adapter.candidate_args(lambda: self.args(resume_run_dir=run))

    def test_entrypoint_patches_only_parser_validator_and_restores_on_failure(self):
        parse, validate = training.parse_args, training.validate_args
        functions = {name: getattr(training, name) for name in (
            "build_model", "compile_model", "build_dataset", "resize_and_normalize_image", "set_random_seeds")}
        def fail():
            for name, function in functions.items(): self.assertIs(getattr(training, name), function)
            raise RuntimeError("sentinel")
        with patch.object(training, "main", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "sentinel"): adapter.main()
        self.assertIs(training.parse_args, parse)
        self.assertIs(training.validate_args, validate)

    def test_adapter_preserves_model_initialization_topology_and_rng(self):
        observations = []
        for weight in (.25, 0.):
            tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(137)
            if weight == 0.:
                args = adapter.candidate_args(lambda: self.args(seed=137))
                adapter.validate_candidate(args, training.validate_args)
            model = compiled(weight)
            observations.append((model.get_config(), model.get_weights(), random.random(), np.random.random(), tf.random.uniform((8,)).numpy()))
        self.assertEqual(observations[0][0], observations[1][0])
        for left, right in zip(observations[0][1], observations[1][1]): np.testing.assert_array_equal(left, right)
        self.assertEqual(observations[0][2:4], observations[1][2:4])
        np.testing.assert_array_equal(observations[0][4], observations[1][4])

    def test_compiled_loss_and_shared_gradient_exclude_auxiliary_exactly(self):
        tf.keras.utils.set_random_seed(42); model = compiled(0.)
        x = tf.constant([[1., -.2, .4], [-.3, .9, .2], [.1, .6, -.8]])
        y = {"high_risk": tf.constant([[0.], [1.], [0.]]), "diagnosis": tf.one_hot([0, 4, 7], 8)}
        with tf.GradientTape(persistent=True) as tape:
            prediction = model(x, training=True)
            total = model.compute_loss(x=x, y=y, y_pred=prediction)
            binary = tf.keras.losses.BinaryCrossentropy()(y["high_risk"], prediction["high_risk"])
            auxiliary = tf.keras.losses.CategoricalCrossentropy()(y["diagnosis"], prediction["diagnosis"])
            weighted = binary + .25 * auxiliary
        self.assertAlmostEqual(float(total), float(binary), places=7)
        shared = model.get_layer("shared").trainable_variables
        zero_grad, binary_grad, weighted_grad = [tape.gradient(loss, shared) for loss in (total, binary, weighted)]
        self.assertGreater(float(tf.linalg.global_norm(zero_grad)), 0.)
        for actual, expected in zip(zero_grad, binary_grad): np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        self.assertGreater(float(tf.linalg.global_norm([a - b for a, b in zip(zero_grad, weighted_grad)])), 1e-6)
        for gradient in tape.gradient(total, model.get_layer("diagnosis").trainable_variables):
            if gradient is not None: np.testing.assert_array_equal(gradient, np.zeros_like(gradient))
        del tape

    def test_auxiliary_labels_cannot_change_zero_weight_update_but_binary_learns(self):
        x = np.array([[1., -.2, .4], [-.3, .9, .2], [.1, .6, -.8]], np.float32)
        final, initial, losses = [], [], []
        for auxiliary_labels in ([0, 4, 7], [7, 0, 2]):
            tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(314)
            model = compiled(0.); initial.append(model.get_weights())
            result = model.train_on_batch(x, {"high_risk": np.array([[0.], [1.], [0.]], np.float32),
                "diagnosis": tf.one_hot(auxiliary_labels, 8)}, return_dict=True)
            final.append(model.get_weights()); losses.append(result["loss"])
        self.assertAlmostEqual(float(losses[0]), float(losses[1]), places=7)
        for left, right in zip(final[0], final[1]): np.testing.assert_array_equal(left, right)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(initial[0], final[0])))


if __name__ == "__main__":
    unittest.main()
