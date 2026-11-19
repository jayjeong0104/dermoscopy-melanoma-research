"""CPU checks of the fixed transform, original decoder inputs, and resume recipe."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import tensorflow as tf

import bcn_border_preprocessing as border
import train_bcn_border as wrapper
import train_multitask as training

ROOT = Path(__file__).resolve().parent


def independent_box(pixels):
    height, width, channels = pixels.shape
    assert channels == 3 and pixels.dtype == np.uint8
    ys, xs = np.nonzero(np.max(pixels, axis=2) > 20)
    if not len(ys):
        return [0, 0, height, width]
    margin = min(int(ys.min()) / height, (height - 1 - int(ys.max())) / height,
        int(xs.min()) / width, (width - 1 - int(xs.max())) / width)
    fraction = max(0., min(.10, margin - .02))
    y, x = int(np.floor(fraction * height)), int(np.floor(fraction * width))
    return [y, x, height - 2 * y, width - 2 * x]


class BorderPreprocessingTests(unittest.TestCase):
    def assert_box(self, pixels):
        box = border.crop_box(pixels).numpy().tolist()
        self.assertEqual(box, independent_box(pixels))
        y, x, h, w = box
        height, width = pixels.shape[:2]
        self.assertEqual(height - y - h, y)
        self.assertEqual(width - x - w, x)
        self.assertLessEqual(y, .10 * height)
        self.assertLessEqual(x, .10 * width)
        outside = np.max(pixels, axis=2) > 20
        outside[y:y+h, x:x+w] = False
        self.assertFalse(outside.any())
        np.testing.assert_array_equal(border.trim_image(pixels).numpy(), pixels[y:y+h, x:x+w])
        return box

    def test_full_frame_and_all_black_are_exact_null(self):
        for image in (np.zeros((71, 103, 3), np.uint8),
                np.full((71, 103, 3), 20, np.uint8), np.full((71, 103, 3), 21, np.uint8)):
            self.assertEqual(self.assert_box(image), [0, 0, 71, 103])
            original = training.resize_and_normalize_image(image, 63).numpy()
            saved = border.install(training)
            try:
                np.testing.assert_array_equal(training.resize_and_normalize_image(image, 63).numpy(), original)
                with self.assertRaisesRegex(ValueError, "already installed"):
                    border.install(training)
            finally:
                training.resize_and_normalize_image = saved

    def test_any_bright_boundary_pixel_blocks_symmetric_trim(self):
        for location in ((0, 53), (100, 53), (50, 0), (50, 106)):
            image = np.zeros((101, 107, 3), np.uint8)
            image[location][1] = 21
            self.assertEqual(self.assert_box(image), [0, 0, 101, 107])

    def test_cap_padding_bright_preservation_and_integer_rounding(self):
        image = np.zeros((1000, 1500, 3), np.uint8)
        image[400:600, 600:900] = 200
        self.assertEqual(self.assert_box(image), [100, 150, 800, 1200])
        image = np.zeros((999, 1403, 3), np.uint8)
        image[90:909, 130:1273] = 21
        y, x, h, w = self.assert_box(image)
        self.assertGreaterEqual(90 - y, .02 * 999)
        self.assertGreaterEqual(130 - x, .02 * 1403)

    def test_independent_numpy_agreement_across_aspects_and_margins(self):
        rng = np.random.default_rng(20261106)
        for _ in range(80):
            h, w = rng.integers(5, 500, size=2)
            image = np.zeros((h, w, 3), np.uint8)
            y1, y2 = sorted(rng.integers(0, h, size=2))
            x1, x2 = sorted(rng.integers(0, w, size=2))
            image[y1:y2+1, x1:x2+1] = rng.integers(21, 256, size=(y2-y1+1, x2-x1+1, 3), dtype=np.uint8)
            self.assert_box(image)

    def test_tf_graph_uses_same_boxes_and_no_random_operations(self):
        graph = tf.function(border.trim_image).get_concrete_function(tf.TensorSpec([None, None, 3], tf.uint8))
        graphdef = graph.graph.as_graph_def()
        nodes = list(graphdef.node) + [node for func in graphdef.library.function for node in func.node_def]
        self.assertFalse(any("Random" in node.op for node in nodes))
        for image in (np.zeros((31, 57, 3), np.uint8), np.pad(np.full((31, 57, 3), 90, np.uint8), ((20,20),(30,30),(0,0)))):
            np.testing.assert_array_equal(graph(image).numpy(), border.trim_image(image).numpy())

    def test_adapter_does_not_advance_python_numpy_or_tf_rng(self):
        image = np.pad(np.full((60, 80, 3), 120, np.uint8), ((20,20),(30,30),(0,0)))
        tf.keras.utils.set_random_seed(137)
        expected = (random.random(), np.random.random(), tf.random.uniform((8,)).numpy())
        tf.keras.utils.set_random_seed(137)
        saved = border.install(training)
        try:
            training.resize_and_normalize_image(image, 40)
        finally:
            training.resize_and_normalize_image = saved
        actual = (random.random(), np.random.random(), tf.random.uniform((8,)).numpy())
        self.assertEqual(expected[:2], actual[:2])
        np.testing.assert_array_equal(expected[2], actual[2])

    def test_original_fitting_jpeg_decoder_sample_matches_independent_boxes(self):
        path = ROOT / "artifacts/training_error_study_20261104/audit/fit_manifest.csv"
        if not path.is_file():
            self.skipTest("Requires the local BCN study's fitting manifest and source JPEGs.")
        frame = pd.read_csv(path)
        self.assertTrue(frame.study_role.eq("fit").all())
        self.assertTrue(frame.original_fold.isin([2, 3, 4]).all())
        # Fixed first two image IDs per source; no predictions select the sample.
        sample = frame.sort_values(["source", "image_id"]).groupby("source", sort=True).head(2)
        self.assertEqual(len(sample), 6)
        if any(not Path(training.runtime_path(name)).is_file() for name in sample.image_path):
            self.skipTest("Requires all six sampled source JPEGs from the original fitting pool.")
        for row in sample.itertuples():
            raw = Path(training.runtime_path(row.image_path)).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row.sha256)
            decoded = tf.io.decode_jpeg(raw, channels=3).numpy()
            self.assert_box(decoded)

    def test_dtype_channels_and_empty_inputs_rejected(self):
        with self.assertRaises(TypeError): border.crop_box(np.zeros((4, 4, 3), np.float32))
        for shape in ((4, 4, 1), (0, 4, 3), (4, 0, 3)):
            with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                border.crop_box(np.zeros(shape, np.uint8))

    def args(self, **changes):
        values = dict(binary_target="melanoma", image_size=300, finalization_mode="none",
            sampling_policy_file=Path("fixed.json"), warm_start_model=None,
            training_metadata_policy="unknown", resume_run_dir=None)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_wrapper_adds_only_declared_recipe_fields(self):
        args = self.args()
        before = vars(args).copy()
        configured = wrapper.candidate_args(lambda: args)
        self.assertIs(configured, args)
        self.assertEqual({k: v for k, v in vars(args).items() if k in before}, before)
        self.assertEqual({k: v for k, v in vars(args).items() if k not in before}, border.recipe_config())

    def test_resume_requires_exact_recipe_and_original_args_still_validate(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            config = border.recipe_config()
            (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            wrapper.candidate_args(lambda: self.args(resume_run_dir=run))
            for key in config:
                invalid = dict(config); invalid.pop(key)
                (run / "run_config.json").write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "recipe"):
                    wrapper.candidate_args(lambda: self.args(resume_run_dir=run))
        for changes in ({"warm_start_model": Path("old.keras")}, {"image_size": 224},
                {"finalization_mode": "in_process"}, {"training_metadata_policy": "provided"},
                {"sampling_policy_file": None}, {"binary_target": "high_risk"}):
            with self.assertRaisesRegex(ValueError, "fixed clean"):
                wrapper.candidate_args(lambda: self.args(**changes))


if __name__ == "__main__":
    unittest.main()
