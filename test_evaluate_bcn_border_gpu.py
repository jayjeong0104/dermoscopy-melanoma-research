"""Candidate recipe/cache guards plus unchanged original inference protections."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import bcn_border_preprocessing as border
import evaluate_bcn_border_gpu as candidate
import test_evaluate_siim_diversity_gpu as original_tests
from foundation_common import read_chunk, save_chunk

ROOT = Path(__file__).resolve().parent


class CandidateInheritedInferenceGuards(original_tests.InferenceWorkerTests):
    def setUp(self):
        self.worker_patch = patch.object(original_tests, "worker", candidate)
        self.worker_patch.start()

    def tearDown(self):
        self.worker_patch.stop()


class BorderInferenceTests(unittest.TestCase):
    def test_exact_declared_evaluator_changes(self):
        source = (ROOT / "evaluate_siim_diversity_gpu.py").read_text(encoding="utf-8")
        expected = source.replace('"""One-view checkpoint inference on the SIIM study\'s calibration/scored roles only."""',
            '"""Candidate border-trim inference; unchanged SIIM role/hash/aggregation guards."""')
        expected = expected.replace("from artifact_io import save_csv", "import bcn_border_preprocessing as border\n\nfrom artifact_io import save_csv")
        expected = expected.replace('CODE = ("evaluate_siim_diversity_gpu.py",',
            'CODE = ("evaluate_bcn_border_gpu.py", "bcn_border_preprocessing.py", "train_bcn_border.py",\n    "evaluate_siim_diversity_gpu.py",')
        expected = expected.replace('    schema = read_json(run_dir / "metadata_schema.json")',
            '    border_recipe = border.require_recipe(config)\n    schema = read_json(run_dir / "metadata_schema.json")')
        expected = expected.replace('    import train_multitask as training\n    runtime =',
            '    import train_multitask as training\n    border.install(training)\n    runtime =')
        expected = expected.replace('    plan = {"version": 1, "model_sha256": model_sha,',
            '    plan = {"version": 1, **border_recipe, "model_sha256": model_sha,')
        self.assertEqual(expected, (ROOT / "evaluate_bcn_border_gpu.py").read_text(encoding="utf-8"))

    def test_recipe_requires_policy_and_both_source_hashes(self):
        recipe = border.recipe_config()
        self.assertEqual(border.require_recipe(recipe), recipe)
        for key in recipe:
            changed = dict(recipe)
            changed[key] = "mismatched"
            with self.assertRaisesRegex(ValueError, "recipe"):
                border.require_recipe(changed)
        self.assertTrue({"evaluate_bcn_border_gpu.py", "bcn_border_preprocessing.py", "train_bcn_border.py"} <= set(candidate.CODE))

    def test_crop_policy_change_invalidates_cached_predictions(self):
        fixture = CandidateInheritedInferenceGuards()
        with TemporaryDirectory(dir=ROOT) as temporary, patch.object(original_tests, "worker", candidate):
            root = Path(temporary)
            manifest, original, digest = fixture.fixture(root)
            frame = candidate.load_study_manifest(manifest, original, digest)
            plan = {"model_sha256": "fixed", **border.recipe_config()}
            values = np.zeros((len(frame), 9), dtype="float32"); values[:, 1] = 1.
            chunk = root / "images.npz"
            save_chunk(chunk, values, candidate.chunk_key(plan, 0, frame))
            for key in ("border_treatment", "border_policy", "border_preprocessing_sha256", "border_training_wrapper_sha256"):
                changed = dict(plan); changed[key] = "changed"
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    read_chunk(chunk, candidate.chunk_key(changed, 0, frame), len(frame), 9)


if __name__ == "__main__":
    unittest.main()
