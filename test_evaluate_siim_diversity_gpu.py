"""CPU-only manifest, cache, and canonical-aggregation checks; no TensorFlow import."""
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import evaluate_siim_diversity_gpu as worker
from foundation_common import read_chunk, save_chunk


def canonical_aggregator():
    # Execute only the two pure NumPy/pandas helpers, not the trainer's TF imports.
    path = Path(__file__).parent / "train_multitask.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"aggregate_predictions_by_lesion", "diagnosis_supervision_mask"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(body) != len(names):
        raise AssertionError("Canonical trainer aggregation helpers changed.")
    namespace = {"np": np, "pd": pd, "DIAGNOSES": worker.DIAGNOSES}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["aggregate_predictions_by_lesion"]


class InferenceWorkerTests(unittest.TestCase):
    def fixture(self, root):
        rows = []
        for index, (lesion, group, diagnosis) in enumerate((("B", "g1", "MEL"),
                ("B", "g1", "MEL"), ("A", "g2", "NV"), ("C", "g3", "NV"))):
            image = root / f"image{index}.jpg"
            image.write_bytes(f"synthetic bytes {index}; never decoded".encode())
            rows.append({"source": "S", "image_id": f"image{index}", "lesion_id": lesion,
                "split_group_id": group, "target": int(diagnosis == "MEL"), "diagnosis": diagnosis,
                "diagnosis_label_available": 1, "sha256": worker.file_hash(image), "image_path": str(image),
                "study_role": "calibration", "original_fold": 1})
        original = pd.DataFrame(rows)
        original_path = root / "original_val.csv"
        original.to_csv(original_path, index=False)
        manifest = root / "calibration_manifest.csv"
        original.iloc[:3].to_csv(manifest, index=False)
        self.bind_manifest(manifest)
        return manifest, original_path, worker.file_hash(original_path)

    def bind_manifest(self, manifest):
        (manifest.parent / "data_complete.json").write_text(json.dumps({"status": "complete",
            "outputs_sha256": {manifest.name: worker.file_hash(manifest)}}))

    def test_role_and_fold_guard_runs_before_other_artifact_access(self):
        for column, value in (("study_role", "protected_test"), ("study_role", "fit"), ("original_fold", 0)):
            with self.subTest(value=value), TemporaryDirectory(dir=Path(__file__).parent) as temporary:
                manifest, original, digest = self.fixture(Path(temporary))
                frame = pd.read_csv(manifest)
                frame[column] = value
                frame.to_csv(manifest, index=False)
                with patch.object(worker, "file_hash", side_effect=AssertionError("Must reject before hashing other artifacts")):
                    with self.assertRaisesRegex(ValueError, "forbidden"):
                        worker.load_study_manifest(manifest, original, digest)

    def test_bound_membership_complete_groups_and_unchanged_original_required(self):
        for change, message in (("identity", "differ from bound"), ("partial", "omits images"), ("original", "byte hash changed")):
            with self.subTest(change=change), TemporaryDirectory(dir=Path(__file__).parent) as temporary:
                manifest, original, digest = self.fixture(Path(temporary))
                frame = pd.read_csv(manifest)
                if change == "identity":
                    frame.loc[0, "sha256"] = "f" * 64
                elif change == "partial":
                    frame = frame.iloc[1:]
                else:
                    with original.open("ab") as stream:
                        stream.write(b"\n")
                frame.to_csv(manifest, index=False)
                self.bind_manifest(manifest)
                with self.assertRaisesRegex(ValueError, message):
                    worker.load_study_manifest(manifest, original, digest)

    def test_canonical_mean_logit_and_auxiliary_scores_stay_aligned_after_join(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            manifest, original, digest = self.fixture(Path(temporary))
            frame = worker.load_study_manifest(manifest, original, digest)
            values = np.zeros((3, 9), dtype="float32")
            values[:, 0] = [.1, .8, .7]
            values[:, 5] = [.2, .6, .1]
            values[:, 6] = 1 - values[:, 5]
            result = worker.lesion_predictions(frame, values, canonical_aggregator())
            self.assertEqual(result.lesion_id.tolist(), ["A", "B"])
            self.assertEqual(result.split_group_id.tolist(), ["g2", "g1"])
            np.testing.assert_allclose(result.direct_probability, [.7, .4], atol=1e-7)
            np.testing.assert_allclose(result.diagnosis_probability_MEL, [.1, .4], atol=1e-7)
            self.assertEqual(result.image_count.tolist(), [1, 2])

    def test_metadata_preserves_shared_median_and_forces_unknown_inputs(self):
        def encoder_type(**kwargs):
            return kwargs
        schema = {"age_median": 37., "feature_names": worker.FEATURE_NAMES}
        encoder = worker.unknown_metadata_encoder(schema, encoder_type)
        self.assertEqual(encoder["age_median"], 37.)
        frame = pd.DataFrame({"image_path": ["not_opened.jpg"], "diagnosis": ["NV"], "target": [0],
            "age_approx": [88.], "sex": ["female"], "anatom_site_general": ["torso"]})
        masked = worker.prepare_training_frame(frame)
        self.assertTrue(masked.age_approx.isna().all())
        self.assertEqual(masked.sex.tolist(), ["unknown"])
        self.assertEqual(masked.anatom_site_general.tolist(), ["unknown"])
        with self.assertRaisesRegex(ValueError, "schema"):
            worker.unknown_metadata_encoder({**schema, "feature_names": list(reversed(worker.FEATURE_NAMES))}, encoder_type)

    def test_image_hash_and_chunk_integrity_are_fail_closed(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            manifest, original, digest = self.fixture(root)
            frame = worker.load_study_manifest(manifest, original, digest)
            worker.verify_image_bytes(frame)
            Path(frame.image_path.iloc[0]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image byte hash"):
                worker.verify_image_bytes(frame)
            values = np.zeros((3, 9), dtype="float32")
            values[:, 1] = 1.
            path = root / "images_000000.npz"
            key = worker.chunk_key({"model_sha256": "a"}, 0, frame)
            save_chunk(path, values, key)
            with self.assertRaisesRegex(ValueError, "mismatched"):
                read_chunk(path, worker.chunk_key({"model_sha256": "b"}, 0, frame), 3, 9)
            with np.load(path) as stored:
                payload = {name: stored[name].copy() for name in stored.files}
            payload["features"][0, 0] = .9
            with path.open("wb") as stream:
                np.savez(stream, **payload)
            with self.assertRaisesRegex(ValueError, "integrity"):
                read_chunk(path, key, 3, 9)

    def test_completed_cache_requires_chunk_bindings_and_checks_content(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            plan = {"images": 3, "chunk_images": 256, "code_sha256": {}}
            names = ("inference_plan.json", "predictions.csv", "image_predictions.csv", "images_000000.npz")
            for name in names:
                (root / name).write_bytes(b"synthetic")
            marker = {"plan_fingerprint": worker.fingerprint(plan),
                "outputs_sha256": {name: worker.file_hash(root / name) for name in names}}
            path = root / "inference_complete.json"
            path.write_text(json.dumps(marker))
            worker.verify_completed(root, plan)
            del marker["outputs_sha256"]["images_000000.npz"]
            path.write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, "required outputs"):
                worker.verify_completed(root, plan)

    def test_invalid_probability_vectors_rejected(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            worker.validate_probabilities(np.zeros((2, 9)), 2)
        values = np.zeros((2, 9))
        values[:, 1] = 1
        values[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            worker.validate_probabilities(values, 2)


if __name__ == "__main__":
    unittest.main()
