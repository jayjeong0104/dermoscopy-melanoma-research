"""Check the study's budget, selection boundary and artifact tamper guards."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from compare_model_runs import file_hash

from run_siim_diversity_study import (ROOT, immutable_json, select_checkpoint,
                                     training_arguments, verify_marker)


class StudyRunnerTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "artifacts/test_scratch"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_matched_arguments_and_evaluation_exclusion(self):
        args = {arm: training_arguments(self.directory, arm, 42) for arm in ("control", "siim")}
        def pairs(values):
            result = {}
            for i, item in enumerate(values):
                if item.startswith("--"):
                    result[item] = values[i+1] if i+1 < len(values) and not values[i+1].startswith("--") else True
            return result
        control, candidate = (pairs(args[arm]) for arm in args)
        for key in ("--manifest", "--output-root", "--sampling-policy-file"):
            self.assertNotEqual(control.pop(key), candidate.pop(key))
        self.assertEqual(control, candidate)
        self.assertEqual(control["--validation-fold"], "5")
        self.assertEqual(control["--finalization-mode"], "none")
        self.assertEqual(control["--weights"], "imagenet")
        self.assertNotIn("--warm-start-model", control)
        self.assertEqual(control["--steps-per-epoch"], "1000")

    def histories(self, head=(.4, .5), fine=(.2, .3, .4, .45)):
        for stage, values in (("head", head), ("finetune", fine)):
            pd.DataFrame({"epoch": range(len(values)), "val_operating_score": values}).to_csv(
                self.directory / f"training_{stage}.csv", index=False)
            (self.directory / f"best_{stage}_model.keras").write_bytes(stage.encode())

    def test_selection_can_keep_head_and_uses_first_tie(self):
        self.histories(fine=(.5, .4, .3, .2))
        result = select_checkpoint(self.directory)
        self.assertEqual(result["selected"]["stage"], "head")
        self.assertEqual(result["selected"]["epoch_one_based"], 2)
        self.assertFalse(result["calibration_or_scoring_used"])

    def test_incomplete_training_cannot_be_scored(self):
        self.histories(fine=(.7,))
        with self.assertRaises(ValueError):
            select_checkpoint(self.directory)

    def test_manifest_cannot_escape_completion_root(self):
        marker = self.directory / "complete.json"
        marker.write_text(json.dumps({"outputs_sha256": {"../forbidden.csv": "unused"}}))
        with self.assertRaises(ValueError):
            verify_marker(self.directory, marker.name)

    def test_frozen_policy_cannot_change(self):
        path = self.directory / "policy.json"
        immutable_json(path, {"threshold": .1})
        immutable_json(path, {"threshold": .1})
        with self.assertRaises(ValueError):
            immutable_json(path, {"threshold": .2})

    def test_nested_completion_checks_underlying_predictions(self):
        child = self.directory / "child"
        child.mkdir()
        prediction = child / "predictions.csv"
        prediction.write_text("correct")
        child_marker = child / "inference_complete.json"
        child_marker.write_text(json.dumps({"outputs_sha256": {prediction.name: file_hash(prediction)}}))
        (self.directory / "pair_complete.json").write_text(json.dumps({"outputs_sha256": {
            "child/inference_complete.json": file_hash(child_marker)}}))
        verify_marker(self.directory, "pair_complete.json")
        prediction.write_text("changed")
        with self.assertRaises(ValueError):
            verify_marker(self.directory, "pair_complete.json")


if __name__ == "__main__":
    unittest.main()
