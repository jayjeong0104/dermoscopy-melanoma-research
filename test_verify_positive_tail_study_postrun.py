"""Narrow regressions for the separately preserved plan-hash verifier correction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

import verify_positive_tail_study_postrun as corrected
from verify_source_allocation_study import object_sha

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "artifacts/positive_tail_20261106"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PlanFingerprintCorrectionTests(unittest.TestCase):
    def saved_record(self, relative_path):
        if not STUDY.is_dir():
            self.skipTest("Requires the preserved local positive-tail study artifacts.")
        return read(STUDY / relative_path)

    def test_exact_permitted_source_diff(self):
        original = (ROOT / "verify_positive_tail_study.py").read_text(encoding="utf-8")
        expected = original.replace(
            "Production sampler/training/evaluation modules are deliberately not imported.",
            "Production sampler/training/evaluation modules are deliberately not imported.\n"
            "Post-run correction: only the plan fingerprint uses the producer's default JSON\n"
            "separators. Compact policy/data hashes and every evaluation rule remain unchanged.",
        ).replace("import argparse\n", "import argparse\nimport hashlib\n").replace(
            'DEFAULT=ROOT/"artifacts/positive_tail_20261106"',
            'DEFAULT=ROOT/"artifacts/positive_tail_20261106"\n\n\n'
            'def plan_fingerprint(value):\n'
            '    """Match the frozen producer; keep object_sha for compact policy/data hashes."""\n'
            '    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()',
        ).replace(
            'report["plan_fingerprint"]==object_sha(plan)',
            'report["plan_fingerprint"]==plan_fingerprint(plan)',
        )
        self.assertEqual(expected, (ROOT / "verify_positive_tail_study_postrun.py").read_text(encoding="utf-8"))
        self.assertEqual(original.count('report["plan_fingerprint"]==object_sha(plan)'), 1)
        self.assertEqual(expected.count('report["plan_fingerprint"]==plan_fingerprint(plan)'), 1)

    def test_nested_plan_uses_producer_serialization(self):
        nested = {"b": [1, {"target": .975}], "a": "patient/lesion \uac80\uc0ac"}
        expected = hashlib.sha256(json.dumps(nested, sort_keys=True, allow_nan=False).encode()).hexdigest()
        self.assertEqual(corrected.plan_fingerprint(nested), expected)
        self.assertNotEqual(expected, object_sha(nested))

    def test_actual_saved_plan_and_report_match(self):
        plan = self.saved_record("experiment_plan.json")
        report = self.saved_record("seed_42/report.json")
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["plan_fingerprint"], corrected.plan_fingerprint(plan))
        self.assertNotEqual(report["plan_fingerprint"], object_sha(plan))

    def test_changed_plan_is_rejected_by_same_binding_comparison(self):
        changed = deepcopy(self.saved_record("experiment_plan.json"))
        report = self.saved_record("seed_42/report.json")
        changed["hypothesis"] += " unauthorized modification"
        self.assertFalse(report["seed"] == 42 and
            report["plan_fingerprint"] == corrected.plan_fingerprint(changed))

    def test_compact_policy_hashes_unchanged(self):
        self.assertIs(corrected.object_sha, object_sha)

    def test_original_saved_policy_hashes(self):
        if not STUDY.is_dir():
            self.skipTest("Requires the six saved positive-tail sampling policies.")
        policies = list((STUDY / "policies").glob("*.json"))
        self.assertEqual(len(policies), 6)
        for path in policies:
            policy = read(path)
            content = {key: value for key, value in policy.items() if key != "content_sha256"}
            self.assertEqual(policy["content_sha256"], corrected.object_sha(content), path.name)
            self.assertNotEqual(policy["content_sha256"], corrected.plan_fingerprint(content), path.name)

    def test_all_original_frozen_code_bytes_unchanged(self):
        plan = self.saved_record("experiment_plan.json")
        self.assertEqual(len(plan["code_sha256"]), 45)
        for name, expected in plan["code_sha256"].items():
            self.assertEqual(sha(ROOT / name), expected, name)

    def test_original_failed_verification_is_preserved(self):
        value = self.saved_record("verification_attempts/attempt_1.json")
        failed = STUDY / "verification_attempts/attempt_1.json"
        self.assertEqual(sha(failed), "8b424075ba2efebd429d01855511d299099d29f0f087e5487ff4a2a42182822a")
        self.assertEqual(value["status"], "failed")
        self.assertEqual(value["issues"], ["Positive-tail report plan/seed differs"])


if __name__ == "__main__":
    unittest.main()
