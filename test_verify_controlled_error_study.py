"""Independent verifier checks using small constructed outcomes and artifacts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from verify_controlled_error_study import (Verifier, aggregate_raw, freeze_chronology,
    operating_gates, point_metrics, threshold_for, instant)


class VerificationTests(unittest.TestCase):
    def test_calibration_order_statistic_and_ties(self):
        labels=np.array([1]*40+[0]*4)
        scores=np.r_[np.arange(40)/40,[.99,.8,.3,.05]]
        self.assertEqual(threshold_for(labels,scores,.975),.025)
        self.assertEqual(threshold_for(labels,scores,.95),.05)
        scores[:3]=.025
        value=threshold_for(labels,scores,.975)
        self.assertEqual(value,.025)
        self.assertGreaterEqual(np.mean(scores[:40]>=value),.975)
        with self.assertRaises(ValueError): threshold_for([1,1],[.3,.4],.95)
        with self.assertRaises(ValueError): threshold_for([0,1],[.3,np.nan],.95)

    def test_point_metrics_manually_known_outcome(self):
        result=point_metrics([0,0,0,1,1],[.1,.2,.8,.4,.9],.5)
        self.assertEqual(result["confusion_matrix"],[[2,1],[1,1]])
        self.assertAlmostEqual(result["sensitivity"],.5)
        self.assertAlmostEqual(result["specificity"],2/3)
        self.assertAlmostEqual(result["precision"],.5)
        self.assertAlmostEqual(result["accuracy"],.6)
        self.assertAlmostEqual(result["balanced_accuracy"],7/12)
        self.assertAlmostEqual(result["roc_auc"],5/6)
        self.assertAlmostEqual(result["pr_auc"],5/6)

    def test_single_class_precision_and_auc_are_not_invented(self):
        result=point_metrics([0,0],[.1,.2],.5)
        self.assertIsNone(result["sensitivity"])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["pr_auc"])
        self.assertIsNone(result["roc_auc"])
        self.assertEqual(result["specificity"],1.)

    def test_gate_keeps_no_extra_misses_even_if_95_percent_met(self):
        y=np.r_[np.ones(100),np.zeros(100)]
        baseline=point_metrics(y,np.r_[np.ones(100),np.ones(50),np.zeros(50)],.5)
        candidate=point_metrics(y,np.r_[np.ones(99),np.zeros(1),np.ones(20),np.zeros(80)],.5)
        result=operating_gates({"metrics":candidate,"by_source":{"A":candidate}},
            {"metrics":baseline,"by_source":{"A":baseline}})
        self.assertTrue(result["gates"]["scoring_sensitivity_at_least_95_percent"])
        self.assertTrue(result["gates"]["false_positives_reduced_at_least_20_percent"])
        self.assertFalse(result["gates"]["no_additional_total_false_negatives"])
        self.assertFalse(result["passed"])

    def test_large_aggregate_gain_cannot_hide_source_sensitivity_loss(self):
        baseline={"metrics":{"sensitivity":.98,"false_positives":50,"false_negatives":2,"accuracy":.74,"balanced_accuracy":.74},
            "by_source":{"A":{"sensitivity":1.,"specificity":.5,"false_negatives":0}}}
        candidate={"metrics":{"sensitivity":.99,"false_positives":25,"false_negatives":1,"accuracy":.87,"balanced_accuracy":.87},
            "by_source":{"A":{"sensitivity":.96,"specificity":.8,"false_negatives":1}}}
        result=operating_gates(candidate,baseline)
        self.assertFalse(result["by_source"]["A"]["checks"]["recall_loss_at_most_3pp"])
        self.assertFalse(result["passed"])

    def test_canonical_aggregation_is_mean_logit_not_mean_probability(self):
        frame=pd.DataFrame({"source":["A","A"],"lesion_id":["L","L"],"split_group_id":["G","G"],
            "target":[0,0],"direct_probability":[.1,.7]})
        result=aggregate_raw(frame).recomputed_probability.iloc[0]
        expected=1/(1+np.exp(-np.mean(np.log(np.array([.1,.7])/(1-np.array([.1,.7]))))))
        self.assertAlmostEqual(result,expected,places=6)
        self.assertGreater(abs(result-.4),.05)

    def test_policy_chronology_requires_calibration_then_freeze_then_bind_then_score(self):
        policy={"frozen_at":"2026-11-04T12:00:00+00:00","scored_labels_used":False}
        binding={"frozen_at":policy["frozen_at"],"bound_at":"2026-11-04T12:00:01+00:00","scored_labels_used_to_freeze":False}
        self.assertTrue(freeze_chronology(policy,binding,"2026-11-04T11:59:59+00:00","2026-11-04T12:00:02+00:00"))
        self.assertFalse(freeze_chronology(policy,binding,"2026-11-04T12:00:02+00:00","2026-11-04T12:00:02+00:00"))
        self.assertFalse(freeze_chronology(policy,binding,"2026-11-04T11:59:59+00:00","2026-11-04T11:59:59+00:00"))
        binding["scored_labels_used_to_freeze"]=True
        self.assertFalse(freeze_chronology(policy,binding,"2026-11-04T11:59:59+00:00","2026-11-04T12:00:02+00:00"))
        with self.assertRaises(ValueError): instant("2026-11-04T12:00:00")

    def test_recursive_completion_hash_and_path_escape(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary); sub=root/"nested"; sub.mkdir()
            payload=sub/"scores.csv"; payload.write_text("probability\n.5\n")
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            nested=sub/"phase_complete.json"
            nested.write_text(json.dumps({"outputs_sha256":{"scores.csv":digest(payload)}}))
            marker=root/"study_complete.json"
            marker.write_text(json.dumps({"outputs_sha256":{"nested/phase_complete.json":digest(nested)}}))
            verifier=Verifier(root); verifier.marker(marker)
            self.assertFalse(verifier.issues)
            self.assertEqual(len(verifier.markers),2)
            payload.write_text("probability\n.6\n")
            verifier=Verifier(root); verifier.marker(marker)
            self.assertTrue(any("mismatch" in x for x in verifier.issues))
            marker.write_text(json.dumps({"outputs_sha256":{"../escape.csv":"a"*64}}))
            verifier=Verifier(root); verifier.marker(marker)
            self.assertTrue(any("escape" in x for x in verifier.issues))

    def test_no_image_hashing_and_no_final_run_without_completion(self):
        with TemporaryDirectory() as temporary:
            verifier=Verifier(temporary)
            with self.assertRaisesRegex(ValueError,"image access"): verifier.digest(Path(temporary)/"original.jpg")
            with self.assertRaisesRegex(ValueError,"not complete"): verifier.run()


if __name__=="__main__": unittest.main()
