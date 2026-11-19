"""Checks for the new source/class factorization, independent of production code."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from verify_source_independence_study import IndependenceVerifier, recompute_independence, joint_statistics, source_only_statistics
from verify_source_allocation_study import quota, scheduled_indices
from verify_controlled_error_study import operating_gates, point_metrics


def fitting_example():
    rows=[]
    # Patient counts: negative A1/B2; positive A1/B1. Photo/lesion counts differ.
    for source,target,lesions,known in (("A",0,4,True),("B",0,2,False),("A",1,2,True),("B",1,1,False)):
        for lesion in range(lesions):
            lesion_id=f"{source}-{target}-L{lesion}"
            patient=f"P{target}" if known else None
            for photo in range(2 if (source,target,lesion)==("A",0,0) else 1):
                image=f"{lesion_id}-{photo}"
                rows.append({"source":source,"target":target,"image_id":image,"lesion_id":lesion_id,
                    "patient_id":patient,"split_group_id":f"{source}-{patient}" if known else lesion_id,
                    "diagnosis":"MEL" if target else "NV","diagnosis_label_available":1,
                    "sha256":image,"image_path":f"images/{image}.jpg","width":600,"height":450,
                    "original_fold":2,"study_role":"fit"})
    return pd.DataFrame(rows)


class SourceIndependenceVerificationTests(unittest.TestCase):
    def test_q_preserves_source_marginal_and_changes_association_only(self):
        frame,_,weights,p=recompute_independence(fitting_example())
        self.assertEqual(weights["control"],{"0":{"A":1/3,"B":2/3},"1":{"A":.5,"B":.5}})
        self.assertEqual(weights["candidate"],{"0":{"A":.375,"B":.625},"1":{"A":.375,"B":.625}})
        for source,mass in (("A",.375),("B",.625)):
            index=frame.source.eq(source)
            for arm in p:
                self.assertAlmostEqual(p[arm][index].sum(),mass)
            self.assertAlmostEqual(p["candidate"][index&frame.target.eq(1)].sum()/mass,.25)
        self.assertAlmostEqual(p["candidate"][frame.target.eq(1)].sum(),.25)

    def test_joint_statistics_exposes_prior_source_label_signal(self):
        _,_,weights,_=recompute_independence(fitting_example())
        a,b=[joint_statistics(weights[arm]) for arm in ("control","candidate")]
        self.assertAlmostEqual(a["melanoma_fraction_given_source"]["A"],1/3)
        self.assertAlmostEqual(a["melanoma_fraction_given_source"]["B"],.2)
        self.assertGreater(a["mutual_information_bits"],.01)
        self.assertAlmostEqual(b["mutual_information_bits"],0.,places=14)
        self.assertEqual(b["melanoma_fraction_given_source"],{"A":.25,"B":.25})
        self.assertEqual(a["source_marginal"],b["source_marginal"])

    def test_source_only_auc_and_ap_match_hand_counted_pairs(self):
        result=source_only_statistics([{"source":s,"target":t,"draws":n} for s,t,n in
            (("A",0,6),("A",1,3),("B",0,12),("B",1,3))])
        self.assertAlmostEqual(result["source_only_roc_auc"],63/108)
        self.assertAlmostEqual(result["source_only_ap"],.5*(3/9)+.5*(6/24))
        self.assertGreater(result["mutual_information_bits"],0.)
        tied=source_only_statistics([{"source":s,"target":t,"draws":n} for s,t,n in
            (("A",0,9),("A",1,3),("B",0,18),("B",1,6))])
        self.assertEqual(tied["source_only_roc_auc"],.5)
        self.assertEqual(tied["source_only_ap"],.25)
        self.assertAlmostEqual(tied["mutual_information_bits"],0.,places=14)

    def test_source_statistics_reject_missing_or_duplicate_class_counts(self):
        rows=[{"source":"A","target":0,"draws":3},{"source":"A","target":0,"draws":1}]
        with self.assertRaisesRegex(ValueError,"unique"): source_only_statistics(rows)
        rows[1]={"source":"A","target":1,"draws":-1}
        with self.assertRaisesRegex(ValueError,"Invalid"): source_only_statistics(rows)

    def test_patient_lesion_photo_conditionals_are_unchanged(self):
        frame,_,_,p=recompute_independence(fitting_example())
        for _,rows in frame.groupby(["source","target"]):
            a=p["control"][rows.index];b=p["candidate"][rows.index]
            np.testing.assert_allclose(a/a.sum(),b/b.sum(),rtol=0,atol=1e-15)
            mass=pd.DataFrame({"unit":rows.patient_unit,"p":b}).groupby("unit").p.sum()
            np.testing.assert_allclose(mass,mass.sum()/len(mass),rtol=0,atol=1e-15)
        photo=frame.image_id.eq("A-0-L0-0")
        self.assertAlmostEqual(p["candidate"][photo][0],.75*.375/4/2)

    def test_duplicated_photo_would_not_legitimately_change_source_weights(self):
        base=fitting_example();_,_,w,_=recompute_independence(base)
        extra=base.iloc[[0]].copy();extra["image_id"]="new-photo";extra["sha256"]="new-content"
        _,_,after,_=recompute_independence(pd.concat([base,extra],ignore_index=True))
        self.assertEqual(w,after)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            recompute_independence(pd.concat([base,base.iloc[[0]]],ignore_index=True))

    def test_no_prediction_scores_enter_weight_derivation(self):
        base=fitting_example();_,_,w,p=recompute_independence(base)
        altered=base.assign(direct_probability=np.linspace(0,1,len(base)),false_positive=True)
        _,_,other,q=recompute_independence(altered)
        self.assertEqual(w,other)
        for arm in p: np.testing.assert_array_equal(p[arm],q[arm])

    def test_nonfitting_rows_and_missing_source_class_are_rejected(self):
        frame=fitting_example();frame.loc[0,"study_role"]="scored"
        with self.assertRaisesRegex(ValueError,"fitting-only"): recompute_independence(frame)
        frame=fitting_example();frame=frame.loc[~(frame.source.eq("B")&frame.target.eq(1))]
        with self.assertRaisesRegex(ValueError,"both binary classes"): recompute_independence(frame)

    def test_realized_quotas_have_exact_class_counts_and_small_rounding_difference(self):
        frame,_,w,p=recompute_independence(fitting_example())
        candidate=scheduled_indices(frame,p["candidate"],w["candidate"],42,24)
        rows=frame.iloc[candidate]
        self.assertEqual(rows.groupby(["source","target"]).size().to_dict(),
            {("A",0):7,("A",1):2,("B",0):11,("B",1):4})
        self.assertEqual(int(rows.target.sum()),6)
        self.assertEqual(rows.groupby("source").size().to_dict(),{"A":9,"B":15})
        np.testing.assert_array_equal(quota([.375,.625],6),[2,4])

    def test_unchanged_acceptance_rules_reject_more_misses_despite_lower_fp(self):
        y=np.r_[np.ones(100),np.zeros(100)]
        reference=point_metrics(y,np.r_[np.ones(100),np.ones(50),np.zeros(50)],.5)
        candidate=point_metrics(y,np.r_[np.ones(97),np.zeros(3),np.ones(20),np.zeros(80)],.5)
        gate=operating_gates({"metrics":candidate,"by_source":{"A":candidate}},
            {"metrics":reference,"by_source":{"A":reference}})
        self.assertTrue(gate["gates"]["scoring_sensitivity_at_least_95_percent"])
        self.assertTrue(gate["gates"]["false_positives_reduced_at_least_20_percent"])
        self.assertFalse(gate["gates"]["no_additional_total_false_negatives"])
        self.assertFalse(gate["passed"])

    def test_unfinished_study_and_original_image_access_remain_forbidden(self):
        with TemporaryDirectory() as directory:
            verifier=IndependenceVerifier(directory)
            with self.assertRaisesRegex(ValueError,"not complete"): verifier.run()
            with self.assertRaisesRegex(ValueError,"image access"): verifier.digest(Path(directory)/"original.jpg")


if __name__=="__main__": unittest.main()
