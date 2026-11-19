"""Independent allocation and evidence-chronology checks with constructed data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from verify_source_allocation_study import (SourceVerifier, fit_metadata, recompute_allocation,
    quota, scheduled_indices, expected_mass_summary, reused_control_chronology)


def fitting_example():
    rows=[]
    for source,target,lesions,known in (("A",0,4,True),("B",0,2,False),("A",1,2,True),("B",1,2,False)):
        for lesion in range(lesions):
            lesion_id=f"{source}-{target}-L{lesion}"
            patient=f"P{target}" if known else None
            # A has one patient per class and multiple lesions; B lacks patient IDs.
            for photo in range(2 if (source,target,lesion)==("A",0,0) else 1):
                image=f"{lesion_id}-{photo}"
                rows.append({"source":source,"target":target,"image_id":image,"lesion_id":lesion_id,
                    "patient_id":patient,"split_group_id":f"{source}-{patient}" if known else lesion_id,
                    "diagnosis":"MEL" if target else "NV","diagnosis_label_available":1,
                    "sha256":image,"image_path":f"images/{image}.jpg","width":600,"height":450,
                    "original_fold":2,"study_role":"fit"})
    return pd.DataFrame(rows)


class SourceAllocationVerificationTests(unittest.TestCase):
    def test_source_mass_changes_in_both_classes_without_changing_class_total(self):
        frame,_,weights,p=recompute_allocation(fitting_example())
        self.assertEqual(weights["control"]["0"],{"A":1/3,"B":2/3})
        self.assertEqual(weights["candidate"]["0"],{"A":2/3,"B":1/3})
        self.assertEqual(weights["control"]["1"],{"A":1/3,"B":2/3})
        self.assertEqual(weights["candidate"]["1"],{"A":.5,"B":.5})
        for arm in p:
            self.assertAlmostEqual(p[arm].sum(),1.)
            self.assertAlmostEqual(p[arm][frame.target.eq(1)].sum(),.25)
        self.assertNotEqual(p["candidate"][frame.target.eq(1)&frame.source.eq("A")].sum(),
            p["control"][frame.target.eq(1)&frame.source.eq("A")].sum())

    def test_photos_do_not_inflate_lesion_mass_and_conditionals_stay_uniform(self):
        frame,_,_,p=recompute_allocation(fitting_example())
        index=frame.index[frame.image_id.eq("A-0-L0-0")][0]
        self.assertAlmostEqual(p["control"][index],.75*(1/3)/4/2)
        self.assertAlmostEqual(p["candidate"][index],.75*(2/3)/4/2)
        for _,rows in frame.groupby(["source","target"]):
            a=p["control"][rows.index];b=p["candidate"][rows.index]
            np.testing.assert_allclose(a/a.sum(),b/b.sum(),rtol=0,atol=1e-15)
            per_patient=pd.DataFrame({"unit":rows.patient_unit,"p":a}).groupby("unit").p.sum()
            np.testing.assert_allclose(per_patient,per_patient.sum()/len(per_patient))

    def test_effective_units_report_concentration_not_independence(self):
        frame,_,_,p=recompute_allocation(fitting_example())
        summary=expected_mass_summary(frame,p)
        units=summary["all_classes"]["patient_units"]
        self.assertEqual(units["units"],6)
        self.assertAlmostEqual(units["control"]["maximum_unit_probability"],.25)
        self.assertAlmostEqual(units["candidate"]["maximum_unit_probability"],.5)
        self.assertLess(units["candidate"]["effective_units_conditional"],units["control"]["effective_units_conditional"])

    def test_nonfit_and_protected_folds_are_rejected_before_counting(self):
        for column,value in (("study_role","scored"),("study_role","selection"),("original_fold",0),("original_fold",1),("original_fold",5)):
            with self.subTest(column=column,value=value):
                frame=fitting_example();frame.loc[0,column]=value
                with self.assertRaisesRegex(ValueError,"fitting-only"): recompute_allocation(frame)

    def test_patient_lesion_and_original_fold_group_crossings_are_rejected(self):
        frame=fitting_example();frame.loc[2,"split_group_id"]="different"
        with self.assertRaisesRegex(ValueError,"patient crosses"): fit_metadata(frame)
        frame=fitting_example();frame.loc[1,"split_group_id"]="different"
        with self.assertRaisesRegex(ValueError,"recorded lesion crosses"): fit_metadata(frame)
        frame=fitting_example();frame.loc[2,"original_fold"]=3
        with self.assertRaisesRegex(ValueError,"crosses original folds"): fit_metadata(frame)

    def test_labels_masks_and_duplicate_content_are_rejected(self):
        changes=(("target",1,"labels"),("diagnosis_label_available",0,"mask"),("diagnosis","UNKNOWN","mask"),
            ("width",0,"resolution"))
        for column,value,message in changes:
            with self.subTest(column=column):
                frame=fitting_example();frame.loc[0,column]=value
                with self.assertRaisesRegex(ValueError,message): fit_metadata(frame)
        frame=fitting_example();frame.loc[1,"sha256"]=frame.loc[0,"sha256"]
        with self.assertRaisesRegex(ValueError,"Duplicate"): fit_metadata(frame)

    def test_unknown_negative_diagnosis_stays_explicit_and_masked(self):
        frame=fitting_example();mask=frame.lesion_id.eq("A-0-L0")
        frame.loc[mask,"diagnosis"]="UNKNOWN";frame.loc[mask,"diagnosis_label_available"]=0
        canonical=fit_metadata(frame)
        self.assertTrue(canonical.loc[canonical.diagnosis.eq("UNKNOWN"),"target"].eq(0).all())

    def test_largest_remainder_quota_and_seeded_schedule_have_exact_known_totals(self):
        np.testing.assert_array_equal(quota([.5,.5],3),[2,1])
        with self.assertRaises(ValueError): quota([.2,.3],4)
        frame,_,weights,p=recompute_allocation(fitting_example())
        for arm,expected in (("control",{("A",0):6,("B",0):12,("A",1):2,("B",1):4}),
                             ("candidate",{("A",0):12,("B",0):6,("A",1):3,("B",1):3})):
            draws=scheduled_indices(frame,p[arm],weights[arm],42,24)
            self.assertEqual(frame.iloc[draws].groupby(["source","target"]).size().to_dict(),expected)
            np.testing.assert_array_equal(draws,scheduled_indices(frame,p[arm],weights[arm],42,24))
            self.assertFalse(np.array_equal(draws,scheduled_indices(frame,p[arm],weights[arm],137,24)))

    def policies(self):
        old={"target":.975,"thresholds":{"control":.14},"scored_labels_used":False,
            "frozen_at":"2026-11-04T22:00:00+00:00"}
        new={**deepcopy(old),"frozen_at":"2026-11-06T23:00:00+00:00",
            "reused_control_scoring_predates_this_policy":True}
        return old,{"completed_at":"2026-11-04T23:00:00+00:00"},new,"2026-11-06T22:00:00+00:00"

    def test_historical_control_requires_disclosure_and_unchanged_threshold(self):
        args=self.policies();self.assertTrue(reused_control_chronology(*args))
        for key,value in (("reused_control_scoring_predates_this_policy",False),("scored_labels_used",True),("target",.95)):
            with self.subTest(key=key):
                old,complete,new,registered=self.policies();new[key]=value
                self.assertFalse(reused_control_chronology(old,complete,new,registered))
        old,complete,new,registered=self.policies();new["thresholds"]["control"]+=.01
        self.assertFalse(reused_control_chronology(old,complete,new,registered))

    def test_control_chronology_cannot_relabel_new_scores_as_preexisting(self):
        old,complete,new,registered=self.policies()
        complete["completed_at"]="2026-11-06T22:00:01+00:00"
        self.assertFalse(reused_control_chronology(old,complete,new,registered))
        old,complete,new,registered=self.policies();new["frozen_at"]="2026-11-06T21:59:59+00:00"
        self.assertFalse(reused_control_chronology(old,complete,new,registered))
        old,complete,new,registered=self.policies();old["frozen_at"]="2026-11-05T00:00:00+00:00"
        self.assertFalse(reused_control_chronology(old,complete,new,registered))

    def test_no_final_verification_of_unfinished_study_or_original_image_access(self):
        with TemporaryDirectory() as directory:
            verifier=SourceVerifier(directory)
            with self.assertRaisesRegex(ValueError,"not complete"): verifier.run()
            with self.assertRaisesRegex(ValueError,"image access"): verifier.digest(Path(directory)/"original.jpg")
            self.assertFalse((Path(directory)/"final_verification.json").exists())

    def test_software_log_hashes_are_retained_and_mutation_is_detected(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);log=root/"checks.log";log.write_text("12 passed\n")
            (root/"software_verification.json").write_text(json.dumps({"checks":[{"passed":True}],
                "logs_sha256":{"checks.log":hashlib.sha256(log.read_bytes()).hexdigest()}}))
            verifier=SourceVerifier(root);verifier.software_evidence()
            self.assertFalse(verifier.issues)
            self.assertIn(log.resolve(),verifier.hashes)
            self.assertIn((root/"software_verification.json").resolve(),verifier.hashes)
            log.write_text("12 failed\n")
            verifier=SourceVerifier(root);verifier.software_evidence()
            self.assertTrue(any("log changed" in x for x in verifier.issues))


if __name__=="__main__": unittest.main()
