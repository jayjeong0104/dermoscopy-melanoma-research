"""Adversarial evidence checks for the prospectively bounded budget extension."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from verify_budget_extension_study import (BudgetVerifier, extension_schedule, selection_gate,
    fallback_trigger, validate_callback_policy, validate_extension_policy)
from verify_source_allocation_study import recompute_allocation,object_sha,META,scheduled_indices
from verify_controlled_error_study import point_metrics


def fixture():
    rows=[]
    for source,target,count,patient in (("A",0,2,"AN"),("B",0,2,None),("A",1,1,"AP"),("B",1,1,None)):
        for index in range(count):
            name=f"{source}-{target}-{index}"
            rows.append({"source":source,"image_id":name,"lesion_id":name,"target":target,"patient_id":patient,
                "split_group_id":patient or name,"diagnosis":"MEL" if target else "NV","diagnosis_label_available":1,
                "sha256":name,"image_path":name+".jpg","width":600,"height":450,"original_fold":2,"study_role":"fit"})
    frame,_,weights,p=recompute_allocation(pd.DataFrame(rows));weights,p=weights["control"],p["control"]
    arrays=extension_schedule(frame,p,weights,42)
    short={"version":1,"kind":"source_class_patient_lesion_photo","positive_fraction":.25,
        "source_probabilities_given_class":weights,"metadata_sha256":object_sha(frame[list(META)].to_dict("records")),
        "metadata_age_median":50.,"images":frame[["source","image_id"]].assign(expected_probability=p).to_dict("records"),
        "stages":{"head":{"epochs":2,"steps_per_epoch":1000,"batch_size":4,"seed":42,"draw_indices":arrays["head"].tolist()},
            "finetune":{"epochs":4,"steps_per_epoch":1000,"batch_size":4,"seed":1000045,"draw_indices":arrays["prefix"].tolist()}}}
    rehash(short)
    long=deepcopy(short);long.update(version=3,kind="control_budget_extension",
        original_policy_content_sha256=short["content_sha256"],original_finetune_draws=16000,
        base_finetune_prefix_sha256=object_sha(arrays["prefix"].tolist()),appended_seed=2000048,appended_draws=32000,
        appended_draw_indices_sha256=object_sha(arrays["append"].tolist()))
    long["stages"]["finetune"]["epochs"]=12
    long["stages"]["finetune"]["draw_indices"]=np.r_[arrays["prefix"],arrays["append"]].tolist()
    rehash(long)
    return frame,weights,p,short,long


def rehash(policy):
    policy["content_sha256"]=object_sha({k:v for k,v in policy.items() if k!="content_sha256"})


def callbacks(fine_epochs):
    return {"version":1,"kind":"original_plateau_patience_with_bounded_training","stages":{
        stage:{"stage":stage,"monitor":"val_operating_score","mode":"max","plateau_patience":plateau,
            "plateau_factor":.4,"minimum_learning_rate":1e-7,"early_stopping_patience":stopping,"budget_observer_unchanged":True}
        for stage,plateau,stopping in (("head",1,3),("finetune",2,12 if fine_epochs==12 else 5))}}


class BudgetExtensionVerifierTests(unittest.TestCase):
    def test_valid_extension_keeps_original_prefix_and_exact_class_budgets(self):
        frame,weights,p,short,long=fixture();arrays=validate_extension_policy(frame,weights,p,short,long,42)
        self.assertEqual([len(arrays[x]) for x in ("head","prefix","append")],[8000,16000,32000])
        for draws in arrays.values():self.assertEqual(int(frame.iloc[draws].target.sum()),len(draws)//4)
        self.assertEqual(long["stages"]["head"],short["stages"]["head"])
        self.assertEqual(long["stages"]["finetune"]["draw_indices"][:16000],short["stages"]["finetune"]["draw_indices"])

    def test_recreating_whole_long_stage_is_not_a_valid_prefix_extension(self):
        frame,weights,p,short,long=fixture()
        long["stages"]["finetune"]["draw_indices"]=scheduled_indices(frame,p,weights,1000045,48000).tolist();rehash(long)
        with self.assertRaisesRegex(ValueError,"prefix changed"):validate_extension_policy(frame,weights,p,short,long,42)

    def test_prefix_permutation_is_detected_even_with_unchanged_counts(self):
        frame,weights,p,short,long=fixture();draws=long["stages"]["finetune"]["draw_indices"]
        index=next(i for i in range(1,16000) if draws[i]!=draws[0]);draws[0],draws[index]=draws[index],draws[0];rehash(long)
        with self.assertRaisesRegex(ValueError,"prefix changed"):validate_extension_policy(frame,weights,p,short,long,42)

    def test_append_rng_provenance_and_hash_are_checked(self):
        for field,value in (("appended_seed",123),("appended_draws",16000),("appended_draw_indices_sha256","0"*64),
                ("original_policy_content_sha256","0"*64)):
            with self.subTest(field=field):
                frame,weights,p,short,long=fixture();long[field]=value;rehash(long)
                with self.assertRaises(ValueError):validate_extension_policy(frame,weights,p,short,long,42)

    def test_long_budget_cannot_change_sampling_or_metadata(self):
        for field,value in (("positive_fraction",.5),("metadata_age_median",51.),("metadata_sha256","0"*64)):
            with self.subTest(field=field):
                frame,weights,p,short,long=fixture();long[field]=value;rehash(long)
                with self.assertRaises(ValueError):validate_extension_policy(frame,weights,p,short,long,42)
        frame,weights,p,short,long=fixture();long["source_probabilities_given_class"]["0"]={"A":.5,"B":.5};rehash(long)
        with self.assertRaisesRegex(ValueError,"source probabilities"):validate_extension_policy(frame,weights,p,short,long,42)

    def test_fine_epoch_extension_does_not_silently_extend_lr_plateau_patience(self):
        for fine in (4,12):self.assertEqual(validate_callback_policy(callbacks(fine),fine),callbacks(fine))
        changed=callbacks(12);changed["stages"]["finetune"]["plateau_patience"]=6
        with self.assertRaisesRegex(ValueError,"LR schedule"):validate_callback_policy(changed,12)
        changed=callbacks(12);changed["stages"]["finetune"]["early_stopping_patience"]=5
        with self.assertRaises(ValueError):validate_callback_policy(changed,12)

    def test_inner_gate_requires_strict_improvement_at_new_fine_epoch(self):
        control={"score":.65,"stage":"finetune","epoch_one_based":3}
        candidate={"score":.66,"stage":"finetune","epoch_one_based":5}
        self.assertTrue(selection_gate(control,candidate))
        for update in ({"score":.65},{"score":.64},{"score":float('nan')},{"stage":"head"},{"epoch_one_based":4},{"epoch_one_based":13}):
            self.assertFalse(selection_gate(control,{**candidate,**update}))

    def outcome(self,misses=0,passed=True):
        y=np.r_[np.ones(100),np.zeros(100)]
        control=point_metrics(y,np.r_[np.ones(100),np.ones(50),np.zeros(50)],.5)
        candidate=point_metrics(y,np.r_[np.ones(100-misses),np.zeros(misses),np.ones(20),np.zeros(80)],.5)
        wrap=lambda x:{"metrics":x,"by_source":{"A":x}}
        return {"pilot_success":passed,"scoring":{"control":wrap(control),"candidate":wrap(candidate),"natural_reference":wrap(control)}}

    def test_passing_first_pilot_never_authorizes_fallback_despite_later_failure(self):
        report=self.outcome();report["robust_development_success"]=False
        self.assertFalse(fallback_trigger(report))
        report["pilot_success"]=False
        with self.assertRaisesRegex(ValueError,"decision differs"):fallback_trigger(report)

    def test_first_pilot_extra_misses_fail_original_rules_and_authorize_only_fixed_fallback(self):
        self.assertTrue(fallback_trigger(self.outcome(misses=3,passed=False)))

    def test_no_final_verification_without_completion_and_no_image_access(self):
        with TemporaryDirectory() as directory:
            verifier=BudgetVerifier(directory)
            with self.assertRaisesRegex(ValueError,"not complete"):verifier.run()
            with self.assertRaisesRegex(ValueError,"image access"):verifier.digest(Path(directory)/"original.jpg")


if __name__=="__main__":unittest.main()
