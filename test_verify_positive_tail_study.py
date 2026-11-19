"""Adversarial tests for independently verified positive-only group emphasis."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from verify_positive_tail_study import (PositiveTailVerifier,reconstruct_tail,positive_schedule,
    validate_positive_policy,selection_gate,object_sha,META)


def rehash(policy):
    policy["content_sha256"]=object_sha({k:v for k,v in policy.items() if k!="content_sha256"})


def fixture():
    rows=[];scores=[]
    for source in ("A","B"):
        for fold in (0,1):
            for target,n in ((0,3),(1,6)):
                for unit in range(n):
                    group=f"{source}-{fold}-{target}-{unit}"
                    for lesion in range(2 if target and unit==0 else 1):
                        name=f"{group}-L{lesion}"
                        for photo in range(3 if target and unit==0 else 1):
                            image=f"{name}-I{photo}"
                            rows.append({"source":source,"image_id":image,"lesion_id":name,"target":target,
                                "patient_id":group,"split_group_id":group,"diagnosis":"MEL" if target else "NV",
                                "diagnosis_label_available":1,"sha256":image,"image_path":image+".jpg",
                                "width":600,"height":450,"original_fold":2,"study_role":"fit"})
                        scores.append({"source":source,"lesion_id":name,"split_group_id":group,"target":target,
                            "diagnosis":"MEL" if target else "NV","diagnosis_label_available":1,
                            "direct_probability":.05 if unit==0 else .4+.05*unit,"oof_fold":fold,"study_role":"audit_oof"})
    fitting,oof=pd.DataFrame(rows),pd.DataFrame(scores)
    frame,groups,weights,probabilities=reconstruct_tail(fitting,oof)
    control={"version":1,"kind":"source_class_patient_lesion_photo","positive_fraction":.25,
        "source_probabilities_given_class":weights,"metadata_sha256":object_sha(frame[list(META)].to_dict("records")),
        "metadata_age_median":50.,"images":frame[["source","image_id"]].assign(expected_probability=probabilities["control"]).to_dict("records"),"stages":{}}
    for stage,epochs,seed in (("head",2,42),("finetune",4,1000045)):
        old,_=positive_schedule(frame,probabilities["control"],probabilities["candidate"],weights,seed,epochs*4000)
        control["stages"][stage]={"epochs":epochs,"steps_per_epoch":1000,"batch_size":4,"seed":seed,"draw_indices":old.tolist()}
    rehash(control)
    candidate=deepcopy(control);records=groups[["source","split_group_id","group_weight"]].to_dict("records")
    candidate.update(version=4,kind="positive_tail_group_v1",base_policy_content_sha256=control["content_sha256"],
        draw_coupling="common_random_numbers_original_v1",positive_group_weights=records,positive_group_weights_sha256=object_sha(records))
    candidate["images"]=frame[["source","image_id"]].assign(expected_probability=probabilities["candidate"]).to_dict("records")
    for stage,spec in candidate["stages"].items():
        old,new=positive_schedule(frame,probabilities["control"],probabilities["candidate"],weights,spec["seed"],len(spec["draw_indices"]))
        positions=np.flatnonzero(frame.target.to_numpy()[old]==0)
        spec.update(draw_indices=new.tolist(),
            original_negative_indices_sha256=object_sha(old[positions].tolist()),
            original_negative_positions_sha256=object_sha(positions.tolist()))
    rehash(candidate)
    return fitting,oof,frame,groups,weights,probabilities,control,candidate


class PositiveTailVerifierTests(unittest.TestCase):
    def test_hardness_averages_positive_ids_not_photos_and_caps_groups(self):
        _,_,frame,groups,_,p,_,_=fixture()
        self.assertEqual(len(groups),24);self.assertEqual(int(groups.group_weight.eq(2).sum()),4)
        selected=groups.loc[groups.group_weight.eq(2)]
        self.assertTrue(selected.split_group_id.str.endswith("-0").all())
        self.assertTrue(selected.positive_ids.eq(2).all())
        self.assertTrue(np.allclose(selected.hardness,-np.log(.05)))
        negative=frame.target.eq(0)
        self.assertTrue(np.array_equal(p["candidate"][negative],p["control"][negative]))
        self.assertLessEqual(float(np.max(p["candidate"]/p["control"])),2.)
        self.assertAlmostEqual(float(p["candidate"][~negative].sum()),.25)

    def test_identical_scores_use_deterministic_group_identity_tie_break(self):
        fitting,oof,*_=fixture();oof.loc[oof.target.eq(1),"direct_probability"]=.5
        _,groups,_,_=reconstruct_tail(fitting,oof)
        self.assertTrue(groups.loc[groups.group_weight.eq(2),"split_group_id"].str.endswith("-0").all())

    def test_protected_roles_invalid_probabilities_and_duplicate_predictions_rejected(self):
        fitting,oof,*_=fixture()
        for mutate in (lambda d:d.assign(study_role="scored"),lambda d:pd.concat([d,d.iloc[[0]]]),
                lambda d:d.assign(direct_probability=np.nan),lambda d:d.assign(direct_probability=1.01)):
            with self.subTest(mutate=mutate),self.assertRaises((ValueError,AssertionError)):
                reconstruct_tail(fitting,mutate(oof.copy()))
        with self.assertRaises(ValueError):reconstruct_tail(fitting.assign(original_fold=1),oof)

    def test_group_cannot_cross_oof_folds_or_patient_units(self):
        fitting,oof,*_=fixture();group=oof.loc[oof.target.eq(1),"split_group_id"].iloc[0]
        index=oof.index[oof.split_group_id.eq(group)][0];oof.loc[index,"oof_fold"]=1
        with self.assertRaisesRegex(ValueError,"crosses OOF"):reconstruct_tail(fitting,oof)
        fitting,oof,*_=fixture();fitting.loc[fitting.index[fitting.target.eq(1)][0],"patient_id"]="different"
        with self.assertRaises(ValueError):reconstruct_tail(fitting,oof)

    def test_full_schedule_preserves_exact_negative_draws_and_source_positions(self):
        _,_,frame,g,w,p,c,a=fixture();arrays=validate_positive_policy(frame,g,w,p,c,a,42)
        for stage in ("head","finetune"):
            old,new=arrays["control"][stage],arrays["candidate"][stage]
            negative=frame.target.to_numpy()[old]==0
            self.assertTrue(np.array_equal(old[negative],new[negative]))
            self.assertTrue(np.array_equal(frame.source.to_numpy()[old],frame.source.to_numpy()[new]))
            self.assertEqual(int(frame.target.iloc[new].sum()),len(new)//4)

    def test_same_class_negative_permutation_cannot_pass(self):
        _,_,frame,g,w,p,c,a=fixture();draws=a["stages"]["head"]["draw_indices"]
        positions=[i for i,x in enumerate(draws) if frame.iloc[x].target==0]
        first=positions[0];second=next(i for i in positions if draws[i]!=draws[first])
        draws[first],draws[second]=draws[second],draws[first];rehash(a)
        with self.assertRaisesRegex(ValueError,"draw order"):validate_positive_policy(frame,g,w,p,c,a,42)

    def test_all_one_weights_null_intervention_preserves_entire_schedule(self):
        _,_,frame,_,weights,p,_,_=fixture()
        for seed,n in ((42,8000),(1000045,16000)):
            old,new=positive_schedule(frame,p["control"],p["control"].copy(),weights,seed,n)
            self.assertTrue(np.array_equal(old,new))

    def test_candidate_cannot_change_source_mass_metadata_seed_or_budget(self):
        for field,value in (("positive_fraction",.5),("metadata_age_median",51.),("draw_coupling","independent_rng"),
                ("base_policy_content_sha256","0"*64)):
            _,_,frame,g,w,p,c,a=fixture();a[field]=value;rehash(a)
            with self.subTest(field=field),self.assertRaises(ValueError):validate_positive_policy(frame,g,w,p,c,a,42)
        _,_,frame,g,w,p,c,a=fixture();a["stages"]["finetune"]["epochs"]=12;rehash(a)
        with self.assertRaises(ValueError):validate_positive_policy(frame,g,w,p,c,a,42)

    def test_extra_selected_group_or_reweighted_negatives_rejected(self):
        _,_,frame,g,w,p,c,a=fixture();a["positive_group_weights"][1]["group_weight"]=2.
        a["positive_group_weights_sha256"]=object_sha(a["positive_group_weights"]);rehash(a)
        with self.assertRaisesRegex(ValueError,"ranked OOF"):validate_positive_policy(frame,g,w,p,c,a,42)
        _,_,frame,g,w,p,c,a=fixture();a["images"][0]["expected_probability"]*=2;rehash(a)
        with self.assertRaisesRegex(ValueError,"probabilities"):validate_positive_policy(frame,g,w,p,c,a,42)

    def test_inner_gate_is_strict_finite_without_late_epoch_requirement(self):
        control={"score":.65}
        self.assertTrue(selection_gate(control,{"score":.66,"stage":"head","epoch_one_based":1}))
        for score in (.65,.64,float("nan"),float("inf")):
            self.assertFalse(selection_gate(control,{"score":score}))

    def test_incomplete_study_and_image_hashing_are_rejected(self):
        with TemporaryDirectory() as directory:
            verifier=PositiveTailVerifier(directory)
            with self.assertRaisesRegex(ValueError,"not complete"):verifier.run()
            with self.assertRaisesRegex(ValueError,"original image"):verifier.digest(Path(directory)/"lesion.jpg")


if __name__=="__main__":unittest.main()
