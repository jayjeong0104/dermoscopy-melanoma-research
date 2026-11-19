"""Independent bounds, fixed-plan serialization, matched exposure and BCN gates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import verify_bcn_border_study as check
from controlled_sampling import canonical_frame,derive_base_source_weights,make_policy
from test_positive_tail_study import fitting_frame
from bcn_border_preprocessing import recipe_config

class BorderVerifierTests(unittest.TestCase):
    def setUp(self):
        scratch=check.ROOT/"artifacts/test_scratch";scratch.mkdir(parents=True,exist_ok=True)
        self.temp=TemporaryDirectory(dir=scratch);self.output=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_plan_fingerprint_matches_producer_not_compact_policy_hash(self):
        plan={"source":"BCN","rule":{"threshold":20,"padding":.02},"labels":[0,1]}
        expected=hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.assertEqual(check.plan_fingerprint(plan),expected)
        self.assertNotEqual(expected,check.object_sha(plan))

    def test_historical_report_binds_the_original_plan(self):
        study = check.ROOT / "artifacts/positive_tail_20261106"
        if not study.is_dir():
            self.skipTest("Requires the local positive-tail study plan and scored report.")
        old=check.read(study/"experiment_plan.json")
        report=check.read(study/"seed_42/report.json")
        self.assertEqual(report["plan_fingerprint"],check.plan_fingerprint(old))
        old["hypothesis"]+=" changed"
        self.assertNotEqual(report["plan_fingerprint"],check.plan_fingerprint(old))

    def test_bounds_preserve_support_and_two_percent_padding_with_cap(self):
        self.assertEqual(check.independent_trim_box(100,200,(30,60,70,140)),(10,20,80,160))
        self.assertEqual(check.independent_trim_box(100,200,(10,20,90,180)),(8,16,84,168))
        self.assertEqual(check.independent_trim_box(100,200,(2,4,98,196)),(0,0,100,200))
        self.assertEqual(check.independent_trim_box(100,200,None),(0,0,100,200))
        self.assertEqual(check.independent_trim_box(100,200,(0,0,100,200)),(0,0,100,200))
        with self.assertRaises(ValueError):check.independent_trim_box(0,200,None)
        with self.assertRaises(ValueError):check.independent_trim_box(100,200,(-1,0,100,200))

    def test_bcn_gate_is_strict_and_cannot_be_hidden_by_aggregate_gain(self):
        data={"control":{"by_source":{"BCN20000":{"specificity":.2}}},"candidate":{"by_source":{"BCN20000":{"specificity":.2}}}}
        self.assertFalse(check.bcn_gate(data))
        data["candidate"]["by_source"]["BCN20000"]["specificity"]=.3
        self.assertTrue(check.bcn_gate(data))
        data["candidate"]["by_source"]["BCN20000"]["specificity"]=.1
        self.assertFalse(check.bcn_gate(data))

    def test_candidate_recipe_requires_exact_metadata_and_hashes(self):
        verifier=check.BCNBorderVerifier(self.output);verifier.border_recipe(recipe_config(),"candidate")
        self.assertEqual(verifier.issues,[])
        altered=recipe_config();altered["border_policy"]["dark_rgb_max"]=21
        verifier.border_recipe(altered,"candidate")
        self.assertIn("Candidate border rule differs.",verifier.issues)
        verifier=check.BCNBorderVerifier(self.output);altered=recipe_config();altered["border_preprocessing_sha256"]="0"*64
        verifier.border_recipe(altered,"candidate")
        self.assertTrue(any("implementation changed" in x for x in verifier.issues))

    def test_control_cannot_gain_candidate_preprocessing(self):
        verifier=check.BCNBorderVerifier(self.output);verifier.border_recipe({},"control")
        self.assertEqual(verifier.issues,[])
        verifier.border_recipe(recipe_config(),"control")
        self.assertIn("Control preprocessing changed.",verifier.issues)

    def test_only_derived_contact_sheets_may_be_hashed(self):
        audit=self.output/"audit";audit.mkdir()
        path=audit/"context_sheet_4.png";path.write_bytes(b"derived fixture")
        verifier=check.BCNBorderVerifier(self.output)
        self.assertEqual(verifier.digest(path),hashlib.sha256(b"derived fixture").hexdigest())
        with self.assertRaisesRegex(ValueError,"original image"):verifier.digest(audit/"arbitrary.png")
        with self.assertRaisesRegex(ValueError,"original image"):verifier.digest(self.output/"context_sheet_4.png")

    def sampling_fixture(self):
        fitting=fitting_frame();frame,_,allocations,masses=check.recompute_allocation(fitting)
        weights=allocations["control"]
        policy=make_policy(fitting,derive_base_source_weights(fitting),seed=42,metadata_age_median=55.)
        (self.output/"policies").mkdir()
        training={}
        for arm in ("control","candidate"):
            (self.output/"policies"/f"{arm}_42.json").write_text(json.dumps(policy),encoding="utf-8")
            run=self.output/arm;run.mkdir();training[arm]={"run":run}
            draws=np.concatenate([policy["stages"][s]["draw_indices"] for s in ("head","finetune")])
            rows=frame.iloc[draws]
            counts=rows.groupby(["source","target"]).size().rename("draws").reset_index().to_dict("records")
            (run/"sampling_exposure_consumed.json").write_text(json.dumps({"draws":24000,"class_source":counts}),encoding="utf-8")
        return frame,weights,{"control":masses["control"],"candidate":masses["control"]},training,policy

    def test_original_policies_reconstruct_all_draws_and_consumed_exposure(self):
        frame,weights,p,training,_=self.sampling_fixture();verifier=check.BCNBorderVerifier(self.output)
        verifier.sampling(42,frame,weights,p,training);self.assertEqual(verifier.issues,[])

    def test_changed_draw_is_rejected_even_if_source_class_counts_match(self):
        frame,weights,p,training,policy=self.sampling_fixture()
        index=policy["stages"]["head"]["draw_indices"][0];original=frame.iloc[index]
        replacement=int(frame.index[frame.source.eq(original.source)&frame.target.eq(original.target)&frame.image_id.ne(original.image_id)][0])
        policy["stages"]["head"]["draw_indices"][0]=replacement
        policy["content_sha256"]=check.object_sha({k:v for k,v in policy.items() if k!="content_sha256"})
        (self.output/"policies/candidate_42.json").write_text(json.dumps(policy),encoding="utf-8")
        verifier=check.BCNBorderVerifier(self.output);verifier.sampling(42,frame,weights,p,training)
        self.assertTrue(any("changed sampling" in x for x in verifier.issues))
        self.assertTrue(any("draw sequence differs" in x for x in verifier.issues))

    def test_additional_bcn_gate_cannot_be_waived_after_original_pass(self):
        data={"control":{"by_source":{"BCN20000":{"specificity":.2}}},"candidate":{"by_source":{"BCN20000":{"specificity":.1}}}}
        report={"comparisons":{"control":{"passed":True},"natural_reference":{"passed":True}},
            "original_primary_gates_passed":True,"bcn_specificity_strictly_higher_vs_control":False,"pilot_success":False}
        verifier=check.BCNBorderVerifier(self.output)
        with patch.object(check.PositiveTailVerifier,"score_pair",return_value={"pilot_success":True,"scoring":data}):
            result=verifier.score_pair(42,{}, {},report)
        self.assertFalse(result["pilot_success"]);self.assertEqual(verifier.issues,[])
        report["pilot_success"]=True
        with patch.object(check.PositiveTailVerifier,"score_pair",return_value={"pilot_success":True,"scoring":data}):
            verifier.score_pair(42,{}, {},report)
        self.assertIn("Joint BCN acceptance differs.",verifier.issues)

if __name__=="__main__":unittest.main()

