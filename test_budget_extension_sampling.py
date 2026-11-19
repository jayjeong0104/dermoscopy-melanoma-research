"""Verify exact prefix preservation and immutable fixed-budget continuation."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import budget_extension_sampling as extended
import controlled_sampling as original
from test_source_allocation_audit import fixture


class BudgetExtensionSamplingTests(unittest.TestCase):
    def setUp(self):
        self.frame = fixture()
        self.weights = original.derive_base_source_weights(self.frame)
        self.base = original.make_policy(self.frame, self.weights, metadata_age_median=55.)
        self.policy = extended.make_extended_policy(self.frame, self.weights, metadata_age_median=55.)

    def test_exact_original_head_and_four_fine_epoch_prefix(self):
        self.assertEqual(self.policy["stages"]["head"], self.base["stages"]["head"])
        fine = self.policy["stages"]["finetune"]
        self.assertEqual(fine["epochs"], 12)
        self.assertEqual(len(fine["draw_indices"]), 48000)
        self.assertEqual(fine["draw_indices"][:16000], self.base["stages"]["finetune"]["draw_indices"])
        self.assertEqual(self.policy["original_policy_content_sha256"], self.base["content_sha256"])
        self.assertEqual(self.policy["base_finetune_prefix_sha256"], original.digest(fine["draw_indices"][:16000]))
        self.assertEqual(self.policy["appended_seed"], 42 + 2_000_006)
        self.assertEqual(self.policy["appended_draws"], 32000)
        self.assertEqual(self.policy["appended_draw_indices_sha256"], original.digest(fine["draw_indices"][16000:]))
        self.assertEqual(self.policy["images"], self.base["images"])
        self.assertEqual(self.policy["source_probabilities_given_class"], self.base["source_probabilities_given_class"])

    def test_appended_draws_use_original_sampler_with_separate_block_quotas(self):
        canonical = original.canonical_frame(self.frame)
        probability = original.expected_probabilities(canonical, self.weights)
        expected = original.stage_draws(canonical, probability, self.weights, 42 + 2_000_006, 32000)
        np.testing.assert_array_equal(expected, self.policy["stages"]["finetune"]["draw_indices"][16000:])
        for draws in (self.policy["stages"]["head"]["draw_indices"],
                      self.policy["stages"]["finetune"]["draw_indices"][:16000],
                      self.policy["stages"]["finetune"]["draw_indices"][16000:]):
            selected = canonical.iloc[draws]
            self.assertEqual(int(selected.target.sum()), len(selected)//4)
            for target, group in selected.groupby("target"):
                sources = sorted(self.weights[str(target)])
                wanted = original._quotas(np.array([self.weights[str(target)][source] for source in sources]), len(group))
                self.assertEqual([int(group.source.eq(source).sum()) for source in sources], wanted.tolist())

    def test_original_24k_consumed_exposure_is_exact_and_extension_has_56k(self):
        old = original.exposure_report(self.frame, self.base, {"head":2,"finetune":4})
        prefix = extended.exposure_report(self.frame, self.policy, {"head":2,"finetune":4})
        self.assertEqual(prefix, old)
        self.assertEqual(extended.exposure_report(self.frame, self.policy)["draws"], 56000)
        budget = extended.stage_budget_evidence(self.policy,"finetune",12000,2999,4)
        self.assertEqual(budget["image_draws"],48000)
        self.assertEqual(budget["nominal_optimizer_updates"],3000)
        self.assertEqual(budget["optimizer_update_shortfall"],1)

    def test_load_v1_delegates_and_v3_aligns_reordered_rows_for_resume(self):
        shuffled = self.frame.sample(frac=1., random_state=15).reset_index(drop=True)
        canonical = original.canonical_frame(self.frame)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory)/"policy.json"
            for policy in (self.base,self.policy):
                path.write_text(json.dumps(policy))
                loaded,aligned = extended.load_policy(path,shuffled)
                self.assertEqual(loaded,policy)
                for stage,spec in policy["stages"].items():
                    np.testing.assert_array_equal(shuffled.iloc[aligned[stage]].image_id,
                        canonical.iloc[spec["draw_indices"]].image_id)
            rest = extended.remaining_draws(loaded,aligned,"finetune",4)
            self.assertEqual(len(rest),32000)
            np.testing.assert_array_equal(shuffled.iloc[rest].image_id,
                canonical.iloc[self.policy["stages"]["finetune"]["draw_indices"][16000:]].image_id)
            self.assertEqual(len(extended.remaining_draws(loaded,aligned,"finetune",12)),0)
            with self.assertRaises(ValueError): extended.remaining_draws(loaded,aligned,"finetune",13)

    def test_tampering_even_with_updated_outer_hash_is_rejected(self):
        bads=[]
        for offset in (0,16000,47999):
            bad=copy.deepcopy(self.policy)
            draws=bad["stages"]["finetune"]["draw_indices"]
            draws[offset]=(draws[offset]+1)%len(self.frame)
            bads.append(bad)
        for field,value in (("appended_seed",123),("original_policy_content_sha256","changed"),
                            ("original_finetune_draws",12000),("appended_draws",28000)):
            bad=copy.deepcopy(self.policy);bad[field]=value;bads.append(bad)
        bad=copy.deepcopy(self.policy);bad["stages"]["finetune"]["epochs"]=13;bads.append(bad)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path=Path(directory)/"policy.json"
            for bad in bads:
                bad["content_sha256"]=original.digest({key:value for key,value in bad.items() if key!="content_sha256"})
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):extended.load_policy(path,self.frame)
            bad=copy.deepcopy(self.policy);bad["content_sha256"]="bad";path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,"hash mismatch"):extended.load_policy(path,self.frame)

    def test_arbitrary_weights_or_budget_searches_are_rejected(self):
        weights=copy.deepcopy(self.weights)
        sources=sorted(weights["0"])
        weights["0"][sources[0]]+=.01;weights["0"][sources[1]]-=.01
        with self.assertRaisesRegex(ValueError,"original.*control source weights"):
            extended.make_extended_policy(self.frame,weights,metadata_age_median=55.)
        for name,value in (("head_epochs",3),("fine_tune_epochs",4),("fine_tune_epochs",13),
                           ("steps_per_epoch",2000),("batch_size",8),("head_epochs",True)):
            with self.assertRaisesRegex(ValueError,"fixed"):
                extended.make_budget_policy(self.frame,self.weights,metadata_age_median=55.,**{name:value})
        self.assertEqual(extended.make_policy(self.frame,self.weights,metadata_age_median=55.),self.policy)

    def test_role_fold_and_identity_changes_fail_closed(self):
        for frame in (self.frame.assign(study_role="model_selection"),self.frame.assign(study_role="scored"),
                      self.frame.assign(original_fold=0),self.frame.assign(original_fold=1)):
            with self.assertRaises(ValueError):extended.make_extended_policy(frame,self.weights,metadata_age_median=55.)
        frame=self.frame.copy();frame.loc[0,"split_group_id"]="changed"
        with self.assertRaises(ValueError):extended.make_extended_policy(frame,self.weights,metadata_age_median=55.)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path=Path(directory)/"policy.json";path.write_text(json.dumps(self.policy))
            for name,value in (("sha256","changed"),("width",800),("patient_id","changed")):
                frame=self.frame.copy();frame.loc[0,name]=value
                with self.assertRaises(ValueError):extended.load_policy(path,frame)

    def test_reordering_is_deterministic_and_matched_seeds_have_separate_extensions(self):
        self.assertEqual(self.policy,extended.make_extended_policy(self.frame.sample(frac=1.,random_state=3),
            self.weights,metadata_age_median=55.))
        for seed in (137,314):
            policy=extended.make_extended_policy(self.frame,self.weights,seed=seed,metadata_age_median=55.)
            base=original.make_policy(self.frame,self.weights,seed=seed,metadata_age_median=55.)
            self.assertEqual(policy["stages"]["finetune"]["draw_indices"][:16000],base["stages"]["finetune"]["draw_indices"])
            self.assertEqual(policy["appended_seed"],seed+2_000_006)
            self.assertNotEqual(policy["stages"]["finetune"]["draw_indices"][16000:],self.policy["stages"]["finetune"]["draw_indices"][16000:])

    def test_existing_sampling_apis_delegate_without_reimplementation(self):
        for name in ("remaining_draws","exposure_report","stage_budget_evidence","initial_model_fingerprint",
                     "canonical_frame","digest","METADATA_COLUMNS"):
            self.assertIs(getattr(extended,name),getattr(original,name))
        with self.assertRaises(AttributeError):getattr(extended,"unknown_sampling_api")


if __name__=="__main__":
    unittest.main()
