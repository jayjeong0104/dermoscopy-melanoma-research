"""Test source/class independence, unchanged conditionals and OOF-only evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import controlled_sampling as sampling
import source_allocation_audit as prior
import source_independence_audit as audit


def fixture():
    rows = []
    for source in ("BCN20000", "DERM12345", "HAM10000"):
        for diagnosis in sorted(audit.COMMON_DIAGNOSES) + ["MEL"]:
            count = (2 if source == "DERM12345" else 3 if source == "HAM10000" else 1) if diagnosis == "MEL" else 1
            for lesion in range(count):
                name = f"{source}_{diagnosis}_{lesion}"
                patient = ("positive_patient" if diagnosis == "MEL" else "negative_patient") if source == "DERM12345" else None
                for photo in range(2 if diagnosis == "BKL" else 1):
                    rows.append({"source":source,"image_id":f"{name}_{photo}","lesion_id":name,
                        "sha256":f"hash_{name}_{photo}","image_path":f"{name}_{photo}.jpg",
                        "split_group_id":f"{source}::{patient or name}","patient_id":patient,
                        "target":int(diagnosis=="MEL"),"diagnosis":diagnosis,"diagnosis_label_available":1,
                        "width":640,"height":480,"study_role":"fit","original_fold":2,
                        "age_approx":55.,"sex":"unknown" if source=="DERM12345" else "male",
                        "anatom_site_general":"unknown" if source=="DERM12345" else "back",
                        "diagnosis_method":"unspecified" if source=="BCN20000" else "histo"})
    return pd.DataFrame(rows)


def oof_fixture(frame):
    canonical = prior.fitting_frame(frame)
    oof = canonical[audit.OOF_KEYS].drop_duplicates().copy()
    groups = {group:i%2 for i,group in enumerate(sorted(oof.split_group_id.unique()))}
    oof["oof_fold"] = oof.split_group_id.map(groups)
    oof["study_role"] = "audit_oof"
    oof["direct_probability"] = np.where(oof.target.eq(1),.9,np.where(oof.source.eq("BCN20000"),.7,.1))
    oof["audit_threshold"] = .5
    oof["prediction"] = (oof.direct_probability>=oof.audit_threshold).astype(int)
    described = oof.copy()
    described["false_positive"] = described.target.eq(0)&described.prediction.eq(1)
    described["false_negative"] = described.target.eq(1)&described.prediction.eq(0)
    return oof,described


class SourceIndependenceAuditTests(unittest.TestCase):
    def test_expected_source_marginal_and_conditionals_preserved(self):
        frame = fixture()
        value = audit.derive_source_independence(frame,96)
        self.assertEqual(value["candidate_source_weights"]["0"],value["candidate_source_weights"]["1"])
        self.assertTrue(all(value["guards"].values()))
        for source in value["control_source_weights"]["0"]:
            expected=.75*value["control_source_weights"]["0"][source]+.25*value["control_source_weights"]["1"][source]
            self.assertAlmostEqual(expected,value["candidate_source_weights"]["0"][source])
        canonical = prior.fitting_frame(frame)
        p0=sampling.expected_probabilities(canonical,value["control_source_weights"])
        p1=sampling.expected_probabilities(canonical,value["candidate_source_weights"])
        for _,group in canonical.groupby(["source","target"]):
            np.testing.assert_allclose(p0[group.index]/p0[group.index].sum(),p1[group.index]/p1[group.index].sum())
        ideal=value["source_label_association"]["candidate_expected_without_integer_rounding"]
        self.assertAlmostEqual(ideal["source_only_roc_auc"],.5)
        self.assertAlmostEqual(ideal["source_only_ap"],.25)
        self.assertAlmostEqual(ideal["mutual_information_bits"],0.)

    def test_actual_stage_counts_use_original_v1_rule_and_report_rounding(self):
        frame=fixture();value=audit.derive_source_independence(frame,24000)
        canonical=prior.fitting_frame(frame)
        for arm in ("control","candidate"):
            policy=sampling.make_policy(frame,value[arm+"_source_weights"],metadata_age_median=55.)
            for stage,spec in policy["stages"].items():
                counts=canonical.iloc[spec["draw_indices"]].groupby(["target","source"]).size().rename("draws").reset_index().to_dict("records")
                self.assertEqual(counts,value["planned_stage_quotas"][arm][stage])
            self.assertEqual(value["planned_schedule_exposure"][arm]["draws"],24000)
        for row in value["expected_source_marginal_preservation"]:
            self.assertEqual(row["actual_draw_difference"],row["candidate_actual_draws"]-row["control_actual_draws"])
        self.assertIn("integer rounding",value["rounding_disclosure"])

    def test_source_only_metrics_are_analytical_sampler_descriptives(self):
        independent=[{"source":s,"target":t,"draws":n} for s in ("A","B") for t,n in ((0,75),(1,25))]
        result=audit.source_label_descriptives(independent)
        self.assertEqual(result["source_only_roc_auc"],.5)
        self.assertEqual(result["source_only_ap"],.25)
        self.assertEqual(result["mutual_information_bits"],0.)
        perfect=[{"source":"A","target":0,"draws":100},{"source":"A","target":1,"draws":0},
                 {"source":"B","target":0,"draws":0},{"source":"B","target":1,"draws":100}]
        result=audit.source_label_descriptives(perfect)
        self.assertEqual(result["source_only_roc_auc"],1.)
        self.assertEqual(result["source_only_ap"],1.)
        self.assertEqual(result["mutual_information_bits"],1.)
        self.assertIn("not held-out model metrics",result["interpretation"])
        for invalid in (independent[:-1],independent+[independent[0]],
                        [dict(r,draws=-1) for r in independent]):
            with self.assertRaises(ValueError): audit.source_label_descriptives(invalid)

    def test_metadata_encoding_and_unspecified_verification_are_disclosed(self):
        value=audit.metadata_description(fixture())
        self.assertEqual(value["mapping_disagreements"],0)
        bcn=next(row for row in value["source_missingness"] if row["source"]=="BCN20000")
        derm=next(row for row in value["source_missingness"] if row["source"]=="DERM12345")
        self.assertEqual(bcn["patient_id_missing_or_unspecified_fraction"],1.)
        self.assertEqual(bcn["diagnosis_method_missing_or_unspecified_fraction"],1.)
        self.assertEqual(derm["sex_missing_or_unspecified_fraction"],1.)
        self.assertIn("not clinical correctness",value["label_caveat"])

    def test_oof_diagnosis_standardization_and_fold_counts(self):
        frame=fixture();oof,described=oof_fixture(frame)
        value=audit.oof_descriptions(frame,oof,described)
        self.assertEqual(set(value["diagnosis_standardization"]["common_diagnoses"]),audit.COMMON_DIAGNOSES)
        for row in value["diagnosis_standardization"]["by_source"]:
            self.assertAlmostEqual(row["standardized_fpr"],1. if row["source"]=="BCN20000" else 0.)
        self.assertEqual(sum(row["recorded_ids"] for row in value["oof_source_fold_diagnosis"]),len(oof))
        self.assertFalse(value["oof_summary"]["new_thresholds_fitted"])
        self.assertFalse(value["oof_summary"]["candidate_weights_use_predictions"])

    def test_oof_wrong_roles_unrelated_ids_and_changed_predictions_rejected(self):
        frame=fixture();oof,described=oof_fixture(frame)
        altered=[]
        bad=oof.copy();bad["study_role"]="scored";altered.append((bad,described))
        bad=oof.copy();bad.loc[0,"lesion_id"]="other";altered.append((bad,described))
        bad=oof.copy();bad.loc[0,"prediction"]=1-int(bad.loc[0,"prediction"]);altered.append((bad,described))
        bad=described.copy();bad.loc[0,"false_positive"]=not bool(bad.loc[0,"false_positive"]);altered.append((oof,bad))
        altered.append((pd.concat([oof,oof.iloc[:1]]),described))
        for a,b in altered:
            with self.assertRaises(ValueError):audit.oof_descriptions(frame,a,b)

    def test_weights_ignore_oof_values_and_preserve_permutation(self):
        frame=fixture()
        expected=audit.derive_source_independence(frame,96)
        actual=audit.derive_source_independence(frame.sample(frac=1.,random_state=6),96)
        self.assertEqual(expected,actual)
        # The allocation API accepts fitting metadata only, not predictions.
        changed=frame.assign(direct_probability=np.arange(len(frame)))
        self.assertEqual(audit.derive_class_independent_source_weights(frame),audit.derive_class_independent_source_weights(changed))

    def test_nonfitting_rows_bad_folds_and_group_crossings_fail_closed(self):
        frame=fixture()
        invalid=[frame.assign(study_role="scored"),frame.assign(original_fold=1),frame.assign(original_fold=0)]
        bad=frame.copy();bad.loc[0,"target"]=1;invalid.append(bad)
        derm=frame.index[frame.source.eq("DERM12345")][0]
        bad=frame.copy();bad.loc[derm,"split_group_id"]="crossing";invalid.append(bad)
        for value in invalid:
            with self.assertRaises(ValueError):audit.derive_source_independence(value,96)

    def test_completed_artifacts_bind_oof_and_preserve_existing_outputs(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root=Path(directory);original=root/"old_oof";original.mkdir()
            frame=fixture();manifest=root/"manifest.csv";frame.to_csv(manifest,index=False)
            oof,described=oof_fixture(frame)
            oof.to_csv(original/"oof_predictions.csv",index=False)
            described.to_csv(original/"audited_lesions.csv",index=False)
            (original/"audit_report.json").write_text(json.dumps({"labels_modified":False,"image_files_modified":False,"outer_validation_or_test_used":False}))
            old={"status":"complete","input_sha256":{"oof_predictions.csv":prior.sha256_file(original/"oof_predictions.csv")},
                "outputs_sha256":{name:prior.sha256_file(original/name) for name in ("audited_lesions.csv","audit_report.json")}}
            (original/"audit_complete.json").write_text(json.dumps(old))
            complete=audit.audit_files(manifest,original,root/"new_audit")
            self.assertTrue(complete["historical_fitting_oof_predictions_read"])
            self.assertTrue(complete["model_outputs_read"])
            self.assertFalse(complete["selection_calibration_or_scoring_predictions_read"])
            for name,sha in complete["outputs_sha256"].items():
                self.assertEqual(prior.sha256_file(root/"new_audit"/name),sha)
            with self.assertRaises(FileExistsError):audit.audit_files(manifest,original,root/"new_audit")
            (original/"audited_lesions.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError,"binding"):
                audit.audit_files(manifest,original,root/"another_audit")


if __name__ == "__main__":
    unittest.main()
