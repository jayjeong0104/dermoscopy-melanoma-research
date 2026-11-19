import unittest
import pandas as pd
from evaluate_milk_selection_postdecision import validate_selection, guard, validate_config, validate_cached_plan
from evaluate_siim_diversity_gpu import DIAGNOSES


def fixture():
    return pd.DataFrame([dict(source=s,image_id=f'i{i}',lesion_id=f'l{i}',split_group_id=f'g{i}',
        target=1 if i==0 else 0,diagnosis='MEL' if i==0 else 'NV',diagnosis_label_available=1,
        sha256=f'{i:064x}',image_path=f'/image{i}.jpg',study_role='model_selection',original_fold=2)
        for i,s in enumerate(('HAM10000','BCN20000','DERM12345'))])


class SelectionGuardTests(unittest.TestCase):
    def test_complete_selection_passes(self):
        frame=fixture(); self.assertEqual(len(validate_selection(frame,frame)),3)

    def test_forbidden_roles_rejected(self):
        for role in ('fit','calibration','scored','test','protected','external'):
            frame=fixture(); frame['study_role']=role
            with self.assertRaises(ValueError): validate_selection(frame,frame)

    def test_partial_group_or_changed_label_rejected(self):
        frame=fixture()
        with self.assertRaises(ValueError): validate_selection(frame.iloc[:2],frame)
        changed=frame.copy(); changed.loc[0,'target']=0
        with self.assertRaises(ValueError): validate_selection(changed,frame)

    def test_validation_or_test_fold_rejected(self):
        for fold in (0,1):
            frame=fixture(); frame['original_fold']=fold
            with self.assertRaises(ValueError): validate_selection(frame,frame)

    def test_arbitrary_study_refused_before_read(self):
        with self.assertRaises(ValueError): guard('/unrelated',42)

    def test_wrong_target_or_class_order_refused(self):
        config=dict(binary_target='melanoma', image_size=300, diagnoses=list(DIAGNOSES),
            training_metadata_policy='unknown', mixed_precision_policy='mixed_float16')
        validate_config(config)
        for change in (dict(binary_target='malignant'),dict(diagnoses=list(reversed(DIAGNOSES)))):
            with self.assertRaises(ValueError): validate_config({**config,**change})

    def test_stale_or_cross_arm_diagnostics_refused(self):
        selected=dict(sha256='candidate',stage='finetune')
        bindings=dict(study='frozen')
        plan=dict(decision_input_sha256=bindings,model_sha256='candidate',selected=selected,
            manifest_sha256='manifest',logged_selection_threshold=.3,threshold_refitted=False,
            decision_feedback=False,study_role='model_selection')
        validate_cached_plan(plan,bindings,selected,'manifest',.3)
        for change in (dict(model_sha256='control'),dict(manifest_sha256='other'),
                       dict(logged_selection_threshold=.4),dict(decision_input_sha256={})):
            with self.assertRaises(ValueError): validate_cached_plan({**plan,**change},bindings,selected,'manifest',.3)


if __name__=='__main__': unittest.main()
