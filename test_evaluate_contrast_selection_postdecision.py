import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import evaluate_contrast_selection_postdecision as worker


class ContrastReportingTests(unittest.TestCase):
    def test_all_pilot_strengths_are_reported(self):
        self.assertEqual(worker.arms_for(42),('control','candidate_018','candidate_010'))
        self.assertEqual(worker.arms_for(137),('control','candidate'))
        with self.assertRaises(ValueError):worker.arms_for(99)

    def test_study_scope_fails_before_any_image_read(self):
        with self.assertRaises(ValueError):worker.guard('/unrelated',42)

    def test_selection_only_loader_rejects_protected_roles_and_original_validation(self):
        frame=pd.DataFrame([dict(source=source,image_id=f'i{i}',lesion_id=f'l{i}',split_group_id=f'g{i}',
            target=0,diagnosis='NV',diagnosis_label_available=1,sha256=f'{i:064x}',image_path=f'/image{i}.jpg',
            study_role='model_selection',original_fold=2) for i,source in enumerate(['BCN20000','DERM12345','HAM10000'])])
        worker.validate_selection(frame,frame)
        for key,value in [('study_role','fit'),('study_role','scored'),('study_role','calibration'),('original_fold',1),('source','HIBA')]:
            bad=frame.copy();bad.loc[0,key]=value
            with self.assertRaises(ValueError):worker.validate_selection(bad,frame)

    def test_control_cache_identity_and_logged_threshold_cannot_be_swapped(self):
        with patch.object(worker.fit_audit,'verify_preparation'),patch.object(worker.fit_audit,'verify_inference'):
            with self.assertRaisesRegex(ValueError,'model/threshold mismatch'):
                worker.verify_reusable_control_cache(pd.DataFrame(),{'sha256':'wrong'},worker.fit_audit.THRESHOLD)
            with self.assertRaisesRegex(ValueError,'model/threshold mismatch'):
                worker.verify_reusable_control_cache(pd.DataFrame(),{'sha256':worker.fit_audit.MODEL_SHA},.5)

    def test_cached_plans_bind_checkpoint_threshold_config_and_decision(self):
        selected={'sha256':'abc'};bindings={'decision':'def'}
        plan=dict(decision_input_sha256=bindings,model_sha256='abc',selected=selected,manifest_sha256='ghi',
            logged_selection_threshold=.3,run_config_sha256='config',metadata_schema_sha256='meta',
            threshold_refitted=False,decision_feedback=False,study_role='model_selection',batch_size=4,image_size=300,
            views=1,tensorflow_version=worker.TF_VERSION,keras_version=worker.KERAS_VERSION)
        worker.validate_cached_plan(plan,bindings,selected,'ghi',.3,'config','meta')
        for key,value in [('logged_selection_threshold',.4),('run_config_sha256','other'),('metadata_schema_sha256','other'),
                          ('decision_feedback',True),('model_sha256','other'),('batch_size',2),('views',8)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                worker.validate_cached_plan({**plan,key:value},bindings,selected,'ghi',.3,'config','meta')

    def test_fixed_threshold_metrics_confusion_and_ci_direction(self):
        data=pd.DataFrame([dict(source=source,lesion_id=f'{source}{i}',split_group_id=f'{source}{i}',target=i%2,
            control=.7 if i%2 else .6,candidate_018=.7 if i%2 else .1,candidate_010=.4 if i%2 else .1)
            for source in ['BCN20000','DERM12345','HAM10000'] for i in range(8)])
        thresholds={'control':.5,'candidate_018':.5,'candidate_010':.5}
        result=worker.describe_slices(data,thresholds,repetitions=40,seed=7)
        self.assertEqual(result,worker.describe_slices(data,thresholds,repetitions=40,seed=7))
        metrics=result['ALL']['metrics']
        self.assertEqual(metrics['control']['confusion_matrix'],[[0,12],[0,12]])
        self.assertEqual(metrics['candidate_018']['confusion_matrix'],[[12,0],[0,12]])
        self.assertEqual(metrics['candidate_010']['confusion_matrix'],[[12,0],[12,0]])
        self.assertEqual(result['ALL']['paired_difference_intervals']['candidate_018']['specificity']['lower_95'],1.)
        self.assertEqual(result['ALL']['paired_difference_intervals']['candidate_010']['sensitivity']['upper_95'],-1.)
        self.assertEqual(result['ALL']['paired_difference_intervals']['candidate_018']['false_positive_reduction_fraction']['lower_95'],1.)

    def test_no_control_false_positives_keeps_relative_interval_undefined(self):
        data=pd.DataFrame([dict(source='BCN20000',lesion_id=str(i),split_group_id=str(i),target=i%2,
            control=float(i%2),candidate_018=float(i%2)) for i in range(8)])
        result=worker.describe_slices(data,{'control':.5,'candidate_018':.5},repetitions=20)
        interval=result['ALL']['paired_difference_intervals']['candidate_018']['false_positive_reduction_fraction']
        self.assertIsNone(interval['lower_95']);self.assertEqual(interval['valid_replicates'],0)


if __name__=='__main__':unittest.main()
