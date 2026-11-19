import unittest
from copy import deepcopy
from write_fit_contrast_report import fit_metric_map,fit_gap_text,interval_text,metric_table,validate_bundle,fingerprint


class FitContrastReportTests(unittest.TestCase):
    def test_diagnostic_metric_names_counts_and_accuracy_mapping(self):
        raw=dict(rows=20,confusion_matrix=[[9,3],[2,6]],sensitivity=.75,specificity=.75,
            average_precision=.41,ROC_AUC=.87)
        result=fit_metric_map(raw)
        self.assertEqual(result['precision'],2/3);self.assertEqual(result['accuracy'],.75)
        self.assertEqual(result['pr_auc'],.41);self.assertEqual(result['roc_auc'],.87)
        output=metric_table([('control',result)])
        self.assertIn('66.67%',output);self.assertIn('0.4100',output);self.assertIn('[[9, 3], [2, 6]]',output)

    def test_empty_or_single_class_diagnostics_not_fabricated(self):
        self.assertIsNone(fit_metric_map({'rows':0}))
        raw=dict(rows=3,confusion_matrix=[[3,0],[0,0]],sensitivity=None,specificity=1.,average_precision=None,ROC_AUC=None)
        mapped=fit_metric_map(raw);self.assertIsNone(mapped['balanced_accuracy']);self.assertIsNone(mapped['roc_auc'])

    def test_conflicting_rates_or_counts_rejected(self):
        raw=dict(rows=20,confusion_matrix=[[9,3],[2,6]],sensitivity=.75,specificity=.75,average_precision=.4,ROC_AUC=.8)
        for change in ({'rows':19},{'sensitivity':.95},{'confusion_matrix':[[9,-3],[2,12]]}):
            with self.assertRaises(ValueError):fit_metric_map({**raw,**change})

    def test_relative_fp_percent_is_not_percentage_points(self):
        values={'lower_95':-.1,'upper_95':.2}
        self.assertEqual(interval_text(values,'false_positive_reduction_fraction'),'-10.00 to +20.00 %')
        self.assertEqual(interval_text(values,'specificity'),'-10.00 to +20.00 pp')
        self.assertIn('undefined',interval_text({'lower_95':None,'upper_95':None},'specificity'))

    def test_fit_loss_gaps_remain_raw_units_and_rates_use_pp(self):
        values={'point':.1,'percentile_95_interval':[-.02,.2]}
        self.assertEqual(fit_gap_text('source_class_balanced_BCE',values),('+0.1000','-0.0200 to +0.2000'))
        self.assertEqual(fit_gap_text('macro_specificity',values),('+10.0000 pp','-2.0000 to +20.0000 pp'))

    def test_failed_or_incomplete_search_cannot_be_promoted_or_hidden(self):
        result=dict(completed_seeds=[42],independent_confirmation=False,automatic_promotion=False,runner_up_scored=False,
            candidate_strengths_attempted=[.18,.10],winner_arm='candidate_018',contrast_strength=.18,decision={'accepted':False})
        report=dict(seed=42,plan_fingerprint=fingerprint({}),winner_arm='candidate_018',contrast_strength=.18,
            outer_evaluation_skipped=True,pilot_success=False)
        arms={name:{} for name in ['control','candidate_018','candidate_010']}
        bundle=dict(result=result,plan={},pairs={42:dict(report=report,arms=arms,diagnostic=dict(
            decision_feedback=False,thresholds_refitted=False,thresholds={name:.3 for name in arms}))},
            fit={'status':'complete'},augmentation={'model_predictions':False})
        validate_bundle(bundle)
        for field,value in [('automatic_promotion',True),('runner_up_scored',True),('candidate_strengths_attempted',[.18])]:
            bad=deepcopy(bundle);bad['result'][field]=value
            with self.assertRaises(ValueError):validate_bundle(bad)
        bad=deepcopy(bundle);bad['pairs'][42]['arms'].pop('candidate_010')
        with self.assertRaises(ValueError):validate_bundle(bad)


if __name__=='__main__':unittest.main()
