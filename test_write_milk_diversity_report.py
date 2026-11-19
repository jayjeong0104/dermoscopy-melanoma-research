import unittest
from write_milk_diversity_report import validate_decision, metric_table, fingerprint


class ReportingTests(unittest.TestCase):
    def bundle(self):
        plan={'hypothesis':'fixed test'}
        result=dict(completed_seeds=[42],decision={'accepted':False},independent_confirmation=False,automatic_promotion=False)
        pair={42:dict(report=dict(seed=42,plan_fingerprint=fingerprint(plan),outer_evaluation_skipped=True,pilot_success=False),diagnostic={})}
        return plan,result,pair

    def test_inner_failure_requires_diagnostic_and_no_success(self):
        plan,result,pairs=self.bundle(); validate_decision(plan,result,pairs)
        pairs[42]['diagnostic']=None
        with self.assertRaises(ValueError): validate_decision(plan,result,pairs)

    def test_rejected_pilot_cannot_be_promoted(self):
        plan,result,pairs=self.bundle(); result['decision']['accepted']=True
        with self.assertRaises(ValueError): validate_decision(plan,result,pairs)

    def test_independent_confirmation_claim_refused(self):
        plan,result,pairs=self.bundle(); result['independent_confirmation']=True
        with self.assertRaises(ValueError): validate_decision(plan,result,pairs)

    def test_required_metric_display(self):
        m=dict(sensitivity=.95,specificity=.6,precision=.2,accuracy=.7,balanced_accuracy=.775,pr_auc=.4,roc_auc=.8,confusion_matrix=[[60,40],[5,95]])
        text=metric_table([('candidate',m)])
        self.assertIn('95.00%',text);self.assertIn('[[60, 40], [5, 95]]',text);self.assertIn('PR-AUC (AP)',text)


if __name__=='__main__': unittest.main()
