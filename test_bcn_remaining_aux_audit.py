import unittest
import numpy as np
from bcn_remaining_aux_audit import gradient_stats, selected_sample

class GradientAuditTests(unittest.TestCase):
    def test_direction_and_reversal(self):
        self.assertEqual(gradient_stats([1,0],[.25,0])['q'],.25)
        self.assertTrue(gradient_stats([1,0],[-.25,0])['conflict'])
        self.assertFalse(gradient_stats([1,0],[-.25,0])['reversal'])
        self.assertTrue(gradient_stats([1,0],[-2,0])['reversal'])
        self.assertEqual(gradient_stats([1,0],[0,1])['cosine'],0.)
    def test_zero_and_nonfinite(self):
        self.assertFalse(gradient_stats([0,0],[1,2])['valid'])
        with self.assertRaises(ValueError):gradient_stats([np.nan],[1])
    def test_fixed_strata_caps_and_image_choice(self):
        lesions=[];images=[]
        for fold in (0,1):
            for i in range(50):
                lesion=f'L{fold}_{i}';diag='MEL' if i<35 else 'NV';target=str(int(diag=='MEL'))
                lesions.append({'source':'BCN20000','lesion_id':lesion,'oof_fold':str(fold),'diagnosis':diag,'target':target,'false_positive':str(i%2==0),'direct_probability':'.4','audit_threshold':'.3'})
                for j in range(2):images.append({'source':'BCN20000','lesion_id':lesion,'image_id':f'{lesion}_{j}','split_group_id':lesion,'target':target,'diagnosis':diag,'diagnosis_label_available':'1','sha256':str(i*2+j),'image_path':'dummy','oof_fold':str(fold)})
        chosen,support=selected_sample(lesions,images);again,_=selected_sample(list(reversed(lesions)),list(reversed(images)))
        self.assertEqual(chosen,again);self.assertEqual(len(chosen),94)
        self.assertEqual(len({r['lesion_id'] for r in chosen}),94)
        self.assertTrue(all(r['selected_lesions']<= (32 if r['stratum']=='MEL' else 8) for r in support))

if __name__=='__main__':unittest.main()
