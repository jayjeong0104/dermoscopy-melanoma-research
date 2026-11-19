"""Fitting-only boundaries, deterministic lesion sampling, and numerical accounting."""
from copy import deepcopy
import unittest
import numpy as np
import augmentation_preprocessing_audit as audit


def fixture():
    return [dict(source='BCN20000',diagnosis=diagnosis,target=int(diagnosis=='MEL'),
        image_id=f'{diagnosis}{lesion}_{image}',lesion_id=f'{diagnosis}{lesion}',
        sha256=f'{lesion*2+image:064x}',study_role='fit',original_fold=2)
        for diagnosis in ['MEL','NV'] for lesion in range(4) for image in range(2)]


class AugmentationAuditTests(unittest.TestCase):
    def test_hash_sample_is_order_independent_and_one_image_per_lesion(self):
        chosen,support=audit.select_sample(fixture())
        self.assertEqual(chosen,audit.select_sample(list(reversed(fixture())))[0])
        self.assertEqual(len(chosen),4)
        self.assertEqual(len({row['lesion_id'] for row in chosen}),4)
        self.assertTrue(all(row['available_lesions']==4 and row['selected_lesions']==2 for row in support))

    def test_rejects_every_nonfitting_or_nonoriginal_row(self):
        for key,value in [('study_role','selection'),('original_fold',0),('source','MILK10k')]:
            records=fixture();records[0][key]=value
            with self.assertRaises(ValueError):audit.select_sample(records)

    def test_rejects_binary_malignancy_mapping_and_duplicate_ids(self):
        records=fixture();records[0]['target']=0
        with self.assertRaises(ValueError):audit.select_sample(records)
        records=fixture();records.append(deepcopy(records[0]))
        with self.assertRaises(ValueError):audit.select_sample(records)

    def test_small_cells_are_retained_without_replacement(self):
        sample,support=audit.select_sample(fixture()[:2])
        self.assertEqual(len(sample),1);self.assertEqual(support[0]['available_lesions'],1)

    def test_unknown_diagnosis_does_not_invent_binary_label(self):
        records=fixture()[:2]
        for row in records:row['diagnosis']='UNKNOWN'
        self.assertEqual(audit.select_sample(records)[0][0]['target'],1)

    def test_fixed_seeds_vary_by_image_view_layer(self):
        values=[audit.fixed_seed(image,view,layer) for image in ['A','B'] for view in range(3) for layer in range(10)]
        self.assertEqual(len(set(values)),len(values));self.assertTrue(all(0<=seed<2**31-1 for seed in values))
        self.assertEqual(audit.fixed_seed('A',0,0),audit.fixed_seed('A',0,0))

    def test_pixel_range_counts_and_nonfinite_guard(self):
        values=audit.pixel_summary(np.array([-1.,0.,.5,1.,2.]))
        for field in ['below_zero_fraction','above_one_fraction','zero_fraction','one_fraction']:
            self.assertEqual(values[field],.2)
        with self.assertRaises(ValueError):audit.pixel_summary([np.nan])


if __name__=='__main__':unittest.main()
