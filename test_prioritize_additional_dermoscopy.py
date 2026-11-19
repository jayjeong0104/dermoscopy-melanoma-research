"""Guard against medically meaningful binary-label mistakes in the screening tool."""
import unittest
from prioritize_additional_dermoscopy import binary_label, auxiliary_label, MEL_BRANCH


class LabelSafetyTests(unittest.TestCase):
    def test_bcc_is_non_melanoma_despite_malignancy(self):
        row = {'diagnosis_1': 'Malignant', 'diagnosis_2': 'Malignant adnexal epithelial proliferations - Follicular', 'diagnosis_3': 'Basal cell carcinoma'}
        target, _ = binary_label(row)
        self.assertEqual(target, 0)
        self.assertEqual(auxiliary_label(row, target), ('BCC', 1))

    def test_in_situ_invasive_and_metastatic_melanoma_are_positive(self):
        for subtype in ['Melanoma in situ', 'Melanoma Invasive', 'Melanoma metastasis']:
            row = {'diagnosis_1': 'Malignant', 'diagnosis_2': MEL_BRANCH, 'diagnosis_3': subtype}
            self.assertEqual(binary_label(row)[0], 1)

    def test_ambiguous_melanocytic_labels_are_not_silent_negatives(self):
        self.assertIsNone(binary_label({'diagnosis_1': 'Indeterminate', 'diagnosis_2': 'Indeterminate melanocytic proliferations'})[0])

    def test_unknown_malignant_collision_does_not_get_binary_label(self):
        row = {'diagnosis_1': 'Malignant', 'diagnosis_2': 'Collision - At least one malignant proliferation'}
        target, _ = binary_label(row)
        self.assertIsNone(target)
        self.assertEqual(auxiliary_label(row, target), ('UNKNOWN', 0))

    def test_binary_known_auxiliary_unknown_remains_masked(self):
        row = {'diagnosis_1': 'Benign', 'diagnosis_2': 'Benign - Other'}
        target, _ = binary_label(row)
        self.assertEqual(target, 0)
        self.assertEqual(auxiliary_label(row, target), ('UNKNOWN', 0))

    def test_absent_diagnosis_is_quarantined(self):
        self.assertIsNone(binary_label({})[0])

    def test_scc_harmonization_preserves_binary_target(self):
        for diagnosis, aux in [('Squamous cell carcinoma in situ', 'AK'), ('Squamous cell carcinoma, Invasive', 'SCC'), ('Keratoacanthoma', 'SCC')]:
            row = {'diagnosis_1': 'Malignant', 'diagnosis_2': 'Malignant epidermal proliferations', 'diagnosis_3': diagnosis}
            target, _ = binary_label(row)
            self.assertEqual(target, 0)
            self.assertEqual(auxiliary_label(row, target), (aux, 1))

    def test_benign_collision_is_binary_known_but_auxiliary_unknown(self):
        row = {'diagnosis_1': 'Benign', 'diagnosis_2': 'Collision - Only benign proliferations'}
        target, _ = binary_label(row)
        self.assertEqual(target, 0)
        self.assertEqual(auxiliary_label(row, target), ('UNKNOWN', 0))


if __name__ == '__main__':
    unittest.main()
