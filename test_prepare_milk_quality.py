import io
import unittest
from PIL import Image
import numpy as np

from prepare_milk_quality import quality_metrics, metadata_reasons, sample_ids


class MilkQualityTests(unittest.TestCase):
    def payload(self, array):
        stream = io.BytesIO()
        Image.fromarray(array.astype("uint8")).save(stream, format="PNG")
        return stream.getvalue()

    def row(self, **updates):
        row = dict(isic_id="ISIC_1", image_screened_priority="True", image_manipulation_x="instrument only", diagnosis_full="Nevus", proposed_auxiliary_diagnosis="NV", proposed_auxiliary_mask="1")
        row.update(updates)
        return row

    def test_constant_is_technical_failure(self):
        result = quality_metrics(self.payload(np.full((30, 40, 3), 127)))
        self.assertEqual(result["technical_failure"], "empty_or_constant_image")

    def test_low_detail_flag_does_not_exclude(self):
        image = np.tile(np.linspace(60, 180, 300), (200, 1))
        result = quality_metrics(self.payload(np.repeat(image[:, :, None], 3, axis=2)))
        self.assertIn("very_low_detail", result["review_flags"])
        self.assertEqual(result["technical_failure"], "")

    def test_border_flag_is_not_technical_failure(self):
        image = np.zeros((200, 300, 3))
        image[20:-20, 30:-30] = 170
        result = quality_metrics(self.payload(image))
        self.assertIn("heavy_dark_periphery", result["review_flags"])
        self.assertEqual(result["technical_failure"], "")

    def test_decode_failure_not_silently_repaired(self):
        with self.assertRaises(Exception):
            quality_metrics(b"not an image")

    def test_eligible_keeps_binary_intent(self):
        self.assertEqual(metadata_reasons(self.row()), [])

    def test_metastasis_excluded_without_relabel(self):
        row = self.row(diagnosis_full="Melanoma metastasis", proposed_auxiliary_diagnosis="MEL", proposed_binary_target="1.0")
        self.assertIn("metastatic_melanoma_outside_primary_cutaneous_scope", metadata_reasons(row))
        self.assertEqual(row["proposed_binary_target"], "1.0")

    def test_unknown_mask_preserved(self):
        row = self.row(proposed_auxiliary_diagnosis="UNKNOWN", proposed_auxiliary_mask="0")
        self.assertIn("unsupported_auxiliary_diagnosis_for_diagnosis_matched_pilot", metadata_reasons(row))
        self.assertEqual(row["proposed_auxiliary_mask"], "0")

    def test_altered_and_overlap_not_eligible(self):
        self.assertIn("altered_image", metadata_reasons(self.row(image_manipulation_x="altered")))
        self.assertIn("outside_histopathology_binary_image_screen_priority", metadata_reasons(self.row(image_screened_priority="False")))

    def test_sampling_is_deterministic_and_covers_all_flags(self):
        rows = [self.row(isic_id=f"ISIC_{i}") for i in range(30)]
        metrics = {r["isic_id"]: {"review_flags": "heavy_dark_periphery" if i == 29 else ""} for i, r in enumerate(rows)}
        first = sample_ids(rows, metrics)
        self.assertEqual(first, sample_ids(list(reversed(rows)), metrics))
        self.assertIn("ISIC_29", first)
        self.assertEqual(sum("deterministic_diagnosis_sample" in v for v in first.values()), 8)


if __name__ == "__main__":
    unittest.main()
