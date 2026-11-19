"""Regression for unsorted manifest vs canonical postdecision chunk identities."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import verify_contrast_correction_study as frozen
from verify_contrast_correction_study_v2 import ContrastVerifierV2, canonical_postdecision_rows


class ChunkOrderCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=frozen.ROOT / 'artifacts')
        self.directory = Path(self.temp.name)
        base = dict(source='S', lesion_id='L', split_group_id='G', target=1, diagnosis='MEL',
            diagnosis_label_available=1, sha256='a' * 64, image_path='unused.jpg')
        self.manifest = pd.DataFrame([{**base, 'image_id': 'B'}, {**base, 'image_id': 'A'}])
        self.canonical = self.manifest.sort_values(['source', 'image_id']).reset_index(drop=True)
        self.images = self.canonical.assign(direct_probability=[.8, .2])
        self.values = np.asarray([[.8, *([.125] * 8)], [.2, *([.125] * 8)]], dtype=np.float32)
        self.plan = {'scope': 'postdecision_inner_selection_only'}

    def tearDown(self): self.temp.cleanup()

    def save(self, identities=None, bad_key=False, bad_digest=False):
        frame = self.canonical if identities is None else identities
        key = frozen.plan_fingerprint({'plan': self.plan, 'start': 0, 'identities': frame[frozen.IDENTITY].to_dict('records')})
        np.savez(self.directory / 'images_000000.npz', features=self.values, fingerprint='0' * 64 if bad_key else key,
            features_sha256='0' * 64 if bad_digest else sha256(self.values.tobytes()).hexdigest())

    def test_unsorted_manifest_passes_only_exact_canonical_saved_key(self):
        self.save()
        old = frozen.ContrastVerifier(); old.prediction_chunks(self.directory, self.plan, self.manifest, self.images)
        self.assertEqual(old.issues, ['Prediction chunk identity/bytes differ.'])
        fixed = ContrastVerifierV2(); fixed.prediction_chunks(self.directory, self.plan, self.manifest, self.images)
        self.assertEqual(fixed.issues, [])

    def test_raw_order_key_is_rejected_without_fallback(self):
        self.save(self.manifest)
        fixed = ContrastVerifierV2(); fixed.prediction_chunks(self.directory, self.plan, self.manifest, self.images)
        self.assertIn('Prediction chunk identity/bytes differ.', fixed.issues)

    def test_wrong_key_and_feature_digest_still_fail(self):
        for kwargs in ({'bad_key': True}, {'bad_digest': True}):
            with self.subTest(kwargs=kwargs):
                self.save(**kwargs)
                fixed = ContrastVerifierV2(); fixed.prediction_chunks(self.directory, self.plan, self.manifest, self.images)
                self.assertIn('Prediction chunk identity/bytes differ.', fixed.issues)

    def test_wrong_image_csv_order_is_not_silently_sorted(self):
        self.save()
        with self.assertRaisesRegex(ValueError, 'exact canonical worker identity order'):
            ContrastVerifierV2().prediction_chunks(self.directory, self.plan, self.manifest, self.images.iloc[::-1])

    def test_changed_identity_and_duplicate_rows_are_rejected(self):
        bad = self.images.copy(); bad.loc[0, 'sha256'] = 'b' * 64
        with self.assertRaises(ValueError): canonical_postdecision_rows(self.manifest, bad)
        with self.assertRaises(ValueError): canonical_postdecision_rows(pd.concat([self.manifest, self.manifest.iloc[:1]]), self.images)

    def test_wrong_predictions_still_fail_csv_consistency(self):
        self.save()
        fixed = ContrastVerifierV2(); fixed.prediction_chunks(self.directory, self.plan, self.manifest, self.images.assign(direct_probability=[.2, .8]))
        self.assertIn('Image CSV differs from completed numeric prediction chunks.', fixed.issues)

    def test_fit_audit_retains_its_existing_order_contract(self):
        self.plan = {'role': 'fit'}; self.save(self.manifest)
        images = self.manifest.assign(direct_probability=[.8, .2])
        fixed = ContrastVerifierV2(); fixed.prediction_chunks(self.directory, self.plan, self.manifest, images)
        self.assertEqual(fixed.issues, [])


if __name__ == '__main__': unittest.main()
