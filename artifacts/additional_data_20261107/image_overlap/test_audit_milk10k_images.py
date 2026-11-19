"""Synthetic-only checks: no download, local images, predictions or outcomes."""
import ast
import importlib.util
import itertools
from pathlib import Path
import random
import unittest
import zipfile

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("milk_audit", HERE / "audit_milk10k_images.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class BoundedAuditTests(unittest.TestCase):
    def test_dhash_matches_frozen_reference_without_importing_pipeline(self):
        source = audit.ROOT.parents[1] / "prepare_combined_dataset.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "difference_hash_image")
        module = ast.Module(body=[function], type_ignores=[])
        namespace = {"Image": Image}
        exec(compile(module, str(source), "exec"), namespace)
        rng = random.Random(61)
        for width, height in [(9, 8), (100, 137), (137, 100), (3, 7)]:
            image = Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))
            self.assertEqual(audit.difference_hash_image(image), namespace["difference_hash_image"](image))
        descending = Image.new("L", (9, 8))
        descending.putdata([255 - col * 20 for row in range(8) for col in range(9)])
        self.assertEqual(audit.difference_hash_image(descending), "ffffffffffffffff")
        ascending = Image.new("L", (9, 8))
        ascending.putdata([col * 20 for row in range(8) for col in range(9)])
        self.assertEqual(audit.difference_hash_image(ascending), "0000000000000000")

    def test_near_index_all_radius_three_and_boundary(self):
        base = 0x8124ab4e51a076be
        index = audit.NearIndex({"base": base})
        for count in range(4):
            for positions in itertools.combinations(range(64), count):
                mask = sum(1 << p for p in positions)
                self.assertEqual(index.query(base ^ mask), [("base", count)])
        self.assertEqual(index.query(base ^ 0x1000100010001), [])
        # Four differences in the same block create candidate bucket hits;
        # the final Hamming check must still reject them.
        self.assertEqual(index.query(base ^ 0xf), [])

    def test_whole_lesion_quarantine_includes_clinical_pair(self):
        metadata = [{"isic_id": "d", "lesion_id": "L1", "image_type": "dermoscopic", "copyright_license": "CC-BY-NC", "attribution": "MILK"},
                    {"isic_id": "c", "lesion_id": "L1", "image_type": "clinical: close-up", "copyright_license": "CC-BY-NC", "attribution": "MILK"},
                    {"isic_id": "x", "lesion_id": "L2", "image_type": "dermoscopic", "copyright_license": "CC-BY-NC", "attribution": "MILK"}]
        rows = audit.exclusion_rows(metadata, {"L1": {"suspected_dhash_le3"}})
        self.assertEqual([r["excluded_by_image_overlap_screen"] for r in rows], [1, 1, 0])
        self.assertTrue(all(r["copyright_license"] == "CC-BY-NC" for r in rows))

    def test_archive_bounds_reject_unsafe_ambiguous_and_oversized_members(self):
        for names in [["../a.jpg"], ["/a.jpg"], ["a\\b.jpg"], ["a.jpg", "a.jpg"], ["a.jpg", "other/a.png"]]:
            members = []
            for name in names:
                member = zipfile.ZipInfo(name)
                # ZipInfo construction normalizes Windows separators. A raw
                # archive may supply the original filename, so test it directly.
                member.filename = name
                members.append(member)
            with self.assertRaises(ValueError):
                audit.validate_members(members)
        member = zipfile.ZipInfo("a.jpg")
        member.file_size = audit.MAX_IMAGE_BYTES + 1
        with self.assertRaises(ValueError):
            audit.validate_members([member])
        with self.assertRaises(ValueError):
            audit.validate_members([zipfile.ZipInfo(str(i)) for i in range(audit.MAX_FILES + 1)])
        self.assertEqual(set(audit.validate_members([zipfile.ZipInfo("images/ISIC_1.jpg"), zipfile.ZipInfo("metadata.csv")])), {"ISIC_1"})

    def test_role_counts_do_not_relabel_near_matches_as_raw_exact(self):
        edge = {"candidate_isic_id": "C", "candidate_lesion_id": "L", "local_source": "HAM", "local_image_id": "H",
                "local_roles": "current_fit|current_protected_test", "match_type": "suspected_dhash_le3"}
        summary = audit.summarize_matches([edge])
        self.assertEqual(summary["raw_sha256"]["pairs"], 0)
        self.assertEqual(summary["suspected_dhash_le3"]["candidate_lesions"], 1)
        self.assertEqual(summary["suspected_dhash_le3"]["by_role"]["current_protected_test"]["pairs"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
