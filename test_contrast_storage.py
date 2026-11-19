"""Portable scoped storage and hostile/stale external-marker regression checks.

All writes are temporary fixtures under the C workspace, never the D root.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import contrast_storage as storage


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ContrastStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=storage.PROJECT_ROOT / 'artifacts')
        self.root = Path(self.temp.name)
        self.project, self.training = self.root / 'project', self.root / 'external_training'
        self.project.mkdir(); self.training.mkdir()
        self.patch_project = patch.object(storage, 'PROJECT_ROOT', self.project)
        self.patch_training = patch.object(storage, 'TRAINING_ROOT', self.training)
        self.patch_project.start(); self.patch_training.start()
        self.scope = storage.ScopedStorage()

    def tearDown(self):
        self.patch_training.stop(); self.patch_project.stop(); self.temp.cleanup()

    def fixture(self):
        arm = self.scope.training_directory(42, 'candidate_018')
        run = arm / 'training/run_fixture'
        write(run / 'run_config.json', {'weights': 'imagenet'})
        write(arm / 'selection.json', {'selected': 'fixture'})
        marker = arm / 'training_complete.json'
        write(marker, {'run_dir': str(run), 'outputs_sha256': {
            'training/run_fixture/run_config.json': sha(run / 'run_config.json'),
            'selection.json': sha(arm / 'selection.json')}})
        return arm, run, marker

    def test_binding_portable_roundtrip_without_absolute_output_keys(self):
        file = self.project / 'artifacts/test.json'; write(file, {'value': 1})
        binding = self.scope.binding(file)
        self.assertEqual(binding['storage_root'], 'project')
        self.assertEqual(binding['relative_path'], 'artifacts/test.json')
        self.assertEqual(self.scope.verify_binding(binding), file.resolve())
        self.assertNotIn('\\', binding['relative_path'])
        self.assertFalse(PurePosixPath(binding['relative_path']).is_absolute())

    def test_only_exact_two_roots_and_named_seed_arm_paths(self):
        for path in [self.root / 'outside.json', self.training.parent / (self.training.name + '_other') / 'a.json', 'D:/SkinCancerData/unrelated/a.json']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.scope.resolve(path)
        for seed, arm in [(1, 'candidate'), (True, 'candidate'), (42, '../escape'), (42, 'candidate/a')]:
            with self.subTest(seed=seed, arm=arm), self.assertRaises(ValueError):
                self.scope.training_directory(seed, arm)

    def test_windows_and_wsl_native_paths_resolve_the_same_project_file(self):
        file = self.project / 'a.json'; write(file, {})
        text = file.as_posix()
        if file.drive:
            other = '/mnt/' + file.drive[0].lower() + '/' + text[3:]
        else:
            self.skipTest('The fixture is not on a Windows drive; conversion is separately checked lexically.')
        self.assertEqual(self.scope.resolve(text), self.scope.resolve(other))

    def test_forbidden_relative_aliases_are_rejected(self):
        for name in ['', '.', '../x', 'a/../x', '/x', 'C:/x', 'a\\b', 'a//b', './a', 'file:stream', 'NUL.txt', 'dir./x', 'a /x']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.scope.resolve({'storage_root': 'training', 'relative_path': name})
        with self.assertRaises(ValueError):
            self.scope.resolve({'storage_root': 'arbitrary', 'relative_path': 'x'})

    def test_external_training_closure_roundtrip_and_mutation_rejection(self):
        arm, run, marker = self.fixture()
        record = self.scope.bind_training_marker(marker)
        self.assertEqual(record['marker']['storage_root'], 'training')
        self.assertEqual(record['run_directory']['relative_path'], 'seed_42/candidate_018/training/run_fixture')
        self.assertEqual(self.scope.verify_training_record(record), record)
        self.assertTrue(all('\\' not in key and not PurePosixPath(key).is_absolute() for key in record['outputs_sha256']))
        write(run / 'run_config.json', {'changed': True})
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            self.scope.verify_training_record(record)

    def test_absolute_and_traversal_marker_outputs_cannot_escape(self):
        arm, run, marker = self.fixture()
        outside = self.project / 'outside.json'; write(outside, {})
        for key in [str(outside), '../outside.json', 'training\\run_fixture\\run_config.json']:
            write(marker, {'run_dir': str(run), 'outputs_sha256': {key: sha(outside)}})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.scope.bind_training_marker(marker)

    def test_wrong_arm_run_and_case_aliases_rejected(self):
        arm, run, marker = self.fixture()
        other = self.scope.training_directory(137, 'control') / 'training/run_other'; other.mkdir(parents=True)
        record = json.loads(marker.read_text(encoding='utf-8')); record['run_dir'] = str(other); write(marker, record)
        with self.assertRaisesRegex(ValueError, 'outside this arm'):
            self.scope.bind_training_marker(marker)
        record['run_dir'] = str(run)
        record['outputs_sha256']['SELECTION.JSON'] = record['outputs_sha256']['selection.json']; write(marker, record)
        with self.assertRaises(ValueError):
            self.scope.bind_training_marker(marker)

    def test_nested_marker_cycle_is_rejected(self):
        arm, run, marker = self.fixture()
        write(marker, {'run_dir': str(run), 'outputs_sha256': {'training_complete.json': '0' * 64}})
        # Mock only the digest to make a cyclic closure constructible; otherwise
        # a self-referential SHA would fail before reaching the cycle guard.
        with patch.object(storage, '_sha', return_value='0' * 64):
            with self.assertRaisesRegex(ValueError, 'Cyclic'):
                self.scope.bind_training_marker(marker)

    def test_nested_marker_closure_binds_every_leaf(self):
        arm, run, marker = self.fixture()
        leaf = run / 'resume_state.json'; write(leaf, {'epochs': 2})
        child = run / 'resume_complete.json'; write(child, {'outputs_sha256': {'resume_state.json': sha(leaf)}})
        main = json.loads(marker.read_text(encoding='utf-8'))
        main['outputs_sha256']['training/run_fixture/resume_complete.json'] = sha(child); write(marker, main)
        record = self.scope.bind_training_marker(marker)
        self.assertEqual(record['marker_count'], 2)
        self.assertEqual(record['outputs_sha256']['training/run_fixture/resume_state.json'], sha(leaf))
        self.assertEqual(self.scope.verify_training_record(record), record)

    def test_resolved_target_escape_guard_without_symlink_privileges(self):
        disguised = self.training / 'link/file.json'
        outside = self.root / 'outside/file.json'
        original_resolve = Path.resolve
        def resolve(path, *args, **kwargs):
            return outside if path == disguised else original_resolve(path, *args, **kwargs)
        with patch.object(Path, 'resolve', resolve):
            with self.assertRaisesRegex(ValueError, 'escapes'):
                self.scope.resolve(disguised)
            with self.assertRaisesRegex(ValueError, 'escapes'):
                self.scope.resolve({'storage_root': 'training', 'relative_path': 'link/file.json'})

    def test_symlink_escape_is_rejected_when_platform_allows_symlinks(self):
        outside = self.root / 'outside'; outside.mkdir(); write(outside / 'file.json', {})
        link = self.training / 'escape'
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest('Creating Windows symlinks requires unavailable privileges.')
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.scope.resolve(link / 'file.json')


if __name__ == '__main__':
    unittest.main()
