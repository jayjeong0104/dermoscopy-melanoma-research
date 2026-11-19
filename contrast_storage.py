"""Scoped C-project/D-training artifact references for one contrast study.

This module never creates, moves or deletes files. Tagged bindings are portable
between Windows and WSL; external markers retain relative, self-contained
output paths rather than escaping C completion markers with absolute paths.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_ROOT_WINDOWS = 'D:/SkinCancerData/experiments/contrast_correction_20261108'
SEEDS = frozenset({42, 137, 314})
_SHA = re.compile(r'^[0-9a-f]{64}$')
_ARM = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
_RESERVED = frozenset({'con', 'prn', 'aux', 'nul', *[f'com{i}' for i in range(1, 10)], *[f'lpt{i}' for i in range(1, 10)]})


def native_path(value: str | Path) -> Path:
    """Translate drive-qualified Windows and /mnt/drive WSL paths only."""
    text = str(value).replace('\\', '/')
    if not text or '\x00' in text or text.startswith('//'):
        raise ValueError('Empty, NUL or network/device paths are not supported.')
    if '..' in PurePosixPath(text).parts:
        raise ValueError('Parent traversal is not an artifact reference.')
    windows = re.fullmatch(r'([A-Za-z]):/(.*)', text)
    mounted = re.fullmatch(r'/mnt/([A-Za-z])/(.*)', text)
    if os.name == 'nt' and mounted:
        text = mounted[1].upper() + ':/' + mounted[2]
    elif os.name != 'nt' and windows:
        text = '/mnt/' + windows[1].lower() + '/' + windows[2]
    elif ':' in text and not windows:
        raise ValueError('Drive-relative or alternate-stream paths are forbidden.')
    # Any additional colon denotes an NTFS alternate stream on either platform.
    suffix = text[2:] if os.name == 'nt' and re.match(r'^[A-Za-z]:', text) else text
    if ':' in suffix:
        raise ValueError('Alternate-stream paths are forbidden.')
    return Path(text)


TRAINING_ROOT = native_path(TRAINING_ROOT_WINDOWS)


def canonical_relative(value: str) -> str:
    """Require a literal portable relative path; do not silently repair keys."""
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\x00' in value:
        raise ValueError('Use a nonempty POSIX relative artifact path.')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != value or value == '.':
        raise ValueError('Absolute, traversal or noncanonical artifact key.')
    for part in path.parts:
        if part.endswith((' ', '.')) or part.split('.')[0].lower() in _RESERVED:
            raise ValueError('Windows-normalized aliases/device names are forbidden.')
    return value


def _sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


class ScopedStorage:
    """The two roots are fixed module constants, never supplied by a record."""

    def __init__(self):
        project = Path(PROJECT_ROOT).absolute()
        training = Path(TRAINING_ROOT).absolute()
        self.roots = {'project': project.resolve(), 'training': training.resolve()}
        # The explicitly named new D root may not itself redirect elsewhere.
        if self.roots['training'] != training:
            raise ValueError('The fixed training root resolves to another location.')
        if self.roots['project'] == self.roots['training'] or any(
                self.roots[a].is_relative_to(self.roots[b]) for a, b in [('project', 'training'), ('training', 'project')]):
            raise ValueError('Project and external-training roots must be isolated.')

    def resolve(self, value: str | Path | Mapping, *, must_exist: bool = False) -> Path:
        if isinstance(value, Mapping):
            if not set(value) <= {'storage_root', 'relative_path', 'sha256'} or not {'storage_root', 'relative_path'} <= set(value):
                raise ValueError('Unknown storage-reference fields.')
            root_name = value['storage_root']
            if not isinstance(root_name, str) or root_name not in self.roots:
                raise ValueError('Storage root is not allowlisted.')
            relative = canonical_relative(value['relative_path'])
            lexical = self.roots[root_name] / relative
            result = lexical.resolve(strict=must_exist)
            if not result.is_relative_to(self.roots[root_name]):
                raise ValueError('Artifact symlink/reparse point escapes its declared root.')
            if 'sha256' in value and (not isinstance(value['sha256'], str) or not _SHA.fullmatch(value['sha256'])):
                raise ValueError('Invalid SHA256 binding.')
            return result
        path = native_path(value)
        if not path.is_absolute():
            path = self.roots['project'] / canonical_relative(path.as_posix())
        roots = [name for name, root in self.roots.items() if path.is_relative_to(root)]
        if len(roots) != 1:
            raise ValueError('Path is outside the C project and exact D experiment roots.')
        result = path.resolve(strict=must_exist)
        if not result.is_relative_to(self.roots[roots[0]]):
            raise ValueError('Artifact symlink/reparse point escapes its original root.')
        return result

    def locator(self, path: str | Path) -> dict:
        resolved = self.resolve(path)
        for name, root in self.roots.items():
            if resolved.is_relative_to(root):
                relative = canonical_relative(resolved.relative_to(root).as_posix())
                return {'storage_root': name, 'relative_path': relative}
        raise ValueError('Path is outside the fixed storage roots.')

    def binding(self, path: str | Path) -> dict:
        resolved = self.resolve(path, must_exist=True)
        if not resolved.is_file():
            raise ValueError('Only existing files can receive SHA256 bindings.')
        return {**self.locator(resolved), 'sha256': _sha(resolved)}

    def verify_binding(self, binding: Mapping) -> Path:
        if set(binding) != {'storage_root', 'relative_path', 'sha256'}:
            raise ValueError('A file binding requires only root, relative path and SHA256.')
        path = self.resolve(binding, must_exist=True)
        if not path.is_file() or _sha(path) != binding['sha256']:
            raise ValueError('Bound artifact bytes changed.')
        return path

    def training_directory(self, seed: int, arm: str) -> Path:
        if isinstance(seed, bool) or seed not in SEEDS or not isinstance(arm, str) or not _ARM.fullmatch(arm):
            raise ValueError('Invalid planned seed/arm path component.')
        # Scientific candidate identity/count is separately frozen by the driver.
        return self.resolve({'storage_root': 'training', 'relative_path': f'seed_{seed}/{arm}'})

    def _training_marker_identity(self, path: str | Path):
        path = self.resolve(path, must_exist=True)
        relative = path.relative_to(self.roots['training']) if path.is_relative_to(self.roots['training']) else None
        if relative is None or len(relative.parts) != 3 or relative.name != 'training_complete.json':
            raise ValueError('External training marker must be inside one seed/arm directory.')
        seed_text, arm, _ = relative.parts
        if not re.fullmatch(r'seed_(42|137|314)', seed_text):
            raise ValueError('External training marker has an unplanned seed.')
        seed = int(seed_text.split('_')[1])
        if path.parent != self.training_directory(seed, arm):
            raise ValueError('External training marker has an invalid arm.')
        return path, seed, arm

    def bind_training_marker(self, marker_path: str | Path) -> dict:
        """Read/hash only; validate the complete marker closure inside one arm."""
        marker_path, seed, arm = self._training_marker_identity(marker_path)
        arm_root = marker_path.parent
        marker = _read(marker_path)
        marker_before = _sha(marker_path)
        if marker.get('status') not in (None, 'complete'):
            raise ValueError('Training completion explicitly reports a non-complete status.')
        if not isinstance(marker.get('run_dir'), str):
            raise ValueError('Training completion must identify its run directory.')
        run = self.resolve(marker['run_dir'], must_exist=True)
        if not run.is_dir() or run.parent != arm_root / 'training' or not run.name.startswith('run_'):
            raise ValueError('Completed run is outside this arm/training/run_* directory.')
        files = {}
        aliases = {}
        visiting = set()
        visited = set()

        def add(path, expected=None):
            path = self.resolve(path, must_exist=True)
            if not path.is_file() or not path.is_relative_to(arm_root):
                raise ValueError('Training completion is not self-contained inside its arm.')
            name = canonical_relative(path.relative_to(arm_root).as_posix())
            alias = name.casefold()
            if alias in aliases and aliases[alias] != name:
                raise ValueError('Case-insensitive duplicate output aliases are forbidden.')
            aliases[alias] = name
            actual = _sha(path)
            if expected is not None and (not isinstance(expected, str) or not _SHA.fullmatch(expected) or actual != expected):
                raise ValueError('Completed training output hash changed: ' + name)
            if name in files and files[name] != actual:
                raise ValueError('Training output changed during verification.')
            files[name] = actual
            return path

        def visit(path):
            path = add(path)
            if path in visiting:
                raise ValueError('Cyclic training completion marker.')
            if path in visited:
                return
            visiting.add(path)
            record = _read(path)
            outputs = record.get('outputs_sha256')
            if not isinstance(outputs, dict) or not outputs:
                raise ValueError('Training completion has no output bindings.')
            seen_keys = set()
            for name, expected in outputs.items():
                canonical_relative(name)
                if name.casefold() in seen_keys:
                    raise ValueError('Case-insensitive marker output aliases are forbidden.')
                seen_keys.add(name.casefold())
                child = self.resolve(path.parent / name, must_exist=True)
                if not child.is_relative_to(path.parent):
                    raise ValueError('Nested completion output escapes its marker directory.')
                add(child, expected)
                if child.name.endswith('_complete.json'):
                    visit(child)
            visiting.remove(path); visited.add(path)

        visit(marker_path)
        if _sha(marker_path) != marker_before:
            raise ValueError('Training marker changed during verification.')
        return {'version': 1, 'kind': 'scoped_external_training', 'seed': seed, 'arm': arm,
            'marker': {**self.locator(marker_path), 'sha256': marker_before},
            'run_directory': self.locator(run), 'outputs_sha256': dict(sorted(files.items())),
            'marker_count': len(visited), 'self_contained_relative_outputs': True}

    def verify_training_record(self, record: Mapping) -> dict:
        if not isinstance(record, Mapping) or record.get('kind') != 'scoped_external_training' or record.get('version') != 1:
            raise ValueError('Unsupported external training record.')
        marker = self.verify_binding(record['marker'])
        actual = self.bind_training_marker(marker)
        if dict(record) != actual:
            raise ValueError('External training reference differs from its completed artifact closure.')
        return actual

