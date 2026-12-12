"""Verify operator-supplied replay assets before opening measurements or weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def load_manifest(path: Path):
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ValueError('Expected an asset manifest with schema_version 1')
    for field in ('profiles', 'groups', 'sha256'):
        if not isinstance(manifest.get(field), dict) or not manifest[field]:
            raise ValueError(f'The asset manifest requires a nonempty {field} object')

    profiles, groups, hashes = (manifest[field] for field in ('profiles', 'groups', 'sha256'))
    for name, profile in profiles.items():
        selected = profile.get('groups') if isinstance(profile, dict) else None
        if (not isinstance(selected, list) or not selected
                or any(not isinstance(group, str) or group not in groups for group in selected)):
            raise ValueError(f'Asset profile {name!r} must list known groups')
    for group, names in groups.items():
        if (not isinstance(names, list) or not names
                or any(not isinstance(name, str) or name not in hashes for name in names)):
            raise ValueError(f'Asset group {group!r} must list paths in sha256')
    for name, digest in hashes.items():
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or '..' in relative.parts or '\\' in name
                or ':' in name or relative.as_posix() != name):
            raise ValueError(f'Asset path must be relative to the replay root: {name!r}')
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid SHA-256 digest for asset {name!r}')
    return manifest


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(root: Path, manifest, profiles):
    groups = {group for profile in profiles for group in manifest['profiles'][profile]['groups']}
    expected = sorted({name for group in groups for name in manifest['groups'][group]})
    missing, invalid = [], []
    for name in expected:
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif sha256(path) != manifest['sha256'][name]:
            invalid.append(name)
    return dict(ok=not (missing or invalid), expected=len(expected),
                verified=len(expected) - len(missing) - len(invalid), missing=missing, mismatched=invalid)
