"""Explicit research-artifact gates, active even under python -O."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_values(actual, expected, where="root", *, rtol=1e-12, atol=1e-12):
    """Compare JSON-compatible structures, rejecting missing/extra fields and NaNs."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), where)
        for key in expected:
            compare_values(actual[key], expected[key], f"{where}.{key}", rtol=rtol, atol=atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), where)
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_values(a, b, f"{where}[{i}]", rtol=rtol, atol=atol)
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and np.isfinite(actual) and np.isfinite(expected)
                and np.isclose(actual, expected, rtol=rtol, atol=atol), where)
    else:
        require(type(actual) is type(expected) and actual == expected, where)


def verify_input_hashes(folder, verification):
    """Reject stale reports, including raw-only edits and added/removed scenes."""
    folder = Path(folder).resolve()
    require(verification['status'] == 'verified', 'study not verified')
    hashes = verification['input_sha256']
    scenes = {p.name for p in folder.glob('scene_*.json')}
    recorded = {name for name in hashes if name.startswith('scene_') and name.endswith('.json')}
    require(bool(scenes) and scenes == recorded, 'raw scene hashes incomplete; reverify study')
    for name, digest in hashes.items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder) and path.is_file(), 'missing/unsafe input: '+name)
        require(sha256(path.read_bytes()).hexdigest() == digest, 'input hash mismatch: '+name)
    meta=json.loads((folder/'metadata.json').read_text())
    for name,digest in meta['provenance']['source_sha256'].items():
        path=(folder/'source_snapshot'/name).resolve()
        require(path.is_relative_to(folder/'source_snapshot') and path.is_file(),
                'missing/unsafe source snapshot: '+name)
        require(sha256(path.read_bytes()).hexdigest()==digest,'source snapshot changed: '+name)
