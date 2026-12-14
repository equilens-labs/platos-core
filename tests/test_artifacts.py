"""Unit tests for platos_core.artifacts manifest verification and NPZ loading."""
from __future__ import annotations

import json
import numpy as np
import pytest

from platos_core.artifacts import (
    ArtifactManifestError,
    load_core_hub_npz,
    sha256_file,
    verify_manifest,
)


def test_verify_manifest_roundtrip_and_npz(tmp_path):
    hub_path = tmp_path / "hub.npz"
    R = np.eye(8, dtype=np.float32)
    np.savez_compressed(hub_path, R=R)

    manifest = {
        "version": "0.1.0",
        "files": {"hub.npz": sha256_file(hub_path)},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    verified = verify_manifest(tmp_path)
    assert verified["version"] == "0.1.0"

    loaded = load_core_hub_npz(hub_path)
    assert loaded["R"].dtype == np.float64
    assert np.allclose(loaded["R"], np.eye(8))


def test_verify_manifest_detects_tampering(tmp_path):
    f = tmp_path / "summary.json"
    f.write_text('{"ok": true}', encoding="utf-8")
    manifest = {"version": "0.1.0", "files": {"summary.json": "0" * 64}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactManifestError, match="SHA-256 mismatch"):
        verify_manifest(tmp_path)


def test_verify_manifest_blocks_path_traversal(tmp_path):
    manifest = {"version": "0.1.0", "files": {"../escape.txt": "0" * 64}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactManifestError, match="Path traversal"):
        verify_manifest(tmp_path)
