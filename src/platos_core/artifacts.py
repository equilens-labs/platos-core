"""Artifact bundle loader and SHA-256 manifest verifier for platos-core."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


class ArtifactManifestError(RuntimeError):
    """Raised when a bundle manifest is missing, malformed, or fails SHA-256 verification."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(bundle_dir: str | Path, manifest_name: str = "manifest.json") -> dict[str, Any]:
    """Verify every file listed in ``manifest.json`` against its recorded SHA-256 digest.

    Expected manifest schema::

        {
          "version": "...",
          "files": {
            "relative/path.npz": "<64-hex-sha256>",
            ...
          }
        }
    """
    root = Path(bundle_dir).resolve()
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise ArtifactManifestError(f"Manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactManifestError(f"Could not parse manifest {manifest_path}: {exc}") from exc

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ArtifactManifestError("Manifest must contain a non-empty 'files' mapping.")

    for rel, expected in files.items():
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            raise ArtifactManifestError(f"Path traversal rejected in manifest: {rel!r}")
        if not target.is_file():
            raise ArtifactManifestError(f"Missing artifact file listed in manifest: {rel}")
        actual = sha256_file(target)
        if actual.lower() != str(expected).lower():
            raise ArtifactManifestError(
                f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}"
            )
    return manifest


def load_core_hub_npz(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load a compressed canonical Core_k hub ``.npz`` file into plain float64 arrays."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Hub artifact not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
