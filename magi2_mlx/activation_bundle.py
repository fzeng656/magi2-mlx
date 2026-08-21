"""Versioned activation-bundle loading for Phase 3 calibration.

Bundles are deliberately self-describing.  A bundle may be model-derived
without being encoder-derived (for example, an official PreAdapter applied to
the Preview pipeline's initial Gaussian video latent); callers must retain
both facts in reports.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ActivationBundle:
    name: str
    activation: np.ndarray
    modality: int
    manifest: dict


def load_activation_bundle(path: str | Path) -> ActivationBundle:
    """Load ``<name>.npz`` plus its required adjacent JSON manifest."""
    archive_path = Path(path)
    manifest_path = archive_path.with_suffix(".json")
    if not archive_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("activation bundle requires adjacent .npz and .json files")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "magi2-activation-bundle" or manifest.get("version") != 1:
        raise ValueError("unsupported activation-bundle format/version")
    if not manifest.get("real_model_derived", False):
        raise ValueError("captured calibration bundle must declare real_model_derived=true")
    with np.load(archive_path, allow_pickle=False) as values:
        activation = np.asarray(values["activation"], dtype=np.float32)
    if activation.ndim != 2 or activation.shape[1] != 12288:
        raise ValueError("activation must have shape (T,12288)")
    declared_shape = tuple(manifest.get("activation", {}).get("shape", ()))
    if declared_shape != activation.shape:
        raise ValueError("manifest activation shape does not match NPZ")
    return ActivationBundle(name=str(manifest.get("name", archive_path.stem)), activation=activation,
                            modality=int(manifest["modality"]), manifest=manifest)
