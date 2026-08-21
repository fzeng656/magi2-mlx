import json
import numpy as np
import pytest

from magi2_mlx.activation_bundle import load_activation_bundle


def test_loads_real_model_bundle_and_rejects_nonreal(tmp_path):
    bundle = tmp_path / "capture.npz"
    np.savez(bundle, activation=np.zeros((2, 12288), dtype=np.float32))
    manifest = {"format": "magi2-activation-bundle", "version": 1, "name": "capture",
                "real_model_derived": True, "real_encoder_derived": False, "modality": 0,
                "activation": {"shape": [2, 12288]}}
    bundle.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_activation_bundle(bundle)
    assert loaded.activation.shape == (2, 12288)
    manifest["real_model_derived"] = False
    bundle.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="real_model_derived"):
        load_activation_bundle(bundle)
