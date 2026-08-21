from __future__ import annotations

from magi2_mlx.preview_contract import LAYER2_TENSOR_SHAPES, layer_tensor_name, validate_layer2_header


def test_preview_layer2_contract_is_complete_and_header_only():
    header = {
        layer_tensor_name(2, suffix): {"dtype": dtype, "shape": list(shape)}
        for suffix, (dtype, shape) in LAYER2_TENSOR_SHAPES.items()
    }
    validate_layer2_header(header)
    assert layer_tensor_name(2, "attention.linear_g.weight") == "block.layers.2.attention.linear_g.weight"
    assert layer_tensor_name(2, "mlp.moe_mlp.W_down") == "block.layers.2.mlp.moe_mlp.W_down"


def test_preview_layer2_contract_rejects_wrong_qkv_shape():
    header = {
        layer_tensor_name(2, suffix): {"dtype": dtype, "shape": list(shape)}
        for suffix, (dtype, shape) in LAYER2_TENSOR_SHAPES.items()
    }
    header[layer_tensor_name(2, "attention.linear_qkv.weight")]["shape"] = [9215, 3072]
    try:
        validate_layer2_header(header)
    except ValueError as error:
        assert "linear_qkv" in str(error)
    else:
        raise AssertionError("wrong official qkv shape must fail")
