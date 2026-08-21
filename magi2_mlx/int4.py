"""MLX-native INT4 storage and forward path for one expert matrix."""
from __future__ import annotations

from dataclasses import dataclass
import mlx.core as mx


@dataclass
class Int4Linear:
    """One output-by-input matrix quantized with MLX's native groupwise INT4."""
    weight: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int = 32
    bits: int = 4

    @classmethod
    def from_float(cls, weight: mx.array, group_size: int = 32, bits: int = 4) -> "Int4Linear":
        packed, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits)
        return cls(packed, scales, biases, group_size, bits)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, self.scales, self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )
