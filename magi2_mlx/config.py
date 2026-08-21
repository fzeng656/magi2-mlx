"""Small, dependency-free reader for the official Preview JSON architecture."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    hidden_size: int
    head_dim: int
    num_query_groups: int
    intermediate_factor: int
    activation_type: str
    moe_num_experts: int
    moe_top_k: int
    moe_layers: tuple[int, ...]
    moe_score_func: str
    moe_route_norm: bool
    moe_route_scale: float
    moe_num_heads: int
    moe_expert_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    moe_modality_specific_expert_intermediate_size: int
    mhc_enabled: bool
    mhc_num_stream: int
    mhc_alpha_init: float

    @property
    def num_heads_q(self) -> int:
        return self.hidden_size // self.head_dim

    @property
    def num_heads_kv(self) -> int:
        return self.num_query_groups

    @property
    def mhc_block_width(self) -> int:
        """Transformer width after Preview PreAdapter's MHC virtual expansion."""
        return self.hidden_size * self.mhc_num_stream


def load_model_config(path: str | Path) -> ModelConfig:
    """Load only the fields that determine the base transformer tensor layout."""
    data = json.loads(Path(path).read_text())
    arch = data["arch_config"]
    moe = arch["moe_config"]
    config = ModelConfig(
        num_layers=arch["num_layers"], hidden_size=arch["hidden_size"],
        head_dim=arch["head_dim"], num_query_groups=arch["num_query_groups"],
        intermediate_factor=arch["intermediate_factor"], activation_type=arch["activation_type"],
        moe_num_experts=moe["num_experts"], moe_top_k=moe["top_k"],
        moe_layers=tuple(moe["moe_layers"]),
        moe_score_func=moe["score_func"], moe_route_norm=moe["route_norm"],
        moe_route_scale=moe["route_scale"], moe_num_heads=moe["num_heads"],
        moe_expert_intermediate_size=moe["expert_intermediate_size"],
        moe_shared_expert_intermediate_size=moe["shared_expert_intermediate_size"],
        moe_modality_specific_expert_intermediate_size=moe["modality_specific_expert_intermediate_size"],
        mhc_enabled=arch["mhc_config"]["enable"],
        mhc_num_stream=arch["mhc_config"]["num_stream"],
        mhc_alpha_init=arch["mhc_config"]["alpha_init"],
    )
    if config.hidden_size % config.head_dim:
        raise ValueError("hidden_size must divide head_dim")
    if config.num_heads_q % config.num_heads_kv:
        raise ValueError("Preview GQA requires Q heads divisible by KV heads")
    if config.activation_type != "swiglu7":
        raise ValueError(f"unsupported activation: {config.activation_type}")
    if config.moe_score_func != "sigmoid" or not config.moe_route_norm:
        raise ValueError("Preview sparse MoE requires sigmoid routing with route_norm")
    if not config.mhc_enabled or config.mhc_num_stream < 1:
        raise ValueError("Preview transformer requires enabled MHC streams")
    if config.hidden_size % config.moe_num_heads:
        raise ValueError("Preview MoE requires hidden_size divisible by moe_num_heads")
    return config
