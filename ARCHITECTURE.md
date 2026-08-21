# Phase 1 architecture

Scope: a single-process MLX/Metal Preview-transformer core for a 128 GB Apple
Silicon host.  The acceptance path is base-model 272p T2V MP4; Refiner,
1080p, ComfyUI, weight download and conversion are explicitly out of scope.

The official Preview config has 40 layers, `hidden_size=3072`, 24 query heads
of dimension 128, 256 experts with top-6 routing, and MoE on layers 2--37.
Phase 1 preserves the dense tensor contracts: RMSNorm -> Q/K RMSNorm -> RoPE
-> grouped-query SDPA -> gated projection -> RMSNorm -> SwiGLU7 -> residual.

The production loader will map base dense tensors plus quantized MoE experts
from safetensors to MLX. INT4 is a storage/load format for expert matrices;
activation, norms, RoPE and attention remain bf16/fp32 as MLX requires. This
milestone deliberately provides a dense `TransformerBlock` skeleton and no
router/checkpoint loader: routing, packed INT4, VAE/text/audio decoding and
sampling are Phase 2.

Official source references (shallow source-only copies, gitignored):
`MAGI-2-preview/configs/magi2_preview.json`,
`MAGI-2-preview/inference/model/magi2_preview.py`, and
`daVinci-MagiHuman/inference/model/dit/dit_module.py`.

## Phase 2E bounded BF16 reference and sequential contract

For a real Preview MoE layer, the same `LazyMagi2ExpertCache` entry owns both
the groupwise-INT4 matrices used by production inference and the original
BF16 `W_gate`, `W_up`, and `W_down` rows fetched by its three HTTP Range
requests.  Consequently the reference does not re-download a tensor and only
substitutes `bf16_forward` for the selected main-expert SwiGLU matrices.
All dense paths (four-stream MHC, attention, norms, router, shared experts,
split/merge and residual bridges) remain the identical bounded Preview path.

`PreviewLayer2.forward_trace` exposes the attention result, main MoE result,
final 4-stream output, router weights and Top-6 indices.  Its BF16 reference
accepts the INT4 call's router `(weights, indices)` directly and dispatches
them without another `router_topk` call.  This makes a BF16-vs-INT4 block
comparison a main-expert quantization measurement rather than a routing
comparison.  `route_for_preadapter_output` separately probes the unforced
route so a sequential INT4/BF16 route split cannot be hidden.

Bounded sequential execution constructs one layer's dense tensors, executes
it, drops the block/traces and calls `mx.clear_cache()` before the next layer.
The expert cache is a 72-entry LRU: one token's 12 heads × Top-6 can remain
resident, while a subsequent distinct layer evicts those keys.  Phase 2E's
real Layer-3 free-route divergence means this design is an error-measurement
and diagnostic path, not authorization for a full checkpoint INT4 conversion.
