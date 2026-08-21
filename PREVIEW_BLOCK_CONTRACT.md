# MAGI-2 Preview Transformer / MHC block contract

**Status:** official Preview architecture is now sufficiently specified to
implement Phase 2D.  This document applies only to SandAI's public
`MAGI-2-preview` source at `f68a0f9` (2026-08-06), its
`configs/magi2_preview.json`, and the Preview Layer-2 safetensors index and
headers.  It does **not** import a daVinci-MagiHuman contract.

## Fixed Preview configuration

| field | value | evidence |
|---|---:|---|
| transformer layers / hidden width | 40 / 3072 | Preview config |
| MHC streams `N` / per-stream width `C` | 4 / 3072 | config + PreAdapter virtual expansion + `hidden_states.reshape(T, N, -1)` |
| attention Q/KV heads / head width | 24 / 24 / 128 | config + `Attention` |
| attention | QKV is `24*128 + 2*24*128 = 9216`; no GQA repetition | source + header |
| MoE heads / head width | 12 / 256 | config + `CoreMultiHeadMoE` |
| experts per MoE head / Top-K | 256 / 6 | config |
| router | sigmoid, select with `score + expert_bias`, gather **unbiased** sigmoid scores, L1-normalize, multiply `4.9` | config + `flash_mh_moe/route.py` |
| MoE / shared intermediate width | 1280 / 1280 | config |

The PreAdapter uses `virtual_width_factor = N`, so it produces `(T,12288)`
from incoming modalities. All token tensors are packed as `(T, width)` after
the outer modality permutation. `T` is the total packed token count; it is not
a fixed batch or sequence dimension. Layer 2 is a MoE layer and is **not** a multimodal layer
(`mm_layers = 0,1,38,39`), though its MoE creates three-way modality-specific
shared-expert weights; its `ModalityDispatcher` is still passed through.

## Exact Layer-2 forward order

Let `s0 = reshape(hidden_states, (T, 4, 3072))`; this reshape is mandatory and
requires contiguous `hidden_states` of width 12288. This width comes from the
official PreAdapter virtual expansion.

1. **MHC pre-attention.** Flatten `s0 -> (T,12288)`, apply `mhc_norm`
   (RMSNorm; its float32 scale is used as `weight + 1`), then
   `h = normed @ mhc_phi_fused_attn`, shape `(T,24)`.  Split it as
   `h_pre (T,4)`, `h_post_raw (T,4)`, and `h_res_raw (T,4,4)`.
   `h_pre = sigmoid(alpha_pre_attn * (1/sqrt(3072)) * h_pre_raw + bias_pre_attn)`.
   Contract each stream: `attn_in[t,c] = sum_n h_pre[t,n] * s0[t,n,c]`, giving
   `(T,3072)`. This is a **4-to-1** stream contraction, not a residual add.
2. **Attention.** `attention.pre_norm(attn_in)` -> `(T,3072)`, exactly matching
   the official dense attention checkpoint input width.
3. **Attention internals (authoritative source sequence).** From pre-norm
   `x`, calculate `g = linear_g(x)` and `qkv = linear_qkv(x)`.  Split Q/K/V
   on dim 1 as `(3072, 3072, 3072)` then view Q/K/V as `(T,24,128)`.
   Apply per-head `q_norm` / `k_norm` in float32, inverse modality-permute,
   apply element-wise RoPE, then varlen FlashAttention-3 with `sinks (1,24)`.
   Re-permute, multiply each Q-head output by `sigmoid(g.reshape(T,24,1))`,
   flatten to `(T,3072)` BF16, then `linear_proj` -> attention output.
   `linear_g.weight` `(24,3072)` is therefore precisely **one scalar gating
   logit per query head**, projected from the attention pre-norm input.  It is
   neither a router nor a 24-group MoE weight.
4. **MHC attention residual bridge.**
   `h_post = 2*sigmoid(alpha_post_attn * scale * h_post_raw + bias_post_attn)`
   (shape `(T,4)`); calculate `h_res` by applying affine scale/bias to
   `h_res_raw` then 20 Sinkhorn–Knopp iterations (shape `(T,4,4)`).  Set
   `s1[t,i,c] = sum_j h_res[t,i,j]*s0[t,j,c] + h_post[t,i]*attn_out[t,c]`.
5. **MHC pre-MLP.** Repeat step 1 with `s1`, `mhc_norm`, and
   `mhc_phi_fused_mlp`, producing `mlp_in (T,3072)` and retaining the post/res
   raw values for the final bridge.
6. **MoE MLP.** Official code does `norm_output = mlp.pre_norm(mlp_in)`,
   `moe_input = split_linear(norm_output)`, `moe_out = moe_mlp(moe_input)`,
   `moe_out = merge_linear(moe_out)`, and adds a shared-expert result:
   `mlp_out = moe_out + shared_expert_forward(norm_output)`.
   With the published config, `split_merge_intermediate_size=None`, so split
   and merge are 3072-to-3072.  They are not QKV splitting; they form the
   optional MoE input/output adaptation boundary.
7. **Multi-head sparse MoE.** View `moe_input (T,3072)` as `(T,12,256)`.
   Reshape packed `gate (3072,256)` to `(12,256,256)` and compute
   `router_logits[h,t,e] = dot(x_heads[t,h], gate[h,e])` in float32.  Choose
   Top-6 using sigmoid score plus `expert_bias[h,e]`; take probabilities from
   the **unbiased** sigmoid score, L1-normalize the selected six and scale
   each by 4.9.  Global expert id = `head*256 + expert`.  For every selected
   pair: gather token rows, `W_gate` GEMM + `W_up` GEMM -> SwiGLU7 -> `W_down`
   GEMM, multiply route probability, scatter-add.  Output remains
   `(T,12,256)` then reshapes to `(T,3072)`.
8. **Shared experts.** Calculate both `shared_expert_fc1(norm_output)` and a
   modality-dispatched `modality_specific_shared_expert_fc1(norm_output)`;
   concatenate, SwiGLU7, split into two 1280-wide tensors, FC2 each, add.
   The latter checkpoint tensors have `3*out_features` rows because
   `CustomGroupedLinear` selects one of three modality-specific matrices by
   dispatcher group; Layer 2's normalizations/attention are single-pattern.
9. **MHC MLP residual bridge.** Convert the retained MLP post/res raws as in
   step 4, returning `s2[t,i,c] = sum_j h_res_mlp[t,i,j]*s1[t,j,c] +
   h_post_mlp[t,i]*mlp_out[t,c]`. Flatten `(T,4,3072)` back to `(T,12288)`;
   the outer PostAdapter consumes this virtual-width representation.

MHC is thus “multi-stream hyper-connection”: it creates input stream mixtures
and learned, Sinkhorn-normalized residual stream mixtures around *each*
single-stream attention/MLP computation.  There is no standard `x + attn(x);
x + mlp(x)` residual in the real block.

## Checkpoint mapping and loading rules

`magi2_mlx.preview_contract.LAYER2_TENSOR_SHAPES` is the executable header
contract; its validator needs only safetensors JSON headers.  The authoritative
observed Layer-2 groups are:

| group | official name pattern / shape / dtype | loading |
|---|---|---|
| attention norms/sinks | `attention.{pre_norm,q_norm,k_norm}.weight` F32 `(3072)/(128)/(128)`; `sinks` F32 `(1,24)` | small Range, keep F32 |
| attention dense | `linear_g` BF16 `(24,3072)`; `linear_qkv` BF16 `(9216,3072)`; `linear_proj` BF16 `(3072,3072)` | Range-lazy; retain BF16 |
| MHC | six alpha F32 `(1,)`, four vector bias F32 `(4,)`, two residual bias F32 `(4,4)`, `mhc_norm` F32 `(12288,)`, two `mhc_phi_fused_*` F32 `(12288,24)` | Range-lazy; never INT4 |
| MoE plumbing | `mlp.pre_norm.weight` F32 `(9216,)`; split/merge BF16 `(3072,3072)` | pre-norm has 3 modality weights in checkpoint; Range-lazy |
| router | `moe_mlp.gate` F32 `(3072,256)`, `router.expert_bias` F32 `(3072,)` | Range-lazy; keep F32 |
| selected MoE experts | `W_{gate,up}` BF16 `(3072,256,1280)`, `W_down` BF16 `(3072,1280,256)` | existing per-row HTTP Range loader; INT4 permissible only here |
| shared experts | shared FC1/FC2 BF16 `(2560,3072)/(3072,1280)`; modality FC1/FC2 BF16 `(7680,3072)/(9216,1280)` | Range-lazy; BF16 until accuracy validation |

All shapes above come from headers of `model-00001/18/19-of-00056` and no
payload/full checkpoint was downloaded.  Safetensors weight layout is
`(out_features, in_features)` for dense PyTorch `F.linear`; existing INT4 MoE
loader handles its documented per-expert transpose for MLX.

## Phase 2D minimum implementation sequence

1. Implement CPU/MLX MHC primitives from the exact formulas above and tests
   for stream contraction, Sinkhorn residual mixing and shape failure.
2. Correct `router_topk` to official sigmoid+bias+normalize+4.9 semantics,
   then Range-load Layer-2 router/bias plus six selected rows per MoE head.
3. Bind dense attention, split/merge and shared-expert
   tensors, then test a one-layer forward against an official PyTorch CPU
   reference using bounded tensor reads.
