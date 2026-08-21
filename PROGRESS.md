# Progress

## Phase 3B — real-model activation capture (bring-up in progress)

- [x] Pinned and inspected official SandAI source at `f68a0f9`; documented the
  prompt/latent/timestep/modality -> data proxy -> PreAdapter -> `(T,12288)`
  path in `PHASE3_CALIBRATION.md`.
- [x] Verified the Mac's existing official Preview index contains actual
  `pre_adapter` and `post_adapter` checkpoint weights, including video
  projector weight/bias in shard 2; no transformer shard was re-downloaded.
- [x] Added versioned NPZ/JSON capture tool for a deterministic official
  initial-video-noise -> actual PreAdapter capture.  Contract is explicitly
  `real_model_derived=true`, `real_encoder_derived=false`.
- [x] Extended the local L2..L37 streamer to accept captured bundles while
  retaining high-precision control paths, independent BF16/INT6 routes,
  JSONL and atomic resume states.
- [x] Mac dependency bootstrap and one captured `(3,12288)` activation smoke:
  L2 full-block rel-L2 `.00796860`, expert-MoE `.01496258`, 0/36 Top-6 set
  divergences, Jaccard `1.0`, peak MLX `776,318,616 B`.
- [x] Bounded continuous real-model L2..L4 scan: L3/L4 already diverge by
  4/36 and 8/36 Top-6 sets (full-block rel-L2 `.03610964`/`.04540545`).  It
  therefore does **not** pass the real-activation stability gate; no L2..L37
  real scan or conversion was run.
- [ ] Qwen text encoder is an official 56 GiB dependency; it exceeds the 30
  GiB threshold and remains deliberately undownloaded.  Gate remains
  **BLOCKED_PENDING_REAL_ACTIVATION_CALIBRATION** pending an approved,
  encoder-derived conditioning bundle and a renewed short smoke.

## Phase 3A-R follow-up — complete; conversion gate blocked

- [x] Recovered successful Mac local-shard scan: `rc=0`, layers 2–37, 36 JSONL
  rows / 144 synthetic-proxy entries / 5,184 router decisions; resume archive
  is eight `(3,12288)` float32 states.
- [x] Reconciled the tested Mac fixes: `_metric` builds a float32 `ref` before
  `delta`, and NPZ checkpoints cast MLX BF16 outputs to float32 before
  `np.asarray`.
- [x] Full 36-layer interpretation is in `PHASE3_CALIBRATION.md`: layer 2 is
  clean (`.011325`, 0 divergence), changes begin at 3, total divergence is
  1,499, and layer 37 reaches `.157498` (worst Jaccard `.718915`).
- [x] The improved plan keeps router/gate/MHC/control/dense/shared BF16/F32
  and every main-expert layer BF16. No checkpoint conversion was performed.
- Gate: **BLOCKED_PENDING_REAL_ACTIVATION_CALIBRATION**. Inputs are synthetic
  deterministic PreAdapter proxies, not real encoder/VAE-derived activations.

## Phase 3A — calibration + per-layer sensitivity (completed; see follow-up gate)

- [x] Phase 3A-R local-shard streaming framework: local index/path lookup,
  safetensors slice reader with tiny shard-handle LRU, local BF16-row/INT6
  cache reuse, continuous per-case/modality BF16 and free-route INT6 states,
  JSONL + atomic state checkpoint/resume, and non-approving precision-plan
  derivation. The complete 212G local checkpoint is downloaded on the Mac.
- [x] Full continuous Mac 2..37 local-shard scan completed successfully; the
  exact recovered result and its still-unapproved gate are documented above.

- [x] Recovered the completed, previously unharvested Mac `T=3` Layer 2 -> 3
  -> 4 INT6-g32 result.  It is a pytest completion result, **not** a gate pass:
  modality 0 set divergences were `0/36, 4/36, 8/36`, with block rel-L2
  `0.008285, 0.042774, 0.047613`; modality 1 was `0/36, 0/36, 2/36`, with
  `0.010324, 0.012540, 0.018024`.  `1 passed in 5305.37s`; peak MLX memory
  `1,582,688,460 B`.
- [x] Added explicit non-real calibration proxy classes and a Mac-only
  six-layer stratified scan design (`2,3,4,14,25,37`) with two deterministic
  cases and modalities 0/1.  It records INT4/INT6 versus BF16 expert/MoE/full
  metrics, pre-router error, set (not tuple) divergence, and 6/7 margins.
- [x] Added header-only full-index inventory script.  Main MoE storage is
  exactly INT4-g32 `63.281 GiB`, INT6-g32 `88.594 GiB` (`+25.313 GiB`),
  excluding dense/shared/router/etc.
- [x] Full continuous local-shard evidence supersedes the bounded stratified
  design. No bulk conversion is authorized.

## Phase 2C — complete (index-driven lazy Top-6 sparse MoE)

- [x] Added `Magi2CheckpointIndex`: reads only the official Preview index and
  resolves each `(layer, head, expert)` to its three shard URLs.  Packed expert
  names remain official: one `W_gate`/`W_up`/`W_down` tensor with flattened
  row `head * 256 + expert`; the actual layout is 12 heads × 256 experts.
- [x] Added exact bounded-range header reuse and `LazyMagi2ExpertCache` with
  `(layer, head, expert)` keys, LRU eviction, entry/byte caps and hit/miss/load
  accounting.  Default capacity is 12 experts; it never preloads all 256.
- [x] Replaced reference all-expert evaluation with token gather/scatter:
  router softmax → Top-6 → selected-expert token batches → MLX `at[].add()`
  weighted combine.  The small Top-6 index tensor is synchronized only for
  lazy-cache batching; activations and expert GEMMs remain on MLX/Metal.
- [x] Added 256-expert/Top-6 routing equivalence, 12-head layout, index/LRU,
  and official Layer-2 integration coverage.
- [x] Real Mac MLX/Metal: official Preview Layer 2 / Head 0 / Experts 0--5,
  two 256-wide BF16 tokens.  Bounded payload: 18 BF16 rows = 11,796,480 bytes
  (plus index and two safetensors headers); no shard/full-checkpoint download.
  Selected 6; cold cache `h0/m6`, warm `h6/m6`; resident INT4 arrays
  `3,686,400 B`; cold load+forward `28,750.36 ms`, warm sparse forward
  `2.77 ms`; sparse-vs-reference INT4 relative L2 `0.00000000`.
- [x] Mac command: `.venv/bin/python -m pytest -q` -> `11 passed`.

### Phase 2D — complete (bounded real Preview Layer-2 MLX/Metal)

- [x] Official Preview source (`f68a0f9`), config, Layer-2 index and only the
  three relevant safetensors headers establish the real MHC/attention/MoE
  forward order.  `PREVIEW_BLOCK_CONTRACT.md` and the executable
  `preview_contract.py` record names, shapes, dtypes, Range/INT4 policy and
  exact router semantics.
- [x] `linear_g` is confirmed as BF16 `(24,3072)`: a scalar sigmoid gate for
  each of 24 attention heads, not a router.  MoE is 12 independent 256-wide
  head routers using sigmoid+bias selection, L1 normalization and scale 4.9.
- [x] Blocker commit `374ec00` is **resolved**. `PreAdapter` expands to
  `(T,4*3072)`, so MHC contracts to `(T,3072)` per stream and the official
  attention/MLP checkpoint matrices are consistent; daVinci-MagiHuman was not
  used.
- [x] Added `PreviewMHC` with the official four-stream pre-mix, post scaling,
  20-iteration Sinkhorn-Knopp residual mixing and both attention/MLP bridges.
  Its MLX path matches a small CPU NumPy reference (MHC max abs `< 0.004`, the
  expected FP16 stream-output rounding bound); no ordinary residual substitute
  is used.
- [x] Added auditable full-tensor HTTP Range loading for the exact Layer-2
  dense set.  It reuses headers and never downloads a shard: attention/MHC,
  split/merge, router/bias and shared experts were 213,382,456 payload bytes
  plus 65,880 header bytes over 32 tensor requests.
- [x] Added official self-attention: F32 norm/QK norm, RoPE, non-causal SDPA,
  official `sh` attention-sink denominator correction, 24-head `linear_g`
  sigmoid gating, and projection.  `linear_g` remains BF16 and is never used
  as a router.
- [x] Replaced the Phase-2C default router path with Preview sigmoid routing:
  bias affects Top-6 choice only; unbiased selected scores are L1-normalized
  and scaled to 4.9.  Dedicated MLX tests cover bias, Top-6 and scale.
- [x] Real Mac MLX/Metal bounded Layer-2, one deterministic PreAdapter-output
  token `(1,12288)`: output `(1,12288)` BF16; all 12 heads selected/executed
  Top-6 (72 cache misses cold, 72 hits warm), no eviction, INT4 resident cache
  44,236,800 bytes. Dense load 47,079.69 ms; cold block 315,396.46 ms; warm
  block 11.69 ms; MLX peak memory 414,321,504 bytes. Repeat warm output
  relative L2 0.00000000. This self-repeat is determinism only, not a claim of
  zero INT4-vs-BF16 error; the existing one-expert INT4 BF16 reference remains
  the quantization-error measurement.
- Next: Phase 2E should add a bounded multi-token BF16 dense-expert reference
  for end-to-end quantization error, then reuse this one-layer loader across
  additional layers. Do not begin a 40-layer transformer or sampling.

### Phase 2E — complete (bounded BF16-vs-INT4 gate; Phase 3 blocked)

- [x] The real `PreviewLayer2` cache entry now retains the BF16 rows obtained
  by the existing three bounded Range reads as well as its INT4 matrices.  The
  BF16 reference changes **only** the selected MoE main-expert matrices;
  MHC, dense attention, router, shared experts and the residual bridges are
  identical to the INT4 call.  No second shard or checkpoint download is made.
- [x] A direct comparison supplies the INT4 router's exact 12-by-Top-6 indices
  and normalized weights to the BF16 path.  All 12 heads' indices and weights
  are bit-identical in both Layer 2 and Layer 3; this is the quantization
  measurement, rather than a repeat-forward self comparison.
- [x] Real Mac MLX/Metal (`T=1`, modality 0, deterministic PreAdapter output)
  measured Layer 2 attention relative-L2/max-abs `0.000000/0.000000`, MoE
  `0.060655/0.515625`, and block output `0.033904/0.656250`.  The zero
  attention value is expected: it has no INT4 matrices and receives the same
  input in this first comparison.
- [x] The bounded sequential run loaded actual layers 2 then 3.  Layer 3
  (which receives the previous INT4/BF16 outputs) measured attention
  `0.022009/0.125000`, MoE `0.074205/0.378906`, and block output
  `0.034763/0.875000` (relative-L2/max-abs).  Both paths remained finite.
  A free BF16-path route probe matches Layer 2's 12 heads but **does not**
  match Layer 3's; the reference metric above remains route-forced and is not
  contaminated by that divergence.
- [x] Per-layer dense Range payload was 213,382,456 bytes plus 65,880 bytes of
  safetensors headers (Layer 2 load `47,406.54 ms`, Layer 3 `47,762.81 ms`).
  INT4 cold load+forward was `312,386.36/312,857.89 ms` for layers 2/3;
  cache-resident BF16 reference forwards were `12.42/10.31 ms`.  These are
  intentionally separated from the Phase-2D pure INT4 warm forward
  (`11.69 ms`).
- [x] The 72-entry LRU held 44,236,800 bytes INT4 plus 141,557,760 bytes
  retained BF16 reference rows (185,794,560 bytes total).  Layer 2 had 72
  loads then 72 BF16-reference hits; Layer 3 reached 144 loads and 72
  evictions, retaining only 72 entries.  Test peak MLX memory was
  535,404,984 bytes; blocks/traces are released after every layer.
- [x] Mac `.venv/bin/python -m pytest -q -s` -> **17 passed in 1138.48 s**.
- Phase 3 conversion gate: **BLOCK**.  The direct same-route INT4 error is
  material (3.39% Layer-2 and 3.48% after Layer-3 block) and the free
  sequential Layer-3 router already diverges on the one-token probe.  Before
  any large-scale conversion, the minimal next action is to instrument and
  reproduce the per-head Layer-3 route changes (indices and score margins),
  then validate a representative multi-token/multi-modality sequence after
  deciding whether the observed INT4 error requires a higher-fidelity expert
  quantization format.

### Phase 2F — complete (router divergence diagnosis; bounded pilot gate)

- [x] Mac MLX/Metal real `T=2` Layer 2 -> 3 tests cover modality IDs 0 and 1.
  Layer-3 router input error was `0.023362/0.122070` and
  `0.033466/0.156250` (relative-L2/max-abs), respectively.  The router itself
  is F32 sigmoid+bias selection; the perturbation comes from upstream INT4
  expert results.
- [x] On the exact BF16 hidden state, switching only Layer-3 experts to INT4
  preserves every router index/weight.  Forcing the BF16 path's route onto
  the INT4 hidden state reduces block error to `0.031983/0.843750` (modality
  0) and `0.042598/0.812500` (modality 1), while free routes are
  `0.083466/2.468750` and `0.091157/1.773438`.  The hard route replacement is
  therefore material, not a deterministic-repeat artifact.
- [x] True Top-6 membership replacements are 8/24 (modality 0) and 7/24
  (modality 1); the smallest observed biased Top-6/7 margin is `0.0000698`.
  `ROUTER_DIVERGENCE.md` names every swapped head/token/expert and both
  margins.  Ordered Top-6 tuples change 16/24 in each modality, but rank-only
  permutations are explicitly not counted as set divergence.
- [x] MLX rejects group-size 16 (supports 32/64/128).  A no-new-Range INT6-g32
  sweep reduces one expert L2 `0.083442 -> 0.018755`, Layer-2 forced-route
  block L2 `0.033904 -> 0.008023`, and free Layer-3 L2 `0.083466 -> 0.010141`.
  It increases selected-expert storage by 40%; the bounded run retained
  88,473,600 B INT4 plus 123,863,040 B INT6 variants.
- Phase 3 gate: **CONDITIONAL PASS for a bounded pilot only**: use INT6-g32
  for every main MoE expert matrix in Layers 2 and 3; leave dense/MHC/router/
  shared paths BF16/F32.  Before a broader conversion, record INT6 set-level
  route membership and validate a longer multi-token/multi-modality run.

## Phase 2B — complete (real Preview expert + minimal MLX MoE)

- [x] Read the official `preview/model.safetensors.index.json` only (111.8 KB;
  Preview total reported by index: 228,107,858,176 bytes); no full shard/model
  download.
- [x] Mapped official packed-MoE names: `block.layers.<L>.mlp.moe_mlp.W_gate`,
  `W_up`, and `W_down`. The packed axis is `12 heads * 256 experts = 3072`.
- [x] Enforced official shapes: gate/up `(3072, 256, 1280)`, down
  `(3072, 1280, 256)`. The checkpoint stores GEMM matrices `(input, output)`;
  loader transposes them to MLX INT4 `(output, input)` storage.
- [x] Added bounded HTTP Range safetensors loader. For Layer 2 / Head 0 /
  Expert 0 it reads three BF16 rows of 655,360 bytes each (1,966,080 bytes
  total, plus tiny headers), then converts them directly to groupwise INT4.
- [x] Added MLX minimal MoE: softmax router -> top-k -> per-expert dispatch
  mask -> normalized weighted combine. It is intentionally unfused and accepts
  any small expert count; the same API accepts the official 256 experts/top-6.
- [x] Real Mac MLX test: official Layer 2 / Head 0 / Expert 0, 2x256 BF16
  input, INT4 SwiGLU7 forward: relative L2 `0.073730`, forward `8.37 ms`.
- [x] Mac command: `.venv/bin/python -m pytest -q` -> `7 passed in 26.69s`.

## Phase 2A — complete (Mac MLX/Metal)

- [x] Created isolated Mac venv at `/path/to/magi2-mlx/.venv`.
- [x] Verified MLX 0.32.0 on Python 3.11.15 uses `Device(gpu, 0)` for a real Metal matmul.
- [x] Executed MLX RMSNorm, RoPE, GQA SDPA attention, SwiGLU7 and TransformerBlock forward tests on Mac.
- [x] Added safetensors header-only name/shape inspection and small module-name mapping test.
- [x] Added a native MLX groupwise INT4 (`group_size=32`) single-expert linear path.
- [x] Mac test command: `.venv/bin/python -m pytest -q` -> `4 passed in 0.07s`.
- [x] INT4 test (`3x64 @ 64x64`, FP16 reference): relative L2 `0.087036`, max abs `1.851562`.

## Phase 1 — complete

- [x] Inspect official MAGI-2 Preview and daVinci-MagiHuman source only.
- [x] Config loader, RMSNorm, RoPE, GQA SDPA, SwiGLU7 and residual block.
- [x] Deterministic tiny NumPy forward smoke test (MLX unavailable on mac).
- [x] Stable git milestone commit.

## Deliberately deferred

Real router-weight loading, surrounding MoE residual/block integration,
multi-layer/full-checkpoint mapping, text/VAE/audio path, sampler and MP4
emission.

### Phase 3B — genuine Qwen3.5 text activation calibration (complete; no conversion)

- [x] Used the fully local official Qwen3.5 encoder on Mac with the official
  tokenizer path, `output_hidden_states=True`, `hidden_states[-3]`, and real
  `pre_adapter.text_embedder` `(12288,5120)` to create a 17-token,
  encoder-derived `(17,12288)` calibration bundle (modality 2).
- [x] Captured manifest provenance pins the Preview index/shard and Qwen
  config/tokenizer/safetensors-index SHA-256 values; loader tests reject a
  claimed encoder bundle without the layer-selection and index provenance.
- [x] Free-route BF16 vs INT6-g32 L2--L4: full-block rel-L2 `.00099235`,
  `.00224888`, `.00324461`; Top-6 set divergences `0/204`, `3/204`, `2/204`.
- [x] Valid harness proceeded diagnostically through L2--L37: 1,027/7,344
  set divergences, worst full-block rel-L2 `.03750628` (L37), worst expert-MoE
  rel-L2 `.26657468` (L35), minimum mean Jaccard `.896359` (L37).
- [x] Gate is **BLOCKED_INT6_G32_ROUTE_INSTABILITY** for any conversion:
  retain BF16, do not bulk quantize.
- [x] Phase 3C Mac local-shard Qwen activation scan: reused the Phase 3B
  `hidden_states[-3]` bundle without re-encoding; completed L2--L37 for BF16
  versus INT8-g32, A (INT6 L2--16 + INT8 L17--37), B (INT6 L2--29 + INT8
  L30--37), and a threshold-derived path.  All candidates still have large
  free-route drift; generated a non-approving per-layer plan (INT6 only L2,
  INT8 L3--L37).  Exact payload-only estimate is 123.145 GiB, so 128 GB is
  not viable for an end-to-end runtime with Qwen/workspace overhead.
- [x] Phase 3D selected-expert sensitivity and complete 105-GiB mixed plan:
  18,129 INT8 + 92,463 INT6 main experts; exact payload 102.685 GiB.  The
  exact plan's L2--L37 BF16 free-route validation has 1,040 Top-6 changes,
  so gate is BLOCKED_ROUTE_INSTABILITY and no conversion is authorized.
- [x] Official 272p T2V audit: Preview-only 448x256 still requires roughly
  10 GiB VAE/audio/Turbo assets; none downloaded because CUDA/NCCL official
  inference and 212-GiB BF16 Preview cannot be honestly run on this MLX host.
