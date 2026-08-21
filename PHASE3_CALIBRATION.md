# Phase 3A-R — local-shard continuous calibration

## Phase 3C — Qwen activation INT8-g32 and mixed-expert calibration (2026-08-11)

## Phase 3D — expert-level mixed precision and T2V audit (2026-08-11)

`scripts/phase3d_expert_sensitivity.py` streams the existing real Qwen bundle
through the BF16 L2--L37 trajectory and scores each selected
`(layer, head, expert)` from probability-weighted usage, inverse Top-6/Top-7
margin exposure, and directly measured selected-expert BF16/INT6 output error.
The derived complete 110,592-expert plan keeps all control/dense/shared paths
high precision, promotes 18,129 highest-risk experts to INT8-g32 and retains
92,463 at INT6-g32.  Its exact payload is 99,582,197,760 B main MoE +
10,675,138,816 B known non-MoE = **102.685 GiB**, within the 105-GiB target.

The exact map was independently free-route validated at every L2--L37 layer
against BF16: worst full-block rel-L2 **.03700197**, worst expert-MoE rel-L2
**.24256761**, 1,040 Top-6 set divergences and minimum mean Jaccard
**.91701681**.  Therefore `expert_precision_plan.json` has numerical gate
**BLOCKED_ROUTE_INSTABILITY**; it is an analysis artifact, not conversion
authorization.

Official minimal 272p T2V is Preview-only 448×256 (no Refiner), but the
official engine still initializes `vae/Wan2.2_VAE.pth`, decodes audio with
`stable-audio-open-1.0`, and decodes video with `turbo_vae`.  Those missing
official assets total about 10 GiB beyond existing Preview + text encoder.
They were **not downloaded**: official inference is CUDA/NCCL while this
project has only a layer-streamed MLX transformer, and the 212-GiB BF16
Preview cannot fit resident on a 128-GB Mac.  A truthful local E2E harness is
blocked on implementing streamed sampling plus VAE/audio/Turbo decoder glue;
no full-BF16 fit is claimed.

Phase 3C reuses, without invoking Qwen again, the real encoder-derived bundle
`results/phase3b/capture-qwen35-hidden-minus-3.npz`.  It streams only local
checkpoint slices and does not download or bulk-convert any weights.  The
scanner maintains independent free-route BF16, INT8-g32 and mixed trajectories;
router/gate/bias, MHC/control, dense and shared-expert paths remain BF16/F32.

The completed Mac result is
`results/phase3c/qwen35-hidden-minus-3-l2-l37/phase3a-r.jsonl` (36 layers,
one 17-token Qwen-text bundle, 204 Top-6 decisions per candidate/layer).
It records each candidate/layer's full-block and expert-MoE relative L2,
Top-6 divergence count and mean Jaccard.  Worst values over L2--L37 are:

| candidate | full-block rel-L2 | expert-MoE rel-L2 | Top-6 divergences | min mean Jaccard |
|---|---:|---:|---:|---:|
| INT8-g32 | .03739596 | .24756412 | 1,008 | .90686275 |
| A: INT6 L2--16, INT8 L17--37 | .03752393 | .26611003 | 1,055 | .89495798 |
| B: INT6 L2--29, INT8 L30--37 | .03731323 | .27689055 | 1,023 | .90371148 |
| threshold from prior INT6 trace | .03909506 | .25472537 | 1,052 | .89950980 |

The threshold candidate uses INT6-g32 only at L2 (max full-block L2 ≤ .02 and
zero Top-6 changes in the existing INT6 trace) and INT8-g32 for L3--L37.  Its
`precision_plan.json` is deliberately non-approving.  Exact header-derived
payload accounting is **121,550,929,920 B** main MoE + **10,675,138,816 B**
known non-MoE = **132,226,068,736 B (123.145 GiB)**, leaving only
**5,212,884,736 B (4.855 GiB)** below 128 GiB.  It is payload-feasible only;
it is not a practical 128-GB full-runtime configuration once MLX workspace,
activations and the local Qwen encoder are included.  Do not bulk-convert.

> **Supersedes the old six-layer remote/stratified scan as the Phase 3A
> decision input.** The old material below is retained as historical bounded
> evidence only; it is not a 36-layer trajectory.

## Current design and honest scope

Phase 3A-R streams the official local Preview checkpoint one transformer MoE
layer at a time (`2..37`). The Mac-local checkpoint is:

```
/path/to/magi2-mlx/weights/MAGI-2-preview/preview/model.safetensors.index.json
```

Set `MAGI2_LOCAL_CHECKPOINT` to that index (or pass `--checkpoint`).
`LocalMagi2CheckpointIndex` resolves names to files and `LocalShardReader`
uses safetensors metadata/slices: dense tensors are loaded only when a block
requires them and main-MoE loads materialize exactly one packed axis-0 row.
It maintains a tiny opened-shard LRU (default 3). There is no HTTP dependency
in this mode and no whole-shard materialization.

Inputs remain explicitly **synthetic/deterministic PreAdapter proxies, NOT
real VAE/Qwen encoder-derived latent**. This framework does not claim a gate
PASS, and router/gate/bias/MHC/control/dense/shared paths remain BF16/F32;
only the selected main-expert execution is compared as BF16 vs INT6-g32.

## Phase 3B — real-model activation bring-up (2026-08-11)

Official source is pinned at SandAI `MAGI-2-preview` commit
`f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`.  The official inference path is:

`prompt -> Qwen3.5 tokenizer/text encoder (5120)` plus `torch.randn` video
latent `(48)` and audio latent `(64)` -> `Magi2PreviewDataProxy` packed tokens,
coordinates and modality map -> checkpoint `Transformer.pre_adapter`
(video/text/audio linear projectors) -> `(T, 4*3072=12288)` block input ->
MHC/transformer blocks -> post-adapter.  Timestep schedules and modality map
are supplied by the sampler/data proxy; the Preview code's default T2V video
and audio latent **start from Gaussian noise**, while VAE is only required for
reference-image encoding/decoding.

The Mac Preview index contains both `pre_adapter.{video,text,audio}_embedder`
and `post_adapter` weights in `model-00002-of-00056.safetensors`; it contains
1,371 tensors, not merely `block.layers.*`.  The release separately publishes
the following dependencies (official README sizes): Qwen3.5-27B text encoder
56 GiB, video VAE 3 GiB, audio VAE 5 GiB and Turbo VAE decoder 2 GiB.

### Genuine Qwen3.5 text activation calibration (2026-08-11)

The fully downloaded Mac-local encoder at
`weights/MAGI-2-preview/text_encoder` was used without network access.  Its
official config is Qwen3.5, 64 layers, hidden width 5120.  The capture script
uses the official tokenizer behavior (including its CJK pre-tokenizer), calls
the official `Qwen3_5TextModel` interface with `output_hidden_states=True`,
takes **`hidden_states[-3]`**, then applies the actual Preview
`pre_adapter.text_embedder.weight` `(12288,5120)` and bias.  The bounded prompt
produced 17 text tokens and a `(17,12288)` bundle with modality `2`.

The local Transformers 5.3 build exposes an outer `Qwen3_5Config` incompatibly
to its text-only loader; the capture utility first uses the official
`Qwen3_5TextModel` path and, only for that known `vocab_size` configuration
error, falls back to the same checkpoint's
`Qwen3_5ForConditionalGeneration.model.language_model`.  This is still the
official text submodel, not a substitute encoder.  All model inputs and
weights remain local; no VAE, sampler, generation, or quantization ran.

The adjacent manifest pins SHA-256 values for the MAGI checkpoint/index shard
and the Qwen config, tokenizer, tokenizer config and safetensors index.  It
asserts `real_model_derived: true` and `real_encoder_derived: true`; the
activation loader rejects an encoder bundle unless it contains both the
`hidden_states[-3]` provenance and the text-encoder-index SHA-256.

| run | full-block rel-L2 | expert-MoE rel-L2 | Top-6 set divergences | mean Jaccard |
|---:|---:|---:|---:|---:|
| L2 | .00099235 | .01958659 | 0 / 204 | 1.000000 |
| L3 | .00224888 | .03973488 | 3 / 204 | .995798 |
| L4 | .00324461 | .04157365 | 2 / 204 | .997199 |

Because the bounded harness was valid (real encoder-derived input, real
projector, independent free routes and complete provenance), the diagnostic
continued through L2--L37.  Across all 7,344 decisions it observed **1,027**
Top-6 set divergences.  The worst full-block rel-L2 was **.03750628** at L37;
the worst expert-MoE rel-L2 was **.26657468** at L35; the minimum mean Jaccard
was **.896359** at L37.  Peak MLX memory was 2,101,650,040 B.  This is a
calibration result, not a conversion authorization: keep all main experts
BF16 and set the gate **BLOCKED_INT6_G32_ROUTE_INSTABILITY** until a separate
approved precision strategy addresses the observed free-route drift.

Mac artifacts (not copied into git) are
`results/phase3b/capture-qwen35-hidden-minus-3.{npz,json}` and
`results/phase3b/qwen35-hidden-minus-3-l2-l37/`.  SHA-256: capture NPZ
`6c1c78dc6dc55888f6225550f807c22f68469d3d0132002cc0593724d3946b71`,
manifest `f5ad72bce01fdb2502d632314d53f1def37a265b61d907eafc8d5292aaec5953`,
and JSONL `543ebef7df8ccfeb30c81ad8e8f0568b994fe21dcefa5a1ddeb0a216d7a6e0d1`.

`scripts/capture_real_activations.py` therefore captures the smallest truthful
case: a deterministic, video-only selection of official initial 48-channel
Gaussian latent tokens with `patch_size=1`, passed through actual checkpoint
`pre_adapter.video_embedder.weight/bias`.  It emits adjacent version-1 NPZ and
JSON manifest files with checkpoint/shard SHA-256, source commit, prompt,
seed, timestep, shape and explicit contracts:

* `real_model_derived: true` — official checkpoint PreAdapter weights produced
  the `(T,12288)` activation.
* `real_encoder_derived: false` — Qwen/tokenizer/VAE were intentionally absent;
  this is not claimed to be text- or VAE-encoder-derived.

Capture and bounded scan commands (run only after the Mac `.venv` has project
dependencies):

```bash
cd /path/to/magi2-mlx
.venv/bin/python scripts/capture_real_activations.py \
  --checkpoint weights/MAGI-2-preview/preview/model.safetensors.index.json \
  --output results/phase3b/capture-video-noise.npz --tokens 3 --seed 20260811
MAGI2_LOCAL_CHECKPOINT="$PWD/weights/MAGI-2-preview/preview/model.safetensors.index.json" \
  .venv/bin/python scripts/phase3a_local_stream.py --activation-bundle \
  results/phase3b/capture-video-noise.npz --layers 2-2 --output-dir results/phase3b/l2
```

The streamer's numerical comparison remains free-route BF16 versus INT6-g32;
it still records full-block and expert-MoE relative-L2, Top-6 set divergence/
Jaccard and MLX peak memory.  It now accepts repeatable `--activation-bundle`
arguments, preserves JSONL plus atomic resume state, and refuses a bundle that
does not assert `real_model_derived: true`.

### Mac result: one captured video-noise sample, free-route BF16 vs INT6-g32

Capture succeeded at
`/path/to/magi2-mlx/results/phase3b/capture-video-noise.{npz,json}`
with `(3,12288)` float32 tokens, seed `20260811`, modality `0`, timestep
`1000.0`.  The shard was read lazily (the shard itself is 4.8 GiB, but only the
two projector tensors were materialized).  No auxiliary model weights were
downloaded.

| layer | full-block rel-L2 | expert-MoE rel-L2 | Top-6 set divergences / 36 | mean Jaccard | peak MLX memory |
|---:|---:|---:|---:|---:|---:|
| 2 | .00796860 | .01496258 | 0 | 1.000000 | 776,318,616 B |
| 3 | .03610964 | .11405625 | 4 | .968254 | 776,318,616 B |
| 4 | .04540545 | .21250337 | 8 | .936508 | 776,318,616 B |

Layer 2 is a successful bounded implementation smoke.  The earlier
video-noise-only continuous path diverged at layer 3; it remains historical
evidence only.  The genuine Qwen-derived result above supersedes its
"download approval" prerequisite and includes the requested L2..L37
diagnostic; it still does **not** authorize any conversion.

For each layer, the harness loads dense weights once, processes every active
`case × modality × precision` state, then releases the block/reader/cache.
BF16 and INT6 have independent free-route trajectories—routes are never
forced. It records pre-router, attention, MoE and full-block rel-L2/max-abs,
Top-6 set divergence/Jaccard, 6th-vs-7th margins, local-I/O/cache telemetry,
wall time and peak MLX memory.

## Mac commands

Bounded two-layer smoke (safe implementation check; not a calibration result):

```bash
cd /path/to/magi2-mlx
MAGI2_LOCAL_CHECKPOINT="$PWD/weights/MAGI-2-preview/preview/model.safetensors.index.json" \
  .venv/bin/python scripts/phase3a_local_stream.py --layers 2-3 --output-dir results/phase3a-r-smoke
```

Full manual run (do **not** start it as part of implementation validation):

```bash
cd /path/to/magi2-mlx
MAGI2_LOCAL_CHECKPOINT="$PWD/weights/MAGI-2-preview/preview/model.safetensors.index.json" \
  .venv/bin/python scripts/phase3a_local_stream.py --output-dir results/phase3a-r \
  |& tee results/phase3a-r/run.log
```

After an interruption, resume from the last atomically checkpointed layer
without duplicate JSONL rows or replaying earlier layers:

```bash
MAGI2_LOCAL_CHECKPOINT="$PWD/weights/MAGI-2-preview/preview/model.safetensors.index.json" \
  .venv/bin/python scripts/phase3a_local_stream.py --output-dir results/phase3a-r --resume \
  |& tee -a results/phase3a-r/run.log
```

Artifacts are `results/phase3a-r/phase3a-r.jsonl` (one record/layer),
`phase3a-r.progress.json`, and `phase3a-r.states.npz` (tiny BF16/INT6
activation trajectories). Inspect with `tail -f results/phase3a-r/run.log` or
`cat results/phase3a-r/phase3a-r.progress.json`. Derive a non-approving
machine plan after completion:

```bash
.venv/bin/python scripts/derive_precision_plan.py results/phase3a-r/phase3a-r.jsonl \
  --output results/phase3a-r/precision_plan.json
```

The plan is only a threshold-based sensitivity classification; it explicitly
keeps control paths high precision and has `gate_approval: false`. It performs
no checkpoint conversion.

## Recovered 2026-08-11 Mac result and interpretation

The local-shard run completed with `rc=0` at 00:06:50 JST. Its progress file
records layer 37 as completed; `phase3a-r.jsonl` has 36 rows (144 entries) and
the state archive has eight `(3, 12288)` `float32` BF16/INT6 trajectories.
Every row below summarizes all four entries (two deterministic proxy cases ×
modalities 0/1): `max L2` is the largest full-block relative-L2; `Σ/entry` is
total / greatest per-entry Top-6 set divergence; J is the minimum mean Top-6
Jaccard; and B/I are the smallest BF16/INT6 sixth-vs-seventh margins.

| layer | max L2 | Σ/entry | J | B/I margin |
|---:|---:|---:|---:|---:|
| 2 | .011325 | 0/0 | 1.000000 | .00001043/.00001043 |
| 3 | .064423 | 19/6 | .952381 | .00000244/.00001216 |
| 4 | .073921 | 38/19 | .849206 | .00001293/.00001931 |
| 5 | .072663 | 45/19 | .849206 | .00000322/.00005952 |
| 6 | .069348 | 28/11 | .912698 | .00001001/.00000346 |
| 7 | .069078 | 36/16 | .873016 | .00000048/.00001267 |
| 8 | .070188 | 36/11 | .906746 | .00003043/.00002122 |
| 9 | .070587 | 33/12 | .898810 | .00002500/.00016119 |
| 10 | .061660 | 35/15 | .875000 | .00000775/.00000310 |
| 11 | .054000 | 25/8 | .936508 | .00008133/.00002769 |
| 12 | .059601 | 31/12 | .904762 | .00013706/.00008550 |
| 13 | .062504 | 29/10 | .920635 | .00007480/.00007525 |
| 14 | .063754 | 36/14 | .876984 | .00004184/.00004312 |
| 15 | .062932 | 34/11 | .912698 | .00005102/.00000441 |
| 16 | .063277 | 38/14 | .888889 | .00002128/.00001571 |
| 17 | .063186 | 26/12 | .904762 | .00013152/.00004064 |
| 18 | .065399 | 47/13 | .896825 | .00006244/.00000456 |
| 19 | .066132 | 35/11 | .912698 | .00008914/.00007614 |
| 20 | .065281 | 27/11 | .912698 | .00000522/.00005193 |
| 21 | .067159 | 31/11 | .912698 | .00010452/.00008649 |
| 22 | .067955 | 54/18 | .857143 | .00000274/.00005502 |
| 23 | .068826 | 47/14 | .882937 | .00003457/.00000042 |
| 24 | .069702 | 43/13 | .890873 | .00011826/.00000608 |
| 25 | .070989 | 47/17 | .865079 | .00000370/.00007153 |
| 26 | .080065 | 42/14 | .882937 | .00002652/.00004512 |
| 27 | .078646 | 51/16 | .867063 | .00005621/.00006464 |
| 28 | .079234 | 61/17 | .859127 | .00011522/.00007114 |
| 29 | .081574 | 48/17 | .865079 | .00004014/.00003040 |
| 30 | .085900 | 66/20 | .829365 | .00017223/.00002998 |
| 31 | .090287 | 57/19 | .837302 | .00001958/.00028685 |
| 32 | .092084 | 48/16 | .855159 | .00004554/.00001100 |
| 33 | .110565 | 48/17 | .859127 | .00006735/.00010152 |
| 34 | .119477 | 60/25 | .777778 | .00008756/.00001967 |
| 35 | .123756 | 55/21 | .821429 | .00000364/.00011757 |
| 36 | .135384 | 65/23 | .789021 | .00013244/.00000089 |
| 37 | .157498 | 78/29 | .718915 | .00010318/.00005138 |

Across all 5,184 decisions there are 1,499 set divergences. The worst
full-block relative-L2 is .157498 (layer 37). By entry, max/mean L2 and total
divergence are: random m0 `.135267/.057599`, 409; random m1 `.053292/.042442`,
251; structured m0 `.157498/.064030`, 425; structured m1 `.078267/.066737`,
414. The sensitive tail is 30–37, especially 34–37; divergence starts at
layer 3. Layer 2 alone meets `.02` plus zero route-change mechanically, but
that synthetic-proxy classification is not production approval. This is
accumulated free-route trajectory error, not isolated per-layer quantization
noise.

**128GB Apple Silicon recommendation:** retain router, router bias/gate,
MHC/control, and dense/shared paths in BF16/F32. Do **not** bulk-convert main
experts: the production recommendation is BF16 for every layer, even though
layer 2 is an experimental INT6-g32 candidate. A later bounded INT6-g32
experiment needs real encoder/VAE-derived activation calibration and fresh
free-route checks. Gate: **BLOCKED_PENDING_REAL_ACTIVATION_CALIBRATION**.
Inputs are synthetic deterministic PreAdapter proxies, not real encoder/VAE
activations, therefore this is not a final production-quality gate.

---

# Historical Phase 3A — calibration and sensitivity gate

## Scope and calibration honesty

The official Preview contract is a 40-layer, 3072-hidden transformer with a
four-stream PreAdapter output of `(T, 12288)`.  Its public configuration also
specifies 48 video latent channels, 64 audio latent channels, Qwen3.5 text
features of width 5120, VAE stride `(8,16,16)`, `t_patch_size=1`,
`patch_size=1`, `audio_latent_fps=25`, `time_pos_fps=3.125`, and no extra time
token.  Packed transformer tokens retain modality semantics (video/audio/text
and optional reference-image tokens).

This checkout intentionally has none of the VAE, audio VAE, Qwen text encoder,
or Preview input-projection weights.  A true VAE/text-encoder-derived hidden
state therefore cannot be produced without downloading missing, large weights.
No test here calls random data “real”.

`magi2_mlx.calibration` supplies two deterministic **non-real** input classes:

| case | input class | what is retained | limitation |
|---|---|---|---|
| `random-baseline-s20260812` | `synthetic-random-baseline` | exact `(T,4*3072)` PreAdapter width | IID normal, no encoder/projection provenance |
| `structured-s20260813` | `official-structure/latent-shaped-synthetic` | packed tokens, four virtual streams, token and stream correlation | synthetic proxy, not a VAE/audio/text activation |

Both run modalities 0 and 1.  RoPE token positions retain the official
transformer head width (128); the harness deliberately does not invent an
unverified VAE/text projection or timestep embedding.

## Recovered completed Mac result (do not confuse with a gate pass)

`tests/test_phase3_int6_mlx.py`, run on Mac MLX/Metal with `T=3`, seed
`20260812`, layers `2 -> 3 -> 4`, and two modalities, completed as follows.
All expert rows/dense tensors were bounded HTTP Range reads; no shard was
downloaded.

| modality | L2/L3/L4 Top-6 **set** divergences (of 36) | L2/L3/L4 full-block relative L2 |
|---|---|---|
| 0 | `0/36`, `4/36`, `8/36` | `0.008285`, `0.042774`, `0.047613` |
| 1 | `0/36`, `0/36`, `2/36` | `0.010324`, `0.012540`, `0.018024` |

The raw Mac log records route boundary margins for every divergent case.  The
test passed (`1 passed in 5305.37s`) and peak MLX memory was `1,582,688,460 B`.
That confirms the bounded test completed; it **does not** mean the
quantization gate passed: free sequential routes still changed at layers 3/4.

## Stratified scan design

`tests/test_phase3_sensitivity_mlx.py` selects all 36 Preview MoE layers from
the official config's `2..37` range by a six-layer early/middle/late subset:
`2, 3, 4, 14, 25, 37`.  For each input class/modality it records, versus BF16:

* BF16 reference against expert-only INT4-g32 and INT6-g32;
* pre-router hidden, attention, expert-MoE, and full-block relative-L2/max-abs;
* Top-6 **set** divergences/rates and each divergent 6/7 biased-score margin;
* a real short sequential window only for `2 -> 3 -> 4`.

Layers 14/25/37 are explicitly `isolated-layer` probes.  They reset to the
same labelled input; the harness never skips hidden transformer layers and
pretends the resulting jump is a sequence.  Thus neither result proves
36-layer stability.  Run only on the dedicated Mac environment:

```bash
MAGI2_RUN_PHASE3A=1 .venv/bin/python -m pytest -q -s tests/test_phase3_sensitivity_mlx.py
```

## Storage and initial policy

The exact main-expert inventory (36 MoE layers × 12 heads × 256 experts;
`W_gate`, `W_up`, `W_down`) is **63.281 GiB INT4-g32** or **88.594 GiB
INT6-g32**, a **+25.313 GiB** delta.  Dense/MHC/router/shared experts are
excluded from those figures.

The header-only `scripts/phase3_inventory.py` completed on the Mac with 56
safetensors-header Range reads and no tensor payload reads.  It measured:

| class | exact header-derived payload |
|---|---:|
| main MoE experts | 202.500 GiB (217,432,719,360 B) |
| transformer non-main-MoE | 9.697 GiB (10,412,224,704 B) |
| non-transformer | 0.245 GiB (262,914,112 B) |
| total | 212.442 GiB (228,107,858,176 B) |

This is a storage/accounting baseline, not a claim about resident allocator
pages, quantization metadata, or activations.

**Conservative initial limited-pilot policy:** INT6-g32 for the 34 unflagged
main-MoE layers, BF16 for the currently measured route-changing Layers 3 and
4, and no INT4 default.  (The six-layer scan may add layers, never silently
downgrade them.)  This is derived from the observed free-route set changes at
L3/L4, rather than an arbitrary error threshold.  Uniform layers make the
main-MoE calculation exact: `34/36 * 88.594 + 2/36 * 202.500 = 94.922 GiB`.
Adding the exact 9.942-GiB non-main inventory yields a **104.864-GiB
payload-only full-resident lower bound**.  It leaves about 23.136 GiB on a
128-GiB M5 Max before quantization metadata for other tensors, MLX allocator
overhead, activations and runtime buffers: plausible but tight, not a fit
guarantee.  Bounded stream/cache loading lowers resident weights substantially
but requires measured cache/latency validation.

## Gate

**Phase 3 bulk conversion: CONDITIONAL PASS only for a limited conversion
pilot; full conversion is BLOCKED.**  The completed three-layer run uses
synthetic input and already records free-route set replacements.  The smallest
next validation is the committed six-layer/two-case/two-modality scan above,
then a true encoder-derived PreAdapter capture if the required official
upstream weights can be made available without violating the bounded-download
constraint.
