# Phase 2F — Preview Layer-3 router divergence diagnosis

## Scope and method

Mac MLX/Metal executed a real bounded Preview Layer 2 -> Layer 3 sequence for
two deterministic but distinct PreAdapter tokens (`T=2`) with modality IDs 0
and 1.  Only the selected expert rows, exact dense tensors and safetensors
headers were Range-read; no shard or full checkpoint was downloaded.  Layer 3
records its `split_linear` per-head router input `(T,12,256)`, unbiased
sigmoid scores, biased selection scores, normalized 4.9-scaled weights, and
descending Top-7 boundary.

The comparison is deliberately separated as follows:

1. **Free paths:** INT4 Layer-2 output -> INT4 Layer 3 versus BF16 Layer-2
   output -> BF16 Layer 3.
2. **Same BF16 hidden, INT4 experts:** uses the BF16 Layer-2 output but INT4
   Layer-3 experts.  The 12xTop-6 weights/indices exactly equal the BF16 free
   router result, proving experts are downstream of route selection.
3. **INT4 hidden, BF16 route:** uses the INT4 Layer-2 output with the BF16
   free route supplied verbatim to INT4 experts.  It isolates the effect of
   replacing the route; metrics are not assumed additive.

## Results (relative L2 / max abs)

| modality | router-hidden | same-BF16-hidden INT4-experts | INT4-hidden forced BF16 route | free INT4 block | route-only delta |
|---|---:|---:|---:|---:|---:|
| 0 | `0.023362 / 0.122070` | `0.022329 / 0.531250` | `0.031983 / 0.843750` | `0.083466 / 2.468750` | `0.076902 / 2.015625` |
| 1 | `0.033466 / 0.156250` | `0.025680 / 0.546875` | `0.042598 / 0.812500` | `0.091157 / 1.773438` | `0.080116 / 1.539062` |

Thus the router is not itself quantized: its input perturbation is introduced
by Layer 2's INT4 main experts.  The forced-route numbers establish that a
large part of the free-path block error is the subsequent hard Top-6 choice,
not merely a smooth expert-GEMM error.

## True membership replacements

`ordered Top-6 changed` includes harmless score-rank permutations.  The table
below lists only actual Top-6 set replacements (`entered` is INT4-only;
`exited` is BF16-only), with the biased sixth-minus-seventh score margins.

| modality | token | head | entered / exited | INT4 margin | BF16 margin |
|---:|---:|---:|---|---:|---:|
| 0 | 0 | 2 | `75 / 219` | 0.002975 | 0.001601 |
| 0 | 0 | 9 | `71 / 188` | 0.000724 | 0.001193 |
| 0 | 0 | 11 | `132 / 53` | 0.002443 | 0.001255 |
| 0 | 1 | 0 | `59 / 58` | 0.000486 | 0.001288 |
| 0 | 1 | 3 | `72 / 144` | 0.000674 | 0.002506 |
| 0 | 1 | 4 | `202 / 23` | 0.000241 | 0.000560 |
| 0 | 1 | 8 | `214 / 24` | 0.000695 | 0.002484 |
| 0 | 1 | 10 | `82 / 83` | **0.000070** | 0.001036 |
| 1 | 0 | 5 | `136 / 100` | 0.003905 | 0.001496 |
| 1 | 0 | 7 | `137 / 190` | 0.000723 | 0.001629 |
| 1 | 0 | 8 | `36 / 81` | 0.000422 | 0.001252 |
| 1 | 0 | 10 | `110 / 243` | 0.000949 | **0.000086** |
| 1 | 1 | 0 | `179 / 181` | 0.000907 | 0.002787 |
| 1 | 1 | 1 | `86 / 218` | 0.006285 | 0.003041 |
| 1 | 1 | 2 | `66 / 213` | 0.002429 | 0.005590 |

Membership divergence is `8/24` (33.3%) for modality 0 and `7/24` (29.2%)
for modality 1.  The originally printed ordered tuple changed `16/24` in each
case; the difference is ordering only, not a second set divergence.  The
minimum observed Top-6/Top-7 margin is `0.0000698` (modality 0) and
`0.0000862` (modality 1), which supports a boundary-sensitivity explanation
but does not make the resulting hard expert replacement harmless.

## Precision sweep

MLX 0.32 rejects group size 16; its native supported group sizes are 32, 64
and 128.  INT5/6/8 at group 32 are supported.  The bounded sweep therefore
compares the baseline INT4-g32 to INT6-g32, generated from the same retained
BF16 rows (no extra Range payload).

| candidate | single expert L2/max | Layer-2 forced-route L2/max | Layer-3 free L2/max | router result | expert storage |
|---|---:|---:|---:|---|---:|
| INT4-g32 | `0.083442 / 0.219727` | Phase-2E `0.033904 / 0.656250` | `0.083466 / 2.468750` | 8/24 membership replacements (modality 0) | 88,473,600 B resident in this run |
| INT6-g32 | `0.018755 / 0.046875` | `0.008023 / 0.140625` | `0.010141 / 0.312500` | 2/24 ordered tuples changed; this completed run did not retain INT6 membership rows, so it must not be reported as zero replacements | +123,863,040 B INT6 variant; 212,336,640 B combined |

INT6-g32 reduces the measured single-expert error by 4.45x and free Layer-3
block error by 8.23x.  It costs 40.0% more per selected-expert cache entry
than INT4-g32 (while dense/MHC/router/shared tensors remain BF16/F32).

## Decision

**Phase 3 gate: CONDITIONAL PASS for a bounded pilot only.**  Recommended
exact policy is: use **INT6-g32 for all main MoE expert matrices in Preview
Layers 2 and 3**, retain all dense/MHC/router/shared-expert tensors at their
existing BF16/F32 contracts, and do not use INT4-g32 in those measured layers.
This is not authorization for a full checkpoint conversion: before expanding
past the pilot, persist per-head INT6 membership rows and run a longer,
multi-token/multi-modality sequence to prove its apparent route improvement
is a set-level improvement rather than only rank reordering.
