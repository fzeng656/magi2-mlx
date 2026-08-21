# Benchmarks

This directory intentionally contains only sanitized benchmark summaries. Raw
checkpoints, converted tensors, activation captures, local absolute paths and
generated media are excluded from the public repository.

## Apple M5 Max 128 GB baseline

Best retained full experimental sample before repository cleanup:

| Item | Result |
|---|---:|
| Geometry | 448×256 |
| Frames | 13 |
| Duration | 1.04 s |
| Sampling steps | 8 |
| Sampling wall time | 484.7366 s |
| TurboVAE decode | 15.1636 s |
| Converted loader materialization | 1.2179 s |
| Original Preview checkpoint opened during sampling | No |

Earlier layer-bank path:

| Item | Result |
|---|---:|
| Sampling wall time | ~695.34 s |
| Materialization overhead | ~309.94 s |

The optimized converted/direct-MLX work reduced the measured materialization
overhead to ~1.22 s and the 8-step sampling wall time to ~484.7 s.

These are engineering measurements from an experimental reduced-step pipeline,
not quality benchmarks and not directly comparable to the official MAGI-2
Preview 100-step inference recipe.
