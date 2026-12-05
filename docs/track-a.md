# Track A method and results

## Architecture and model lineage

Multinex predicts a one-channel illumination residual and a three-channel chroma residual from analytical RGB prior stacks. It multiplies the two predictions elementwise and adds the result to the input. The effective width is 39 channels per branch.

Track A adds a residual bridge after the branch attention masks and another before the output heads. Each bridge layer-normalizes the two 39-channel feature maps per spatial location, concatenates them, projects from 78 to 8 channels with a pointwise convolution, applies SiLU, a 3×3 depthwise convolution and another SiLU, and expands from 8 to 78 channels with a second pointwise convolution. The last layer was zero-initialized. The output is split into two 39-channel residuals and added to the original branch features. The two bridges increase the parameter count from 44,620 to 47,760 (+7.04%). The release preserves the original inference operators, including LayerNorm.

Official B0 is the original publisher's LOL-v2-real weight. The matched Arm1 and Arm4 models start from a common 30,000-update scratch-trained Multinex checkpoint. At 50K they follow paired 20,000-update cosine continuations, with the original architecture for Arm1 and the two bridges for Arm4. The 80K arms branch anew from the shared 30K checkpoint and use paired 50,000-update cosine continuations, so a direct 80K–50K contrast also changes the schedule. The original 50K S42 pair is the primary frozen course result. [Upstream architecture and code](https://github.com/albrateanu/multinex/tree/75e6f6ab4efc18563ca0b6d07949ac3461d6683a)

## Test100 benchmark

Reported values are the previously archived official LOL-v2-real Test100 results with unaligned RGB8 output and no reference exposure correction. LPIPS uses AlexNet v0.1. B0 is an external reference with a different training history. The two course evaluations used the same 100 images and 43 scene groups. In the matched rows below, differences are Arm4 minus Arm1. The 95% intervals use 10,000 paired scene-group bootstrap resamples with image weighting.

| Model | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Official B0 | 22.955262 | 0.849728 | 0.178479 |
| Arm1-S42 50K | 20.457961 | 0.847721 | 0.150387 |
| **Arm4-S42 50K (recommended)** | 20.425780 | 0.848680 | 0.147311 |
| Arm1-S42 80K | 20.543289 | 0.848538 | 0.147892 |
| Arm4-S42 80K | 20.441894 | 0.849958 | 0.141607 |

| Matched comparison | ΔPSNR (dB) | ΔSSIM | ΔLPIPS |
|---|---:|---:|---:|
| 50K S42, primary | −0.032181 [−0.149351, +0.082446] | +0.000959 [−0.000175, +0.001995] | −0.003075 [−0.004787, −0.001388] |
| 80K S42, supplementary | −0.101395 [−0.365010, +0.131995] | +0.001420 [−0.000998, +0.003622] | −0.006285 [−0.009875, −0.002958] |

The 80K pair had a larger LPIPS improvement by point estimate. Its mean PSNR fell just below the supplementary −0.10 dB quality guardrail, and 15 images lost more than 1 dB. The 50K pair had 3 such losses. The 80K result therefore provides evidence that the LPIPS benefit persists at a longer shared schedule, with a greater unaligned PSNR cost. Both comparisons use the same benchmark, and only one continuation seed was evaluated at 80K.

## Development evidence and limits

The controlled experiments used 480 training pairs and 120 scene-grouped validation pairs. Those sets come from the official training partition. An audit of an earlier image-level split found scene or content overlap for 57 of 69 old validation images, motivating the grouping. The controlled split and frozen test checks found no overlap under the project's hash and geometric checks. Those checks can miss related scenes.

On Grouped-Val120, matched S42 Arm4 minus Arm1 changed mean LPIPS by −0.007848 at 50K and −0.009634 at 80K. At 50K, an independently trained bridge control with per-branch residual paths and similar parameter count had higher LPIPS than the cross-branch model. Across two continuation seeds, Arm4 minus that control was −0.007072 [−0.009781, −0.004566]. The control tests the shared bottleneck comparison. It does not identify the optimal bridge placement or hidden width.

The darkest validation subset did not meet the original across-metric development criterion. LPIPS is a reference-based perceptual distance and Test100 alone cannot establish human preference or cross-dataset generalization. On one 400×600 development image, CUDA forward latency increased from 108.16 ms to 124.18 ms on an NVIDIA A40 (20 warmups and 50 timed forwards). These are hardware- and workload-specific measurements. The public CC0 comparisons are separate illustrative samples.

Benchmark provenance is the final course report's Track A evidence tables. See [LOL-v2-real dataset source](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) and its [dataset citation](https://doi.org/10.1109/TIP.2021.3050850).
