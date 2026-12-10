# Track B: Selective CIDNet distillation

Track B investigated whether a 44,620-parameter Multinex student could learn selected strengths from larger teachers. The texture trials progressed from masked log-luminance supervision (v1) to preservation controls (v2), expanded dark protection and dynamic regions (v3), and a three-seed comparison with matched regions and inherited Adam states (v4). CIDNet did not meet the v4 LPIPS criterion against ordinary continuation or the two band-error criteria against reference texture supervision.

## Run the luminance blend

From the repository root, install the Track B dependencies in an isolated Python 3.9–3.12 environment:

```sh
python -m pip install -r track_b/requirements.txt
python -m track_b.blend --student examples/coffee_low.png --teacher examples/coffee_low.png --output outputs/track_b_smoke.png
```

This smoke test uses the existing redistributable RGB example for both inputs. The expected output has identical RGB pixels. For the actual blend, pass aligned RGB8 Multinex and CIDNet predictions of the same low-light input. The script applies the experiment's fixed 25% Rec. 709 luminance correction, using a Gaussian with sigma 16 and mirror boundaries. It consumes predictions from both models. The repository contains no Track B checkpoint or teacher prediction cache, so the example exercises the blend only. See [checkpoint provenance](checkpoints.json) and [example credits](../examples/README.md).

## Evaluation and results

The experiments used the scene-grouped LOL-v2-real Train480/Val120 split. Train480 was used for the luminance screen and fitting the global exposure control. Val120 references were used for scoring. PSNR, SSIM, and LPIPS-Alex were computed on RGB8 predictions. F2 and F3 measure absolute reference error in two log-luminance texture bands. Q1-30 is the fixed darkest validation cohort.

- **Output blend (SCC 9185996).** Val120 PSNR was 20.716 dB, 0.575 dB over frozen Multinex and 0.552 dB over the Train480-fitted global control. The blend won against the global control on 81 of 120 images.
- **Student-only inference (SCC 9186120).** Three matched arms used 200 steps each at learning rate 0.00002 and seed 137. The CIDNet-luminance student lost 0.163 dB on Val120 and 0.424 dB on Q1-30 relative to the pilot initialization. Ordinary continuation already lost 0.297 dB on Q1-30.
- **Continuation stability (SCC 9189764).** A matched comparison at learning rate 0.000005 used 200 steps per arm from the same checkpoint. Stronger dark protection reduced the regressions to 0.070 dB on Val120 and 0.146 dB on Q1-30, outside the 0.05 and 0.10 dB tolerances.

[Aggregate Val120 metrics](results.csv). Each experiment uses its own recorded baseline. The LOLv1-trained teacher has known scene overlap with the development data. These results are exploratory. The code and table support the output-blend demonstration and the corresponding experimental record. Replaying the training or scoring requires the original SCC runs, checkpoints, caches, and dataset.

Track B distributes no third-party model code, weights, LOL benchmark images, or benchmark predictions. The bundled smoke input uses the existing example's license and attribution.
