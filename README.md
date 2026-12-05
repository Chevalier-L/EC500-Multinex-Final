# EC500 Multinex Final Project

Track A adds two lightweight cross-branch residual bridges to Multinex for paired low-light image enhancement. The **recommended model is Arm4-S42 at 50K updates**. The 80K models are provided for the supplementary longer-schedule comparison. [Method, results, and limitations](docs/track-a.md)

## Install

Use Python 3.9–3.12. Create an isolated environment from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. Install **one** PyTorch build using the command appropriate for your machine. The CUDA wheel requires a compatible NVIDIA driver.

| Device | Install PyTorch |
|---|---|
| Linux or Windows, CPU | `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu` |
| Linux or Windows, NVIDIA CUDA 12.1 wheel | `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121` |
| macOS, CPU | `python -m pip install torch==2.5.1` |

The release was exercised on Linux with Python 3.9.23, PyTorch 2.5.1+cu121, NumPy 1.26.4, and Pillow 11.3.0. The inference code uses only those Python libraries and runs with ordinary filesystem paths. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/#v251)

## Download the models

Clone this repository or download its **Code → Download ZIP** archive. All five small files are bundled in [weights/](weights/). Keep the directory layout when extracting a ZIP. Each file contains only inference tensors in a NumPy archive, loaded with pickle disabled. [Model manifest and SHA-256 checksums](weights/manifest.json) · [Release file checksums](MANIFEST.sha256)

| CLI model ID | Role | Weights |
|---|---|---|
| `official-b0` | Official Multinex LOL-v2-real checkpoint, external reference | [NPZ](weights/official-b0.npz) |
| `arm1-s42-50k` | Retrained 50K matched baseline | [NPZ](weights/arm1-s42-50k.npz) |
| **`arm4-s42-50k`** | **Recommended default and original frozen Track A model** | [NPZ](weights/arm4-s42-50k.npz) |
| `arm1-s42-80k` | Supplementary 80K matched baseline | [NPZ](weights/arm1-s42-80k.npz) |
| `arm4-s42-80k` | Supplementary 80K cross-branch model | [NPZ](weights/arm4-s42-80k.npz) |

## Run inference

Run the following from the repository root. Input is one image readable by Pillow, interpreted as RGB. Inference uses the original spatial dimensions and writes an 8-bit RGB PNG. Output directories are created as needed.

```sh
# CPU, default 50K bridge model
python -m multinex_release --device cpu --input examples/coffee_low.png --output outputs/coffee.png

# NVIDIA CUDA, supplementary 80K bridge model
python -m multinex_release --device cuda --model arm4-s42-80k --input examples/chelsea_low.png --output outputs/chelsea.png
```

Expected console output and files:

```text
Wrote outputs/coffee.png (300x200 RGB PNG, arm4-s42-50k, cpu)
Wrote outputs/chelsea.png (300x200 RGB PNG, arm4-s42-80k, cuda)
```

For a quick check of every model on both bundled inputs, run `python -m multinex_release.smoke --device cpu`. The last line is `PASS cpu: 10 predictions`. With a CUDA build and a compatible GPU, run the same command with `--device cuda` for `PASS cuda: 10 predictions`. [Recorded validation](docs/validation.md)

## Example outputs and benchmark results

![The two CC0-based release examples with low input, B0, matched 50K and 80K outputs, and the original reference](examples/comparison.png)

The two rows show synthetically darkened, redistributable CC0 photos. These are portable inference demonstrations. The LOL-v2-real validation and test findings are reported separately. [Image credits and exact preparation](examples/README.md)

The original matched 50K Track A pair reduced Test100 LPIPS by **0.003075** (scene-bootstrap 95% CI **[−0.004787, −0.001388]**). The supplementary S42 80K pair reduced it by **0.006285** (**[−0.009875, −0.002958]**). At 80K, the unaligned mean PSNR difference was **−0.101395 dB** with a confidence interval crossing zero, and 15 of 100 images lost more than 1 dB against the matched 80K baseline, compared with 3 of 100 for the 50K pair. The original 50K model remains the recommendation. [Complete benchmark summary and comparison protocol](docs/track-a.md)

## Track B

[track_b/](track_b/README.md) is reserved for the teammate's independently documented code, weights, and validation examples. When ready, Track B can be merged as a separate addition to this course repository.

## License and citation

This educational release preserves Multinex's PolyForm Noncommercial 1.0.0 license and copyright notice. See [license and provenance](docs/licensing.md) for the model terms, third-party code notices, and example image permissions.

Cite Alexandru Brateanu, Tingting Mu, Codruta O. Ancuti, and Cosmin Ancuti, “Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex,” CVPR 2026, and the original dataset paper when using the corresponding model or benchmark. [Multinex paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf) · [LOL-v2 reference](https://doi.org/10.1109/TIP.2021.3050850)
