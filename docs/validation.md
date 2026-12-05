# Release validation

All inference checks ran on a compute node using Python 3.9.23, PyTorch 2.5.1+cu121, NumPy 1.26.4, Pillow 11.3.0, and an NVIDIA A40 for CUDA. The portable commands ran with the research directories removed from the Python import path.

| Check | Observed result |
|---|---|
| Weight export | The five source checkpoint hashes matched their frozen records. Every tensor key, dtype, shape, and value survived NPZ export and strict loading. |
| Research-to-release forward parity | All five models were checked on two frozen Grouped-Val120 images. Maximum absolute difference was 0 in raw output and 0 RGB8 levels. |
| Bundled examples, CPU | All five models on both inputs produced finite, non-identity outputs and lossless RGB PNG round trips (10/10). |
| Bundled examples, CUDA | The same checks passed (10/10). |
| Single-image CLI | The default 50K model on CPU and the explicitly selected 80K model on CUDA each wrote a 300×200 RGB PNG. |

The Grouped-Val inputs were used only for the local parity check. The public smoke check uses the two [CC0-based inputs](../examples/README.md). Test100 figures in the report are archival. They were not recomputed for release validation.
