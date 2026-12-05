"""Run a frozen model on one RGB image and save a PNG."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .track_a import BridgeMultinex
from .upstream import Multinex

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
DEFAULT_MODEL = "arm4-s42-50k"
NETWORK_OPTIONS = dict(
    base_channels=39,
    width_mult=1.0,
    use_depthwise=True,
    act="ReLU",
    reduction_ratio=8,
    per_illum_proj=False,
    per_chroma_proj=False,
    use_illum_attn=True,
    use_chroma_attn=True,
    illum_mid=3,
    chroma_mid=3,
    luma_head_act=None,
    chroma_head_act=None,
    retinex_residual=True,
    eps=1e-9,
    illum_flags=dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True),
    chroma_flags=dict(yuv_uv=False, ycbcr_cbcr=True, opponent=False, chroma_rg=True, hsv_s=True),
)


def weight_manifest():
    return json.loads((WEIGHTS_DIR / "manifest.json").read_text(encoding="utf-8"))["models"]


def load_model(model_id, device):
    record = weight_manifest()[model_id]
    path = WEIGHTS_DIR / record["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Fetch a fresh copy of the release.")
    model_type = BridgeMultinex if record["architecture"] == "cross-branch" else Multinex
    model = model_type(**NETWORK_OPTIONS)
    with np.load(path, allow_pickle=False) as archive:
        state = {key: torch.from_numpy(archive[key]) for key in archive.files}
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def enhance(model, rgb, device):
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
    x = x.to(device=device, dtype=torch.float32).div_(255)
    prediction = model(x)[0].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("The model produced non-finite values.")
    return np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(weight_manifest()), default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG file")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a CUDA PyTorch wheel or use --device cpu.")
    if args.output.suffix.lower() != ".png":
        parser.error("--output must use the .png extension")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must be different from --input")

    with Image.open(args.input) as source:
        rgb = np.array(source.convert("RGB"))
    prediction = enhance(load_model(args.model, args.device), rgb, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction).save(args.output)
    height, width = prediction.shape[:2]
    print(f"Wrote {args.output} ({width}x{height} RGB PNG, {args.model}, {args.device})")


if __name__ == "__main__":
    main()
