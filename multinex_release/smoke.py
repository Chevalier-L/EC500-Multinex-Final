"""Run the bundled models on two CC0-based release-validation inputs."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from .__main__ import enhance, load_model, weight_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))

    fixtures = Path(__file__).resolve().parents[1] / "examples"
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "smoke.png"
        for model_id in weight_manifest():
            model = load_model(model_id, args.device)
            for name in ("coffee_low.png", "chelsea_low.png"):
                with Image.open(fixtures / name) as source:
                    rgb = np.array(source.convert("RGB"))
                result = enhance(model, rgb, args.device)
                if result.shape != rgb.shape or result.dtype != np.uint8 or np.array_equal(result, rgb):
                    raise RuntimeError(f"Unexpected prediction for {model_id} on {name}")
                Image.fromarray(result).save(output)
                with Image.open(output) as encoded:
                    if encoded.mode != "RGB" or not np.array_equal(result, np.asarray(encoded)):
                        raise RuntimeError(f"PNG did not round-trip for {model_id} on {name}")
                print(f"PASS {args.device} {model_id} {name}")
    print(f"PASS {args.device}: 10 predictions")


if __name__ == "__main__":
    main()
