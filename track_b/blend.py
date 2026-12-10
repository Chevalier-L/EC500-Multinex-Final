"""Blend the low-frequency luminance of two aligned RGB predictions."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def blend(student: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    """Return the fixed 25% blend of matching H x W x 3 uint8 predictions."""
    if student.shape != teacher.shape or student.ndim != 3 or student.shape[-1] != 3:
        raise ValueError("Expected two RGB predictions of the same dimensions")
    if not student.size or student.dtype != np.uint8 or teacher.dtype != np.uint8:
        raise ValueError("Expected nonempty uint8 predictions")
    base = student.astype(np.float32) / 255
    guide = teacher.astype(np.float32) / 255
    base_luma = gaussian_filter(base @ LUMA, sigma=16, mode="mirror")
    guide_luma = gaussian_filter(guide @ LUMA, sigma=16, mode="mirror")
    correction = 0.25 * (guide_luma - base_luma)
    return np.rint(np.clip(base + correction[..., None], 0, 1) * 255).astype(np.uint8)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output PNG path")
    args = parser.parse_args()
    result = blend(read_rgb(args.student), read_rgb(args.teacher))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
