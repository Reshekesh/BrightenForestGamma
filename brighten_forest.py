#!/usr/bin/env python3
"""
Brighten a dark forest image using gamma correction.
Place your input image in the project root (default name: forest.jpg)
or pass input/output filenames.

Usage:
  python brighten_forest.py --input forest.jpg --output outputs/forest_brightened.jpg --gamma 0.6
"""

import argparse
from pathlib import Path
from PIL import Image
import numpy as np


def apply_gamma_correction(img_array: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to an image array."""
    if gamma <= 0:
        raise ValueError("Gamma must be > 0")

    # Normalize to [0,1]
    img_float = img_array.astype(np.float32) / 255.0
    corrected = np.power(img_float, gamma)
    corrected_uint8 = np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
    return corrected_uint8


def main():
    parser = argparse.ArgumentParser(description="Brighten an image using gamma correction")
    parser.add_argument("--input", "-i", default="forest.jpg", help="Input image filename (default: forest.jpg)")
    parser.add_argument("--output", "-o", default="outputs/forest_brightened.jpg", help="Output filename")
    parser.add_argument("--gamma", "-g", type=float, default=0.6,
                        help="Gamma value. Values <1 brighten (e.g. 0.5-0.8). Default: 0.6")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file '{input_path}' not found.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as im:
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        img_arr = np.array(im)

    was_grayscale = False
    if img_arr.ndim == 2:
        was_grayscale = True
        img_arr = np.stack([img_arr, img_arr, img_arr], axis=-1)

    try:
        corrected = apply_gamma_correction(img_arr, args.gamma)
    except ValueError as e:
        print("Error:", e)
        return

    if was_grayscale:
        corrected = corrected[:, :, 0]

    out_im = Image.fromarray(corrected)
    out_im.save(output_path)
    print(f"✅ Saved brightened image to: {output_path}")


if __name__ == "__main__":
    main()
