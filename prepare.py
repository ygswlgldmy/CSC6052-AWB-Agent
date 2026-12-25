"""Prepare masked Sony previews in the original batch order for Table 1."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="LEVI directory containing img/ and msk/")
    parser.add_argument("output", type=Path, help="New calibration input directory")
    args = parser.parse_args()
    src = json.loads(Path(__file__).with_name("table1.json").read_text(encoding="utf8"))
    # Only split and controller settings cross into the inference directory.
    config = {k: src[k] for k in ("calibration_sony", "axes", "initial_step", "bounds")}
    ids = config["calibration_sony"]
    if len(ids) != 30 or len(set(ids)) != 30 or not set(ids) <= set(range(371, 701)):
        raise ValueError("Expected 30 distinct Sony IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for i in ids:
        raw = cv2.imread(str(args.root / "img" / f"{i}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(args.root / "msk" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.dtype != np.uint16 or raw.shape != (2000, 3000, 3):
            raise ValueError(f"Expected native 16-bit Sony image {i}")
        if mask is None or mask.shape != raw.shape[:2] or mask.max() != 255:
            raise ValueError(f"Expected native mask {i}")
        # Keep any output pixel touched by the reference chart out of the preview.
        raw[mask != 0] = 0
        size = (384, 256)
        preview = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        coverage = cv2.resize((mask != 0).astype("f"), size, interpolation=cv2.INTER_AREA)
        preview[coverage > 0] = 0
        np.save(args.output / f"{i}.npy", preview, allow_pickle=False)
    (args.output / "config.json").write_text(json.dumps(config), encoding="utf8")
    print(f"Prepared {len(ids)} masked calibration previews in {args.output}")


if __name__ == "__main__":
    main()
