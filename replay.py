"""Score archived aggregate counts or fresh model decisions on native LEVI images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

LEVI = "https://drive.google.com/drive/folders/1VeqcIhkr83gL_ZF5DMnvFsmXyC4QhSro"
ARMS = ("base", "none", "image", "text", "both")


def held_out(config):
    sony = set(config["calibration_sony"])
    phone = set(config["reserved_iphone"])
    if len(sony) != 30 or not sony <= set(range(371, 701)):
        raise ValueError("Invalid Sony split")
    if len(phone) != 16 or not phone <= set(range(1, 371)):
        raise ValueError("Invalid iPhone split")
    return sorted(set(range(1, 701)) - sony - phone)


def archived_decisions(run):
    """Each released row stores the A-H histogram and a separate changed count."""
    rows = np.asarray(run["rounds"])
    if rows.shape != (30, 9) or rows.dtype.kind not in "iu":
        raise ValueError("Expected 30 rounds of integer counts")
    counts, changed = rows[:, :8], rows[:, 8]
    if (rows < 0).any() or (counts.sum(axis=1) != 30).any() or changed[0] or (changed > 30).any():
        raise ValueError("Invalid vote counts")
    # At least half the L1 distance from the first histogram must switch.
    if (2 * changed < np.abs(counts - counts[0]).sum(axis=1)).any():
        raise ValueError("Changed count inconsistent with vote histograms")
    return counts, int(changed.sum())


def fresh_decisions(config, run, arm):
    """Recompute the changed count by matching each photo to its first vote."""
    if run["arm"] != arm or run["ids"] != config["calibration_sony"]:
        raise ValueError(f"{arm}: wrong condition or image order")
    votes = np.asarray([row["votes"] for row in run["trace"]])
    if votes.shape != (30, 30) or votes.dtype.kind not in "iu":
        raise ValueError(f"{arm}: expected 30 rounds with 30 integer votes each")
    if (votes < 0).any() or (votes > 7).any():
        raise ValueError(f"{arm}: expected vote indices 0 to 7")
    times = np.asarray([row["seconds"] for row in run["trace"]], dtype=float)
    if not np.isfinite(times).all() or times[0] <= 0 or (np.diff(times) < 0).any():
        raise ValueError(f"{arm}: invalid elapsed times")
    return votes, int(np.count_nonzero(votes != votes[0]))


def replay(config, arm, fresh=None):
    if fresh is None:
        run = config["runs"][arm]
        rows, changed = archived_decisions(run)
        seconds = run["seconds"]
    else:
        path = fresh / f"{arm}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Use --arms to select completed runs.")
        run = json.loads(path.read_text(encoding="utf8"))
        rows, changed = fresh_decisions(config, run, arm)
        seconds = run["trace"][-1]["seconds"]
    angles = np.arange(8) * np.pi / 4
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    axes = np.asarray(config["axes"])
    inverse = np.linalg.inv(axes)
    theta = np.zeros(2)
    step = config["initial_step"]
    previous = None
    for i, row in enumerate(rows):
        # Preserve inference summation order when individual votes are available.
        direction = -(row @ rays) / 30 if fresh is None else -rays[row].mean(0)
        if previous is not None and previous @ direction < 0:
            step *= 0.5
        theta = np.clip(theta + np.log(2) * step * (direction @ inverse), *config["bounds"])
        if fresh is not None:
            recorded = run["trace"][i]
            saved = np.asarray(recorded["theta"])
            if (
                recorded["step"] != step
                or saved.shape != (2,)
                or not np.allclose(theta, saved, rtol=0, atol=1e-11)
            ):
                raise ValueError(f"{arm}: inconsistent controller at update {i + 1}")
        previous = direction
    return theta @ axes, changed, seconds


def gray_world(root, image_id):
    raw = cv2.imread(str(root / "img" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(root / "msk" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    phone = image_id <= 370
    shape = (1512, 2016) if phone else (2000, 3000)
    if raw is None or raw.dtype != np.uint16 or raw.shape != (*shape, 3):
        raise ValueError(f"Expected native 16-bit color image {image_id}")
    if mask is None or mask.shape != shape:
        raise ValueError(f"Expected native mask {image_id}")
    valid = mask == 0
    channels = cv2.split(raw)[::-1]  # BGR to RGB
    white = 4095 if phone else 16383
    for channel in channels:
        valid &= (channel > 0) & (channel < 0.99 * white)
    sums = np.array([np.sum(c, where=valid, dtype=np.float64) for c in channels])
    if sums.min() <= 0:
        raise ValueError(f"No valid pixels for image {image_id}")
    return sums / sums[1]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def table(results, gray, reference):
    print("Run      Changed    Mean   Median   Seconds")
    for arm, ((r, b), changed, seconds) in results.items():
        prediction = gray * np.exp([r, 0.0, b])
        cosine = (unit(prediction) * unit(reference)).sum(axis=1)
        errors = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        print(f"{arm:8} {changed:7d} {errors.mean():7.3f} {np.median(errors):8.3f} {seconds:9.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="LEVI directory with img/, msk/ and gt.mat")
    parser.add_argument("--fresh", type=Path, help="Read only new traces from calibrate.py")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--download", action="store_true", help="Download LEVI into a new directory"
    )
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("table1.json").read_text(encoding="utf8"))
    if args.fresh is not None:
        config.pop("runs", None)
        print(f"Using fresh decisions from {args.fresh}")
    else:
        print("Using archived counts from table1.json")
    ids = held_out(config)
    results = {arm: replay(config, arm, args.fresh) for arm in args.arms}
    root = args.root
    if args.download:
        import gdown

        if root.exists():
            parser.error(
                "Use a new directory for downloads or omit --download to use existing files"
            )
        gdown.download_folder(url=LEVI, output=str(root), quiet=False)
    matches = [
        p.parent
        for p in root.rglob("gt.mat")
        if (p.parent / "img").is_dir() and (p.parent / "msk").is_dir()
    ]
    if len(matches) != 1:
        parser.error("Expected one extracted LEVI dataset. See README.md for manual download.")
    root = matches[0]
    gray = []
    for n, i in enumerate(ids, 1):
        gray.append(gray_world(root, i))
        if n % 100 == 0 or n == len(ids):
            print(f"Processed {n}/{len(ids)} native images", flush=True)
    reference = loadmat(root / "gt.mat")["gt"]
    if reference.shape != (700, 3) or not np.isfinite(reference).all():
        raise ValueError("Expected 700 RGB reference illuminants")
    table(results, np.asarray(gray), reference[np.asarray(ids) - 1])


if __name__ == "__main__":
    main()
