"""Reads the fiducial files, one at a time.

Every fiducial is one .npz file, and every image in every file uses the same value range:
    x_true    (C, H, W)              the true image, not degraded
    samples   (N, C, H, W)           the N posterior samples, not degraded
    mask      (H, W) or (C, H, W)    1 = observed pixel; only PSNR_obs needs it
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

RANGES = {"unit": (0.0, 1.0), "signed": (-1.0, 1.0)}
MARGIN = 0.05            # as a fraction of the range: values further outside than this count as "far outside"
WRONG_FRACTION = 0.10    # more than this far outside: not an overshoot, the declared range is wrong
UNIT_LIKE = 0.01         # range 'signed', but fewer values than this clearly below 0: looks like [0, 1]


@dataclass
class Fiducial:
    name: str
    truth: np.ndarray                 # (C, H, W) float32 on [0, 1]
    samples: np.ndarray               # (N, C, H, W) float32 on [0, 1]
    mask: Optional[np.ndarray] = None # (C, H, W) bool, True = observed


def find_files(data):
    """The .npz files of a folder, sorted by name, or the single file given."""
    data = Path(data)
    files = [data] if data.is_file() else sorted(data.glob("*.npz"))
    if not files:
        raise SystemExit(f"{data}: no .npz fiducial files found")
    return files


def require_keys(files, keys, metric):
    """Stop before any work if a file lacks something the metric needs."""
    for path in files:
        with np.load(path) as stored:
            missing = [key for key in keys if key not in stored.files]
            if missing:
                raise SystemExit(f"{path.name}: {metric} needs {missing} in the file, which holds {stored.files}")


def to_unit_range(array, data_range):
    """Clip to the declared range and map it to [0, 1]. check_data has already warned about what is clipped."""
    low, high = RANGES[data_range]
    return ((np.clip(array, low, high) - low) / (high - low)).astype(np.float32)


def read_arrays(path, with_mask):
    """x_true, samples and the mask as (C, H, W) bool (None if absent or not asked for), as stored in the file."""
    with np.load(path) as stored:
        truth, samples = stored["x_true"], stored["samples"]
        mask = stored["mask"] if with_mask and "mask" in stored.files else None
    if truth.ndim != 3 or samples.ndim != 4 or samples.shape[1:] != truth.shape:
        raise SystemExit(f"{path.name}: x_true must be (C, H, W) and samples (N, C, H, W), "
                         f"got {truth.shape} and {samples.shape}")
    if (truth.shape[0] not in (1, 3) and truth.shape[2] in (1, 3)) or (truth.shape[0] > 4 and truth.shape[2] <= 4):
        raise SystemExit(f"{path.name}: x_true must be channels-first (C, H, W), got {truth.shape} "
                         f"(looks like channels-last (H, W, C))")
    if samples.shape[0] < 1:
        raise SystemExit(f"{path.name}: samples is empty (got shape {samples.shape}), need at least 1 sample")
    if mask is not None:
        valid_2d = mask.ndim == 2 and mask.shape == truth.shape[1:]
        valid_3d = mask.ndim == 3 and mask.shape[1:] == truth.shape[1:] and mask.shape[0] in (1, truth.shape[0])
        if not (valid_2d or valid_3d):
            raise SystemExit(f"{path.name}: mask must be (H, W), (1, H, W), or (C, H, W) to fit {truth.shape}, "
                             f"got {mask.shape}")
        if not np.isfinite(mask).all():
            raise SystemExit(f"{path.name}: mask has values that are not finite")
        mask = np.broadcast_to(mask, truth.shape) > 0.5
    return truth, samples, mask


def load_fiducial(path, data_range, with_mask=False):
    path = Path(path)
    truth, samples, mask = read_arrays(path, with_mask)
    return Fiducial(path.stem, to_unit_range(truth, data_range), to_unit_range(samples, data_range), mask)


class RangeCheck:
    """Compares x_true and samples of every file with the declared range."""

    def __init__(self, data_range):
        self.data_range = data_range
        self.low, self.high = RANGES[data_range]
        self.files = 0
        self.clipped = {"x_true": [], "samples": []}      # (fraction outside, min, max, file name)
        self.unit_like = {"x_true": [], "samples": []}    # names of the files that look like [0, 1]

    def add(self, path, truth, samples):
        self.files += 1
        for what, array in (("x_true", truth), ("samples", samples)):
            if not np.isfinite(array).all():
                raise SystemExit(f"{path.name}: {what} has values that are not finite")
            margin = MARGIN * (self.high - self.low)
            smallest, largest = float(array.min()), float(array.max())
            far = np.mean((array < self.low - margin) | (array > self.high + margin))
            if far > WRONG_FRACTION:
                raise SystemExit(f"{path.name}: {what} spans [{smallest:.2f}, {largest:.2f}], with {far:.0%} of the "
                                 f"values far outside the range '{self.data_range}' [{self.low:g}, {self.high:g}]. The "
                                 f"truth and the samples of every file must share one range: pass it with --range")
            if smallest < self.low or largest > self.high:
                outside = np.mean((array < self.low) | (array > self.high))
                self.clipped[what].append((float(outside), smallest, largest, path.name))
            if self.data_range == "signed" and np.mean(array < -margin / 2) < UNIT_LIKE:
                self.unit_like[what].append(path.name)

    def report(self):
        for what, names in self.unit_like.items():
            if len(names) == self.files:
                raise SystemExit(f"the range is 'signed' [-1, 1], but {what} looks like [0, 1] in every file (almost "
                                 f"nothing is below 0). The truth and the samples of every file must share one range")
            if names:
                print(f"WARNING: {what} looks like [0, 1] instead of [-1, 1] in {len(names)} of {self.files} files: "
                      f"{', '.join(names[:5])}{', ...' if len(names) > 5 else ''}. Fine for very bright images, wrong "
                      f"if they were saved on another range", flush=True)
        for what, found in self.clipped.items():
            if found:
                outside, _, _, name = max(found)
                print(f"WARNING: {what} goes outside [{self.low:g}, {self.high:g}] in {len(found)} of {self.files} files "
                      f"(overall [{min(row[1] for row in found):.2f}, {max(row[2] for row in found):.2f}]; at most "
                      f"{outside:.2%} of the values, in {name}). These values are clipped", flush=True)


def check_data(files, keys, metric, data_range, equal_samples=False):
    """The first-order test, run before every metric: do all the files belong to one experiment?

    Stops unless every file has the same resolution, the same masked region and the declared value range (small
    overshoots are only a warning), and, with `equal_samples`, the same number of samples. The mask is compared
    whenever it is stored, also for the metrics that do not use it. Returns (image shape, samples in the first file).
    """
    require_keys(files, keys, metric)
    ranges, first, shape, mask, count, without_mask = RangeCheck(data_range), files[0].name, None, None, None, []
    for path in files:
        truth, samples, this_mask = read_arrays(path, with_mask=True)
        if shape is None:
            shape, count = truth.shape, len(samples)
        if truth.shape != shape:
            raise SystemExit(f"{path.name}: the images are {truth.shape} but {shape} in {first}: every image must have "
                             f"the same resolution")
        if equal_samples and len(samples) != count:
            raise SystemExit(f"{path.name}: {len(samples)} samples but {count} in {first}: {metric} needs the same "
                             f"number for every fiducial")
        if this_mask is None:
            without_mask.append(path.name)
        else:
            if not this_mask.any():
                raise SystemExit(f"{path.name}: the mask is empty, no pixel is observed (1 = observed pixel)")
            if mask is None:
                mask, mask_name = this_mask, path.name
            elif not np.array_equal(this_mask, mask):
                raise SystemExit(f"{path.name}: the masked region differs from {mask_name} in "
                                 f"{np.mean(this_mask != mask):.2%} of the values: every image must have the same mask")
        ranges.add(path, truth, samples)
    ranges.report()
    print(f"checked {len(files)} fiducials: every image is {' x '.join(map(str, shape))}, range '{data_range}'", flush=True)
    if mask is not None:
        print(f"same mask: {mask.mean():.1%} of the pixels observed, {1 - mask.mean():.1%} hidden", flush=True)
        if mask.all():
            print("WARNING: mask observes all pixels (0% hidden): nothing is masked for inpainting", flush=True)
    if without_mask:
        print(f"WARNING: no mask in {len(without_mask)} of {len(files)} files, so their masked region was not checked",
              flush=True)
    return shape, count


def to_uint8(unit_images):
    """[0, 1] floats to 8 bits, rounding to the nearest level."""
    return np.rint(np.clip(unit_images, 0, 1) * 255).astype(np.uint8)


def check_model_folder(folder, model):
    """The folder as a string, or a clear error if it does not hold a downloaded model."""
    if not (Path(folder) / "config.json").is_file():
        raise SystemExit(f"{folder}: no config.json, so this is not the {model} folder; see 'Download the models' in "
                         f"the README")
    return str(folder)
