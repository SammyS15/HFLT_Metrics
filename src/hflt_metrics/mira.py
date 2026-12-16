"""MIRA: is the posterior calibrated? Scored on the full image with the mira_score package.

    about 2/3   consistent with a calibrated posterior (+- sqrt(1 / (18 T)) for T fiducials)
    below 2/3   too narrow, or off-centre
    above 2/3   too wide
    about 1/2   the samples carry no information about the truth

mira_score scores all the fiducials together, with norm=True: each pixel is mapped by its minimum and maximum over the
truths. Every truth and every sample is therefore loaded in memory at once, which takes a lot of it.
"""
from pathlib import Path

import numpy as np
import torch
from mira_score import mira, mira_bootstrap

from .data import check_data, find_files, load_fiducial, to_uint8
from .output import write_json


def load_all(files, data_range, shape, count):
    """Every truth (T, q) and every sample (T, S, q), flattened, float32 on [0, 1]."""
    pixels = int(np.prod(shape))
    print(f"loading {len(files)} fiducials x {count} samples x {pixels} values: about "
          f"{3.3 * 4 * len(files) * count * pixels / 1e9:.1f} GB of memory needed in total", flush=True)
    truth = np.empty((len(files), pixels), np.float32)
    samples = np.empty((len(files), count, pixels), np.float32)
    for index, path in enumerate(files):
        fiducial = load_fiducial(path, data_range)
        truth[index] = fiducial.truth.ravel()
        np.divide(to_uint8(fiducial.samples).reshape(count, pixels), np.float32(255), out=samples[index])
    return torch.from_numpy(truth), torch.from_numpy(samples)


def run(data, out, data_range="unit", num_runs=100, bootstrap=0, seed=0, device="cpu"):
    """MIRA of one method; writes mira.json in `out`."""
    files = find_files(data)
    if len(files) < 2:
        raise SystemExit("MIRA compares the truths with each other, so it needs several fiducial files, not one")
    shape, count = check_data(files, ["x_true", "samples"], "MIRA", data_range, equal_samples=True)
    if count < 2:
        raise SystemExit(f"MIRA measures spread across samples, so it needs at least 2 samples per fiducial (got {count})")
    truth, samples = load_all(files, data_range, shape, count)
    constant = float((truth.max(dim=0).values - truth.min(dim=0).values < 1e-6).double().mean())
    if constant:
        print(f"WARNING: {constant:.1%} of the pixels have the same value in every truth (e.g. a black background). "
              f"They are divided by about 0 in the normalisation, so they dominate the distances.", flush=True)

    torch.manual_seed(seed)
    options = dict(norm=True, disable_tqdm=True, device=torch.device(device))
    mean, std = mira(truth, samples[None], num_runs=num_runs, **options)
    spread = None
    if bootstrap:
        spread = float(mira_bootstrap(truth, samples[None], num_bootstrap=bootstrap, **options)[1][0])
    summary = dict(metric="MIRA", mira=float(mean[0]), std_over_runs=float(std[0]), std_over_fiducials=spread,
                   calibrated=2 / 3, calibrated_std=float(np.sqrt(1 / (18 * len(files)))), fiducials=len(files),
                   samples=count, num_runs=num_runs, bootstrap=bootstrap, norm=True, seed=seed, data=str(data))
    write_json(Path(out) / "mira.json", summary)
    return summary
