"""PSNR_obs: PSNR over the observed pixels only, for the posterior samples of each fiducial.

Per fiducial:
    psnr_obs         PSNR_obs of each posterior sample, reported as mean and std over the samples
    posterior_mean   PSNR_obs of the average of the samples, a single value

Optional autoencoder lines, for comparison:
    round_trip       PSNR_obs of the truth after encoding and decoding
    optimised_vae    best PSNR_obs found by optimising the latent against the truth (the decoder's limit)
"""
import time
from pathlib import Path

import numpy as np
import torch

from .data import check_data, check_model_folder, find_files, load_fiducial
from .output import mean_std, write_csv, write_json


def psnr_from_mse(mse):
    return -10 * np.log10(max(mse, 1e-30))


def observed_mse(image, truth, mask):
    return float(np.mean((image[mask].astype(np.float64) - truth[mask]) ** 2))


def sample_psnr(fiducial):
    """PSNR_obs of every posterior sample (N,), and of their average (one number)."""
    truth, mask = fiducial.truth, fiducial.mask
    per_sample = np.array([psnr_from_mse(observed_mse(sample, truth, mask)) for sample in fiducial.samples])
    average = fiducial.samples.mean(axis=0, dtype=np.float64)
    return per_sample, psnr_from_mse(observed_mse(average, truth, mask))


def load_vae(folder, device):
    from diffusers import AutoencoderKL

    folder = check_model_folder(folder, "autoencoder")
    vae = AutoencoderKL.from_pretrained(folder, torch_dtype=torch.float32, local_files_only=True)
    return vae.to(device).eval().requires_grad_(False)


class AutoencoderLines:
    """Round trip and optimised latent of one fiducial, scored on the observed pixels."""

    def __init__(self, vae, fiducial, device):
        self.vae = vae
        self.truth = torch.from_numpy(fiducial.truth).to(device)[None]
        self.mask = torch.from_numpy(fiducial.mask).to(device)[None]

    def encode(self):
        with torch.no_grad():
            return self.vae.encode(self.truth * 2 - 1).latent_dist.mean * self.vae.config.scaling_factor

    def decode(self, latent):
        return self.vae.decode(latent / self.vae.config.scaling_factor).sample / 2 + 0.5

    def mse(self, decoded):
        return ((decoded - self.truth)[self.mask] ** 2).mean()

    @torch.no_grad()
    def score(self, decoded):
        return psnr_from_mse(self.mse(decoded.clamp(0, 1)).item())

    def round_trip(self):
        return self.score(self.decode(self.encode()))

    def optimise(self, lr=5e-3, window=500, tol=0.01, max_iters=10000, log_every=10):
        """Adam on the latent until PSNR_obs gains less than `tol` dB over `window` steps."""
        latent = self.encode().requires_grad_(True)
        optimiser = torch.optim.Adam([latent], lr=lr)
        curve, converged, started = [], False, time.time()
        for step in range(max_iters + 1):
            decoded = self.decode(latent)
            if step % log_every == 0:
                curve.append(self.score(decoded))
                if step % (50 * log_every) == 0:
                    print(f"  optimised VAE: step {step}, {curve[-1]:.2f} dB, {time.time() - started:.0f} s", flush=True)
                if step >= window and curve[-1] - curve[-1 - window // log_every] < tol:
                    converged = True
                    break
            if step < max_iters:
                optimiser.zero_grad()
                self.mse(decoded).backward()
                optimiser.step()
        return max(curve), converged, step


def run(data, out, data_range="unit", roundtrip=False, vae_optimized=False, vae=None, max_iters=10000, device=None):
    """Scores every fiducial in `data`; writes psnr.csv (one row per fiducial), psnr_samples.csv and psnr.json."""
    wants_lines = roundtrip or vae_optimized
    if wants_lines and not vae:
        raise SystemExit("--roundtrip and --vae-optimized need the autoencoder folder: pass --vae")
    files = find_files(data)
    check_data(files, ["x_true", "samples", "mask"], "PSNR_obs", data_range)
    if wants_lines:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = load_vae(vae, device)

    rows, sample_rows = [], []
    for path in files:
        fiducial = load_fiducial(path, data_range, with_mask=True)
        per_sample, of_mean = sample_psnr(fiducial)
        mean, std = mean_std(per_sample)
        row = dict(fiducial=fiducial.name, samples=len(per_sample), psnr_obs=mean, psnr_obs_std=std,
                   posterior_mean=of_mean)
        if wants_lines:
            lines = AutoencoderLines(model, fiducial, device)
            if roundtrip:
                row["round_trip"] = lines.round_trip()
            if vae_optimized:
                row["optimised_vae"], row["converged"], row["iterations"] = lines.optimise(max_iters=max_iters)
        rows.append(row)
        sample_rows += [dict(fiducial=fiducial.name, sample=index, psnr_obs=value) for index, value in enumerate(per_sample)]
        std_text = f" +- {std:.2f}" if std is not None else ""
        print(f"{fiducial.name}: psnr_obs {mean:.2f}{std_text}, posterior mean {of_mean:.2f}", flush=True)

    summary = dict(metric="PSNR_obs", unit="dB", data=str(data), fiducials=len(rows))
    for key in ("psnr_obs", "posterior_mean", "round_trip", "optimised_vae"):
        if key in rows[0]:
            summary[key] = float(np.mean([row[key] for row in rows]))
    write_csv(Path(out) / "psnr.csv", rows)
    write_csv(Path(out) / "psnr_samples.csv", sample_rows)
    write_json(Path(out) / "psnr.json", summary)
    return summary
