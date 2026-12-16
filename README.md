# HFLT_Metrics

**HFLT** stands for **High Fidelity, Low Trust**. 

Reconstruction scores alone do not show whether a posterior sampler represents uncertainty correctly. The package therefore evaluates data consistency, fidelity and calibration separately. This package implements one metric for each, for the posterior samples of an inpainting problem, one file per metric:

| Metric | File | Question | Reading |
|---|---|---|---|
| PSNR_obs | `src/hflt_metrics/psnr.py` | Data Consistency: Do the samples fit the observed pixels? | higher is better |
| CMMD | `src/hflt_metrics/cmmd.py` | Fidelity: Do the recovered image make sens ? | lower is better |
| MIRA | `src/hflt_metrics/mira.py` | Calibration: Is the posterior calibrated? | 2/3 is calibrated |

PSNR_obs uses only the observed pixels. CMMD and MIRA use the full image.

## Install

```bash
pip install mira-score
pip install .              # from this folder; pip install ".[test]" also installs pytest
```

CMMD and the optional PSNR lines also need a model that you download yourself, see [Download the models](#download-the-models).

## What you provide

| For | You provide |
|---|---|
| all metrics | a folder with one `.npz` per fiducial (format below) |
| CMMD | `--clip`: the CLIP folder, and `--reference`: a set of reference images |
| the optional PSNR lines | `--vae`: the autoencoder folder, needed only with `--roundtrip` or `--vae-optimized` |
| MIRA | nothing else (`mira-score` must be installed) |

## Data format

One `.npz` per fiducial, with the images **not degraded**, all directly in the `--data` folder.

```python
np.savez("fiducial_000.npz",
         x_true=truth,          # (C, H, W) the true image
         samples=samples,       # (N, C, H, W) the N posterior samples
         mask=mask)             # (H, W) or (C, H, W), 1 = observed pixel; only PSNR_obs needs it
```

Declare the value range of the images with `--range unit` for [0, 1] (the default) or `--range signed` for [-1, 1]. Store
floats on that range, not 8-bit integers (0 to 255).

## The first check

Before any metric is computed, every file is read once to make sure they all belong to the same experiment:

| Checked | Otherwise |
|---|---|
| every file has the entries the metric needs | stops |
| every image has the same resolution | stops |
| every image has the same masked region | stops |
| at least one pixel is observed | stops |
| the truths and samples of every file are on the declared range | stops if the range is clearly wrong or mixed |
| no value goes slightly outside the range | **warns**, and clips the values |
| every fiducial has the same number of samples (CMMD and MIRA only) | stops |

It then prints the resolution and the fraction of observed pixels. Check that fraction: if it looks inverted, the mask is.

- The range is clearly wrong when more than 10% of the values of a truth, or of a set of samples, are far outside it, or
  when the range is `signed` but every truth, or every set of samples, looks like [0, 1]. If only some files look like
  [0, 1], it is a warning, because very bright images can look that way.
- CMMD and MIRA do not use the mask. They still compare the masks that are stored, and warn if some are missing.

## Commands

```bash
hflt-metrics psnr --data results/PSLD --out metrics/PSLD
hflt-metrics cmmd --data results/PSLD --out metrics/PSLD --reference reference_images/ --clip models/clip-vit-large-patch14-336
hflt-metrics mira --data results/PSLD --out metrics/PSLD
```

Add `--range signed` for data on [-1, 1]. The same functions can be called from Python:
`psnr.run(data, out)`, `cmmd.run(data, reference, clip, out)` and `mira.run(data, out)`.

## PSNR_obs

For each fiducial, over the observed pixels:
- `psnr_obs`: the PSNR of every posterior sample, reported as the mean and std over the N samples. Every value is in
  `psnr_samples.csv`.
- `posterior_mean`: the PSNR of the average of the N samples, one value.

`psnr.csv` has one row per fiducial, and `psnr.json` the mean over fiducials. Samples are scored as stored: round them
to 8 bits yourself if your setup does that.

### Optional: autoencoder lines

For methods that work in the latent space of an autoencoder. Both need `--vae`; the command stops if it is missing.

| Option | Computes |
|---|---|
| `--roundtrip` | the PSNR_obs of the truth after encoding and decoding |
| `--vae-optimized` | the best PSNR_obs found by optimising the latent against the truth: an estimate of the decoder's limit |

```bash
hflt-metrics psnr --data results/PSLD --out metrics/PSLD --roundtrip --vae-optimized --vae models/sd15/vae
```

`--vae-optimized` uses Adam (learning rate 5e-3) until it gains less than 0.01 dB in 500 steps, at most 10,000 steps:
about 15 minutes for a 512x512 image on an H100, for each fiducial.

## CMMD

Set j is sample j of every fiducial. Each set is compared with the reference (CLIP ViT-L/14@336, Gaussian kernel with
sigma = 10, 1000 x biased MMD^2), and the mean +- std over the sets is reported. Every fiducial needs the same number of
samples. Use a GPU.

- The reference is yours: a folder of images, or an `.npz` with `x` (N, C, H, W) uint8. Its embeddings are cached next
  to it. It should come from the same distribution as the truths.
- The reference images must have the resolution of the fiducials, otherwise the command stops. If the reference only holds
  embeddings (an `.npz` with `feats`), this cannot be checked and it warns.
- The value depends on the reference and on the number of fiducials, so compare only runs that share both.
- The truths must not be in the reference: the command warns if they are, and `--skip-reference N` drops the first N.
- Only the CLIP embeddings of each fiducial are kept, so memory use does not grow with the number of fiducials.

## MIRA

100 Monte Carlo runs of `mira_score` with `norm=True.
It needs at least two fiducials, with the same number of samples each.

- **Memory:** all the fiducials are loaded at once, because they are scored together. 
- `calibrated_std` = sqrt(1 / (18 x fiducials)) is how far from 2/3 a calibrated posterior can fall by chance.
  `std_over_runs` is the spread of a single run. `--bootstrap 200` adds `std_over_fiducials`, an error bar from
  resampling the fiducials.
- Pixels with the same value in every truth, such as a black background, make the score unreliable: the command warns.
- Samples are rounded to 8 bits before scoring.

## Download the models

Nothing is downloaded by the code: you give it the folder of each model. The `hf` command comes with `huggingface_hub`
(in older versions it is called `huggingface-cli`). On a cluster, run it where there is internet.

**CLIP ViT-L/14@336**, needed for CMMD. This repository only has PyTorch weights as `pytorch_model.bin`, and recent
`transformers` versions refuse to load such a file with a torch older than 2.6, so use torch 2.6 or newer. Download only
what is needed (the repository also holds TensorFlow weights and a tokenizer, which CMMD does not use):

```bash
hf download openai/clip-vit-large-patch14-336 config.json pytorch_model.bin --local-dir models/clip-vit-large-patch14-336
```

Pass `--clip models/clip-vit-large-patch14-336`.

**Autoencoder**, only needed for the optional PSNR lines. Use the one of the method you are scoring, in `diffusers`
format (a Flax folder does not work):

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 vae/config.json vae/diffusion_pytorch_model.safetensors --local-dir models/sd15
hf download stabilityai/sd-vae-ft-mse config.json diffusion_pytorch_model.safetensors --local-dir models/sd-vae-ft-mse
```

## Checks

`pytest tests` checks each metric against its definition and the first check on good and bad files, with a toy autoencoder
and a stand-in for CLIP. It needs no model and no GPU.

Loading and running a real autoencoder has not been tested yet.
