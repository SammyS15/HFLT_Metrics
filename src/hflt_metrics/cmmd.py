"""CMMD: distance between single-draw sets of posterior samples and a reference image set. Lower is better.

Set j holds sample j of every fiducial. Each set is compared with the reference by
    CMMD = 1000 * MMD^2,  kernel exp(-|a - b|^2 / (2 * 10^2)),  biased estimator (the mean of every kernel entry),
on L2-normalised CLIP ViT-L/14@336 embeddings of the full image, as in the official CMMD code
(google-research/cmmd). The reported number is the mean +- standard deviation over the sets.

The value depends on the reference set and on the number of fiducials, so only compare runs that share both.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import check_data, check_model_folder, find_files, load_fiducial, to_uint8
from .output import mean_std, write_csv, write_json

CLIP_SIZE = 336
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIGMA = 10.0
SCALE = 1000.0
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp")


def load_clip(folder, device):
    """CLIP ViT-L/14@336 image tower in float32, from a local folder (config.json and weights)."""
    from transformers import CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(check_model_folder(folder, "CLIP"),
                                                          local_files_only=True).float().eval().to(device)
    if model.config.image_size != CLIP_SIZE:
        raise SystemExit(f"{folder}: expected a {CLIP_SIZE}-pixel CLIP, got {model.config.image_size}")
    return model


def array_to_pil(array):
    """(C, H, W) uint8, colour or grayscale -> PIL image."""
    return Image.fromarray(np.ascontiguousarray(array[0] if len(array) == 1 else array.transpose(1, 2, 0)))


def preprocess(image):
    """Centre crop to a square and bicubic resize to 336 in 8 bits, then scale to [0, 1]: the official steps."""
    image = image.convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((CLIP_SIZE, CLIP_SIZE), resample=Image.BICUBIC)
    return torch.from_numpy(np.asarray(image).astype(np.float32) / 255).permute(2, 0, 1)


@torch.no_grad()
def embed(model, images, batch_size=64):
    """L2-normalised embeddings (N, 768) of an iterable of PIL images."""
    device = next(model.parameters()).device
    mean, std = (torch.tensor(values, device=device).view(1, 3, 1, 1) for values in (CLIP_MEAN, CLIP_STD))
    features, batch = [], []

    def flush():
        pixels = (torch.stack(batch).to(device) - mean) / std
        embedding = model(pixel_values=pixels).image_embeds.float()
        features.append((embedding / embedding.norm(dim=-1, keepdim=True)).cpu())
        batch.clear()

    for image in images:
        batch.append(preprocess(image))
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return torch.cat(features).numpy().astype(np.float64)


def kernel_sum(a, b, device="cpu", chunk=2048):
    """Sum over every pair of exp(-|a_i - b_j|^2 / (2 SIGMA^2)), in float64."""
    a, b = (torch.as_tensor(points, dtype=torch.float64, device=device) for points in (a, b))
    b_squared = (b * b).sum(dim=1)
    total = 0.0
    for part in a.split(chunk):
        distances = (part * part).sum(dim=1)[:, None] + b_squared[None] - 2 * part @ b.T
        total += torch.exp(-distances / (2 * SIGMA ** 2)).sum().item()
    return total


def single_draw_cmmd(samples, reference, device="cpu"):
    """CMMD of each set j = samples[:, j] against the reference: (images, S, D), (N, D) -> (S,)."""
    count, total = len(samples), len(reference)
    within_reference = kernel_sum(reference, reference, device) / total ** 2
    return np.array([SCALE * (kernel_sum(draw, draw, device) / count ** 2 + within_reference
                              - 2 * kernel_sum(draw, reference, device) / (count * total))
                     for draw in np.moveaxis(samples, 1, 0)])


def save_features(path, **arrays):
    """Write through a temporary file, so an interrupted job never leaves a broken cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def check_resolution(sizes, resolution):
    """Stop unless every reference image, given as (name, (H, W)), has the resolution of the fiducials."""
    for name, size in sizes:
        if tuple(size) != tuple(resolution):
            raise SystemExit(f"reference {name} is {size[0]} x {size[1]} but the fiducials are {resolution[0]} x "
                             f"{resolution[1]}: every image must have the same resolution")


def image_size(path):
    """(H, W) of an image file, read from its header."""
    with Image.open(path) as image:
        return image.size[::-1]


def reference_features(source, resolution, get_model, batch_size):
    """Embeddings of the reference set, cached next to it as features_clip336.npz (folder) or <name>_clip336.npz.

    source: a folder of images, an .npz with the images as x (N, C, H, W) uint8, or an .npz of embeddings (feats).
    resolution: (H, W) of the fiducials, which the reference images must share.
    """
    source = Path(source)
    if source.is_dir():
        files = sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_TYPES)
        check_resolution(((path.name, image_size(path)) for path in files), resolution)
        cache, count = source / "features_clip336.npz", len(files)
        images = (Image.open(path) for path in files)
    else:
        with np.load(source) as stored:
            if "feats" in stored.files:
                print("WARNING: the reference holds embeddings only, so its resolution was not checked", flush=True)
                return stored["feats"]
            arrays = stored["x"]
        if arrays.dtype != np.uint8:
            raise SystemExit(f"{source}: x must be uint8")
        check_resolution([(source.name, arrays.shape[2:])], resolution)
        cache, count = source.with_name(source.stem + "_clip336.npz"), len(arrays)
        images = (array_to_pil(array) for array in arrays)
    if cache.exists():
        if not count:
            print("WARNING: the reference holds embeddings only, so its resolution was not checked", flush=True)
        with np.load(cache) as stored:
            features = stored["feats"]
        if count and len(features) != count:
            raise SystemExit(f"{cache} holds {len(features)} images but the reference has {count}; delete it to redo")
        return features
    if not count:
        raise SystemExit(f"{source}: no reference images")
    print(f"embedding {count} reference images", flush=True)
    features = embed(get_model(), images, batch_size)
    save_features(cache, feats=features)
    return features


def sample_features(files, data_range, cache, get_model, batch_size):
    """Embeddings of the truths (fiducials, 768) and of the samples (fiducials, S, 768), cached in `cache`.

    The fiducials are read one at a time; only their embeddings are kept.
    """
    key = np.array([f"{path.resolve()} {path.stat().st_mtime_ns} {data_range}" for path in files])
    if cache.exists():
        with np.load(cache) as stored:
            if np.array_equal(stored["key"], key):
                return stored["truth"], stored["samples"]
        print("the result files changed since the last run: embedding them again", flush=True)
    truths, samples = [], []
    for path in files:
        fiducial = load_fiducial(path, data_range)
        truths.append(embed(get_model(), [array_to_pil(to_uint8(fiducial.truth))], batch_size))
        samples.append(embed(get_model(), map(array_to_pil, to_uint8(fiducial.samples)), batch_size))
        print(f"embedded {fiducial.name}", flush=True)
    truths, samples = np.concatenate(truths), np.stack(samples)
    save_features(cache, truth=truths, samples=samples, key=key)
    return truths, samples


def run(data, reference, clip, out, data_range="unit", skip_reference=0, batch_size=64, device=None):
    """CMMD of one method; writes cmmd.csv (one row per set) and cmmd.json in `out`.

    reference: images you provide, from the same distribution as the truths and not containing them.
    clip: folder of the downloaded CLIP ViT-L/14@336.
    skip_reference: leave out the first N reference images, for a reference that starts with the truths.
    """
    out = Path(out)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    loaded = []

    def get_model():                       # loaded on first use: a rerun from the caches needs no CLIP
        if not loaded:
            loaded.append(load_clip(clip, device))
        return loaded[0]

    files = find_files(data)
    shape, _ = check_data(files, ["x_true", "samples"], "CMMD", data_range, equal_samples=True)
    reference_set = reference_features(reference, shape[1:], get_model, batch_size)[skip_reference:]
    truths, samples = sample_features(files, data_range, out / "features_clip336.npz", get_model, batch_size)
    copies = int(((truths @ reference_set.T).max(axis=1) > 0.99999).sum())
    if copies:
        print(f"WARNING: {copies} truths are also in the reference, which biases CMMD; see --skip-reference",
              flush=True)
    values = single_draw_cmmd(samples, reference_set, device)
    mean, std = mean_std(values)
    summary = dict(metric="CMMD", cmmd=mean, cmmd_std=std, sets=len(values), fiducials=len(files),
                   reference_images=len(reference_set), truths_in_reference=copies, data=str(data),
                   reference=str(reference), clip=str(clip))
    write_csv(out / "cmmd.csv", [dict(set=index, cmmd=value) for index, value in enumerate(values)])
    write_json(out / "cmmd.json", summary)
    return summary
