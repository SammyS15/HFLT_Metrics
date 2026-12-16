"""Each metric against its definition, on toy data. No model weights are needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hflt_metrics import cli, cmmd, data, mira, psnr


def save_fiducial(folder, name, truth, samples, mask=None):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(x_true=truth, samples=samples)
    if mask is not None:
        arrays["mask"] = mask
    np.savez(folder / f"{name}.npz", **arrays)


@pytest.fixture
def fiducials(tmp_path):
    """Four fiducials of 6 samples each, on [0, 1], with a hidden box in the mask."""
    rng = np.random.default_rng(0)
    mask = np.ones((16, 16))
    mask[4:9, 3:12] = 0
    for index in range(4):
        truth = np.rint(rng.uniform(size=(3, 16, 16)) * 255) / 255
        samples = np.clip(truth + rng.normal(scale=0.05, size=(6, 3, 16, 16)), 0, 1)
        save_fiducial(tmp_path / "data", f"fiducial_{index}", truth, samples, mask)
    return tmp_path / "data"


def check(folder, data_range="unit", **options):
    return data.check_data(data.find_files(folder), ["x_true", "samples"], "the test", data_range, **options)


def images(seed=0, count=2, size=16):
    """A truth and `count` samples close to it, on [0, 1]."""
    rng = np.random.default_rng(seed)
    truth = rng.uniform(size=(3, size, size))
    return truth, np.clip(truth + rng.normal(scale=0.02, size=(count, 3, size, size)), 0, 1)


def test_consistent_files_pass_the_check(fiducials, tmp_path, capsys):
    assert check(fiducials, equal_samples=True) == ((3, 16, 16), 6)
    output = capsys.readouterr().out
    assert f"{1 - 45 / 256:.1%} of the pixels observed" in output and "WARNING" not in output
    for index in range(3):
        truth, samples = images(index)
        save_fiducial(tmp_path / "signed", f"f{index}", truth * 2 - 1, samples * 2 - 1)
    check(tmp_path / "signed", "signed")
    assert np.allclose(data.load_fiducial(tmp_path / "signed" / "f2.npz", "signed").truth, images(2)[0], atol=1e-6)


def test_overshoot_is_clipped_with_a_warning(tmp_path, capsys):
    truth, samples = images()
    samples[0, 0, 0, :2] = -1.3, 2.4
    save_fiducial(tmp_path, "a", truth, samples)
    check(tmp_path)
    assert "WARNING: samples goes outside [0, 1]" in capsys.readouterr().out
    loaded = data.load_fiducial(tmp_path / "a.npz", "unit").samples
    assert loaded.min() == 0 and loaded.max() == 1


@pytest.mark.parametrize("truth_signed, samples_signed, declared", [
    (True, True, "unit"), (False, True, "unit"), (True, False, "unit"),
    (False, False, "signed"), (False, True, "signed"), (True, False, "signed")])
def test_wrong_or_mixed_ranges_stop(tmp_path, truth_signed, samples_signed, declared):
    for index in range(2):
        truth, samples = images(index)
        save_fiducial(tmp_path, f"f{index}", truth * 2 - 1 if truth_signed else truth,
                      samples * 2 - 1 if samples_signed else samples)
    with pytest.raises(SystemExit, match="share one range"):
        check(tmp_path, declared)


def test_one_file_on_another_range(tmp_path, capsys):
    for index in range(3):
        truth, samples = images(index)
        save_fiducial(tmp_path, f"f{index}", truth * 2 - 1, samples * 2 - 1)
    save_fiducial(tmp_path, "odd", *images(3))
    check(tmp_path, "signed")
    assert "WARNING: x_true looks like [0, 1]" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="share one range"):
        check(tmp_path, "unit")


def test_mask_resolution_and_sample_count_must_agree(tmp_path):
    mask = np.ones((16, 16))
    mask[4:8, 4:8] = 0
    for name, other_mask, size, count, message in (("mask", np.roll(mask, 1, axis=0), 16, 2, "same mask"),
                                                   ("empty", 0 * mask, 16, 2, "empty"),
                                                   ("size", np.ones((8, 8)), 8, 2, "same resolution"),
                                                   ("count", mask, 16, 3, "same number")):
        save_fiducial(tmp_path / name, "a", *images(), mask)
        save_fiducial(tmp_path / name, "b", *images(1, count, size), other_mask)
        with pytest.raises(SystemExit, match=message):
            check(tmp_path / name, equal_samples=True)
    check(tmp_path / "count")                              # PSNR_obs allows different numbers of samples


def test_reference_must_have_the_resolution_of_the_fiducials(fiducials, tmp_path):
    (tmp_path / "reference").mkdir()
    for name, size in (("a", 16), ("b", 32)):
        cmmd.array_to_pil(np.zeros((3, size, size), np.uint8)).save(tmp_path / "reference" / f"{name}.png")
    np.savez(tmp_path / "reference.npz", x=np.zeros((2, 3, 32, 32), np.uint8))
    for reference in ("reference", "reference.npz"):
        with pytest.raises(SystemExit, match="same resolution"):
            cmmd.run(fiducials, tmp_path / reference, "clip", tmp_path / "out")


def test_missing_data_is_announced(fiducials, tmp_path):
    save_fiducial(tmp_path / "no_mask", "a", np.zeros((3, 4, 4)), np.zeros((2, 3, 4, 4)))
    with pytest.raises(SystemExit, match="PSNR_obs needs.*mask"):
        psnr.run(tmp_path / "no_mask", tmp_path / "out")
    with pytest.raises(SystemExit, match="CMMD needs.*samples"):
        np.savez(tmp_path / "no_samples.npz", x_true=np.zeros((3, 4, 4)))
        cmmd.run(tmp_path / "no_samples.npz", "reference", "clip", tmp_path / "out")


def test_psnr_per_sample_and_of_the_mean(fiducials):
    fiducial = data.load_fiducial(next(fiducials.glob("*.npz")), "unit", with_mask=True)
    error = (fiducial.samples - fiducial.truth)[:, fiducial.mask]
    per_sample, of_mean = psnr.sample_psnr(fiducial)
    assert np.allclose(per_sample, -10 * np.log10((error ** 2).mean(axis=1)), atol=1e-4)
    assert np.isclose(of_mean, -10 * np.log10((error.mean(axis=0) ** 2).mean()), atol=1e-4)
    assert not fiducial.mask[:, 5, 5].any() and fiducial.mask[:, 0, 0].all()


def test_psnr_command(fiducials, tmp_path):
    arguments = ["psnr", "--data", str(fiducials), "--out", str(tmp_path / "out")]
    cli.main(arguments)
    summary = json.loads((tmp_path / "out" / "psnr.json").read_text())
    rows = (tmp_path / "out" / "psnr.csv").read_text().splitlines()
    assert summary["fiducials"] == 4 and len(rows) == 5 and "round_trip" not in summary
    assert len((tmp_path / "out" / "psnr_samples.csv").read_text().splitlines()) == 4 * 6 + 1
    with pytest.raises(SystemExit):
        cli.main(arguments + ["--roundtrip"])


class ToyVAE:
    """A linear 'VAE' with a lossy encoder: the decoder can represent every image, the round trip cannot."""
    config = SimpleNamespace(scaling_factor=0.5)

    def encode(self, images):
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=0.8 * images))

    def decode(self, latent):
        return SimpleNamespace(sample=latent)


def test_autoencoder_lines(fiducials):
    fiducial = data.load_fiducial(next(fiducials.glob("*.npz")), "unit", with_mask=True)
    lines = psnr.AutoencoderLines(ToyVAE(), fiducial, "cpu")
    decoded = np.clip(0.8 * (fiducial.truth * 2 - 1) / 2 + 0.5, 0, 1)
    expected = -10 * np.log10(np.mean((decoded - fiducial.truth)[fiducial.mask] ** 2))
    round_trip = lines.round_trip()
    assert np.isclose(round_trip, expected, atol=1e-4)
    best, converged, _ = lines.optimise(window=50)
    assert converged and best > round_trip + 15


def test_autoencoder_lines_from_the_command(fiducials, tmp_path, monkeypatch):
    monkeypatch.setattr(psnr, "load_vae", lambda folder, device: ToyVAE())
    cli.main(["psnr", "--data", str(fiducials), "--out", str(tmp_path / "out"), "--roundtrip", "--vae", "toy",
              "--device", "cpu"])
    summary = json.loads((tmp_path / "out" / "psnr.json").read_text())
    assert "round_trip" in summary and "optimised_vae" not in summary


def test_cmmd_matches_its_definition():
    rng = np.random.default_rng(0)
    samples, reference = rng.normal(size=(5, 3, 8)) * 4, rng.normal(size=(20, 8)) * 4 + 1
    kernel = lambda a, b: np.mean([[np.exp(-((p - q) ** 2).sum() / 200) for q in b] for p in a])
    expected = [1000 * (kernel(s, s) + kernel(reference, reference) - 2 * kernel(s, reference))
                for s in (samples[:, 0], samples[:, 1], samples[:, 2])]
    assert np.allclose(cmmd.single_draw_cmmd(samples, reference), expected)


def test_cmmd_command_with_a_stand_in_for_clip(fiducials, tmp_path, monkeypatch):
    class StandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(3 * 28 * 28, 16, generator=torch.Generator().manual_seed(0)))

        def forward(self, pixel_values):
            return SimpleNamespace(image_embeds=pixel_values[:, :, ::12, ::12].flatten(1) @ self.weight)

    monkeypatch.setattr(cmmd, "load_clip", lambda source, device: StandIn().to(device))
    reference = tmp_path / "reference.npz"
    np.savez(reference, x=np.random.default_rng(1).integers(0, 256, size=(12, 3, 16, 16), dtype=np.uint8))
    arguments = ["cmmd", "--data", str(fiducials), "--reference", str(reference), "--clip", "stand-in",
                 "--out", str(tmp_path / "out")]
    cli.main(arguments)
    first = json.loads((tmp_path / "out" / "cmmd.json").read_text())
    assert first["sets"] == 6 and first["fiducials"] == 4 and first["reference_images"] == 12
    monkeypatch.setattr(cmmd, "load_clip", None)
    cli.main(arguments)
    assert json.loads((tmp_path / "out" / "cmmd.json").read_text()) == first


def test_mira_separates_calibrated_from_uninformative(tmp_path):
    rng = np.random.default_rng(0)
    count = 300
    centre = rng.uniform(0.2, 0.8, size=(count, 1, 1, 1, 2))
    truths = np.clip(rng.normal(centre[:, 0], 0.02), 0, 1)
    samples = np.clip(rng.normal(centre, 0.02, size=(count, 100, 1, 1, 2)), 0, 1)
    for index in range(count):
        save_fiducial(tmp_path / "right", f"f{index:03d}", truths[index], samples[index])
        save_fiducial(tmp_path / "wrong", f"f{index:03d}", truths[index], samples[(index + 1) % count])
    right = mira.run(tmp_path / "right", tmp_path / "right_out")
    wrong = mira.run(tmp_path / "wrong", tmp_path / "wrong_out", bootstrap=20)
    assert abs(right["mira"] - 2 / 3) < 0.04 and abs(wrong["mira"] - 1 / 2) < 0.06
    assert np.isfinite(wrong["std_over_fiducials"])


def test_mira_needs_several_fiducials_and_warns_about_constant_pixels(fiducials, tmp_path, capsys):
    with pytest.raises(SystemExit, match="several"):
        mira.run(next(fiducials.glob("*.npz")), tmp_path / "out")
    mira.run(fiducials, tmp_path / "out", num_runs=2)
    assert "WARNING" not in capsys.readouterr().out
    rng = np.random.default_rng(0)
    for index in range(3):
        truth = rng.uniform(size=(1, 4, 4))
        truth[0, 0, 0] = 0
        save_fiducial(tmp_path / "flat", f"f{index}", truth, rng.uniform(size=(5, 1, 4, 4)))
    mira.run(tmp_path / "flat", tmp_path / "out", num_runs=2)
    assert "WARNING" in capsys.readouterr().out


def test_channels_last_empty_samples_and_bad_masks_stop(tmp_path, capsys):
    rng = np.random.default_rng(0)
    save_fiducial(tmp_path / "hwc", "a", rng.uniform(size=(16, 16, 3)), rng.uniform(size=(2, 16, 16, 3)))
    with pytest.raises(SystemExit, match="channels-last"):
        check(tmp_path / "hwc")

    save_fiducial(tmp_path / "empty_n", "a", rng.uniform(size=(3, 16, 16)), np.empty((0, 3, 16, 16)))
    with pytest.raises(SystemExit, match="empty"):
        check(tmp_path / "empty_n")

    for name, bad_mask, message in (("mask_1d", np.ones((16,)), "mask must be"),
                                    ("mask_hwc", np.ones((16, 16, 1)), "mask must be"),
                                    ("mask_nan", np.full((16, 16), np.nan), "not finite")):
        save_fiducial(tmp_path / name, "a", *images(), bad_mask)
        with pytest.raises(SystemExit, match=message):
            check(tmp_path / name)

    save_fiducial(tmp_path / "all_obs", "a", *images(), np.ones((16, 16)))
    check(tmp_path / "all_obs")
    assert "WARNING: mask observes all pixels" in capsys.readouterr().out


def test_single_sample_and_strict_json(tmp_path):
    for index in range(2):
        truth, samples = images(index, count=1)
        save_fiducial(tmp_path / "one", f"f{index}", truth, samples, np.ones((16, 16)))
    psnr.run(tmp_path / "one", tmp_path / "psnr_out")
    with pytest.raises(SystemExit, match="at least 2 samples"):
        mira.run(tmp_path / "one", tmp_path / "mira_out")

    for index in range(2):
        truth, samples = images(index, count=3)
        save_fiducial(tmp_path / "three", f"f{index}", truth, samples)
    mira.run(tmp_path / "three", tmp_path / "mira_out", num_runs=2)
    text = (tmp_path / "mira_out" / "mira.json").read_text()
    assert "NaN" not in text
    assert json.loads(text)["std_over_fiducials"] is None
