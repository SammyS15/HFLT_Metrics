"""The `hflt-metrics` command: one sub-command per metric."""
import argparse

from .data import RANGES


def build_parser():
    parser = argparse.ArgumentParser(prog="hflt-metrics", description="PSNR_obs, CMMD and MIRA for posterior samples.")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True,
                        help="folder with one .npz per fiducial (x_true, samples, mask), or a single .npz file")
    common.add_argument("--out", required=True, help="output directory")
    common.add_argument("--range", dest="data_range", choices=list(RANGES), default="unit",
                        help="value range shared by every truth and sample: unit is [0, 1], signed is [-1, 1]")

    psnr = commands.add_parser("psnr", parents=[common], help="PSNR on the observed pixels")
    psnr.add_argument("--roundtrip", action="store_true", help="also score the autoencoder round trip of the truth")
    psnr.add_argument("--vae-optimized", action="store_true",
                      help="also optimise the latent against the truth (GPU, minutes per fiducial)")
    psnr.add_argument("--vae", default=None, help="autoencoder folder; required by --roundtrip and --vae-optimized")
    psnr.add_argument("--max-iters", type=int, default=10000, help="most Adam steps of --vae-optimized")
    psnr.add_argument("--device", default=None, help="for the autoencoder: cuda or cpu (default: cuda if available)")

    cmmd = commands.add_parser("cmmd", parents=[common], help="CMMD against a reference image set")
    cmmd.add_argument("--clip", required=True, help="folder of the downloaded CLIP ViT-L/14@336 (see the README)")
    cmmd.add_argument("--reference", required=True, help="folder of images, or .npz with x (uint8 images) or feats")
    cmmd.add_argument("--skip-reference", type=int, default=0,
                      help="leave out the first N reference images (when they are the truths)")
    cmmd.add_argument("--batch-size", type=int, default=64, help="images per CLIP batch")
    cmmd.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")

    mira = commands.add_parser("mira", parents=[common], help="MIRA calibration score")
    mira.add_argument("--num-runs", type=int, default=100, help="Monte Carlo runs")
    mira.add_argument("--bootstrap", type=int, default=0, help="resamples of the fiducials for an error bar (0: none)")
    mira.add_argument("--seed", type=int, default=0, help="seed of the Monte Carlo")
    mira.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    return parser


def main(argv=None):
    parser = build_parser()
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    if command == "psnr":
        if (options["roundtrip"] or options["vae_optimized"]) and not options["vae"]:
            parser.error("--roundtrip and --vae-optimized need --vae, the autoencoder folder (see the README)")
        if options["vae"] and not (options["roundtrip"] or options["vae_optimized"]):
            parser.error("--vae is only used with --roundtrip or --vae-optimized: add one or both")
        from . import psnr as metric
    elif command == "cmmd":
        from . import cmmd as metric
    else:
        from . import mira as metric
    summary = metric.run(**options)
    print()
    for key, value in summary.items():
        print(f"{key:25s} {value:.4f}" if isinstance(value, float) else f"{key:25s} {value}")


if __name__ == "__main__":
    main()
