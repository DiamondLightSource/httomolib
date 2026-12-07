#!/usr/bin/env python3
"""Generate CPU method illustrations without CUDA or downloaded datasets."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from _validation_utils import environment, repository_root, synthetic_acquisition

sys.path.insert(0, str(repository_root()))

from httomolib import binary_thresholding, dark_flat_field_correction, data_checker
from httomolib import data_reducer, paganin_filter, rescale_to_int, save_to_images
from httomolib.misc.blend import seam_blend_stitched_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root() / "docs/source/_static/figures/method_guides",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = synthetic_acquisition()
    corrected = dark_flat_field_correction(
        fixture["raw"], fixture["flats"], fixture["darks"]
    )
    integrals = -np.log(corrected)
    noisy = dark_flat_field_correction(
        fixture["noisy_raw"], fixture["flats"], fixture["darks"], lower_bound=1e-6
    )
    phase = paganin_filter(
        noisy, pixel_size=1.28, distance=1, energy=53, ratio_delta_beta=250
    )
    reduced = data_reducer(integrals, axis=1)
    stitched = np.concatenate([integrals[..., :48], integrals[..., 32:]], axis=2)
    blended = seam_blend_stitched_data(stitched, overlap=16, seam_index=48)
    np.testing.assert_allclose(blended, integrals, atol=1e-7)
    preview = rescale_to_int(integrals, perc_range_min=10, perc_range_max=90)
    mask = binary_thresholding(integrals, val_intensity=0.3)
    damaged = integrals.copy()
    damaged[0, 25:35, 30:40] = np.nan
    repaired = data_checker(damaged.copy(), verbosity=False)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 130})

    def panel(filename, panels, caption):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(5 * len(panels), 3.6), constrained_layout=True
        )
        for ax, (image, title, limits, label) in zip(np.atleast_1d(axes), panels):
            im = ax.imshow(
                image, cmap="gray", aspect="auto", vmin=limits[0], vmax=limits[1]
            )
            ax.set(
                title=title,
                xlabel="Detector column",
                ylabel="Detector row / view index",
            )
            fig.colorbar(im, ax=ax, label=label)
        fig.suptitle(caption, fontsize=11)
        fig.savefig(args.output / (filename + ".png"))
        plt.close(fig)

    panel(
        "normalisation",
        [
            (fixture["raw"][0], "Raw detector counts", (0, 21000), "counts"),
            (corrected[0], "Corrected transmission", (0, 1.1), "transmission"),
        ],
        "Synthetic detector model: illumination and dark-offset correction",
    )
    panel(
        "phase",
        [
            (-np.log(noisy[0]), "Without phase retrieval", (0, 0.9), "line integral"),
            (phase[0], "Paganin output", (0, 0.9), "phase-retrieved value"),
        ],
        "Algorithm illustration; this fixture does not simulate wave propagation",
    )
    panel(
        "reduction",
        [
            (integrals[:, 32, :], "One detector row", (0, 0.9), "line integral"),
            (
                reduced[:, 0, :],
                "Mean over detector rows",
                (0, 0.9),
                "mean line integral",
            ),
        ],
        "Mean reduction retains a length-one detector-row axis",
    )
    panel(
        "blending",
        [
            (stitched[0], "Duplicated overlap", (0, 0.9), "line integral"),
            (blended[0], "Blended and shortened", (0, 0.9), "line integral"),
        ],
        "Known 16-pixel overlap; no registration estimation",
    )
    panel(
        "rescaling",
        [
            (integrals[0], "Float32 data", (0, 0.9), "line integral"),
            (preview[0], "10–90% range cutoffs", (0, 255), "uint8"),
        ],
        "Range percentages are not histogram percentiles",
    )
    panel(
        "segmentation",
        [
            (integrals[0], "Float32 data", (0, 0.9), "line integral"),
            (mask[0], "Manual threshold: 0.3", (0, 1), "binary mask"),
        ],
        "Threshold masks do not establish material identity",
    )
    panel(
        "inspection",
        [
            (damaged[0], "Nonfinite patch", (0, 0.9), "line integral"),
            (repaired[0], "Patch replaced by zeros", (0, 0.9), "line integral"),
        ],
        "Numerical repair cannot recover missing measurements",
    )
    with TemporaryDirectory() as temporary:
        save_to_images(preview, temporary, axis=0, file_format="png")
        with Image.open(Path(temporary) / "images8bit_png/00000.png") as image:
            exported = np.asarray(image).copy()
        np.testing.assert_array_equal(exported, preview[0])
    panel(
        "export",
        [
            (preview[0], "Array before export", (0, 255), "uint8"),
            (exported, "PNG read back", (0, 255), "uint8"),
        ],
        "Lossless PNG round-trip; no additional rescaling",
    )
    manifest = dict(
        environment=environment(),
        seed=7,
        shape=list(integrals.shape),
        source="synthetic_acquisition; noiseless calibration and seeded Poisson example",
        figures=sorted(p.name for p in args.output.glob("*.png")),
    )
    (args.output / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print("Saved", len(manifest["figures"]), "CPU method figures to", args.output)


if __name__ == "__main__":
    main()
