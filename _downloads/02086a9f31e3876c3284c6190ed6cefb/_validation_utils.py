"""Small CPU fixtures and provenance shared by the executable documentation."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os
import platform
import subprocess

import numpy as np


def repository_root():
    for candidate in (
        Path.cwd(),
        *Path.cwd().parents,
        Path(__file__).resolve().parents[3],
    ):
        if (candidate / "httomolib").is_dir() and (
            candidate / "pyproject.toml"
        ).is_file():
            return candidate
    raise FileNotFoundError("Run this example within an HTTomolib source checkout")


def environment():
    packages = {}
    for name in ("httomolib", "numpy", "scipy", "matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "source checkout (not installed)"
    root = repository_root()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        logical_cpus=os.cpu_count(),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS", "runtime default"),
        packages=packages,
        git_revision=revision.stdout.strip(),
        working_tree_modified=bool(dirty.stdout.strip()),
        backend="NumPy/SciPy + CPU C/OpenMP",
    )


def synthetic_acquisition(views=12, rows=64, columns=80, seed=7):
    """Deterministic noiseless detector model; not a phase-propagation simulator."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1 : 1 : complex(rows), -1 : 1 : complex(columns)]
    angles = np.linspace(0, np.pi, views, endpoint=False)
    attenuation = np.stack(
        [
            0.8 * np.exp(-((x - 0.18 * np.sin(a)) ** 2 / 0.2 + y**2 / 0.35))
            + 0.3
            * np.exp(-((x + 0.45) ** 2 / 0.05 + (y - 0.3 * np.cos(a)) ** 2 / 0.08))
            for a in angles
        ]
    ).astype(np.float32)
    transmission = np.exp(-attenuation)
    flat = (19000 + 1200 * x + 500 * np.cos(3 * y)).astype(np.float32)
    dark = (100 + 10 * y).astype(np.float32)
    flats = np.stack([flat - 20, flat + 20])
    darks = np.stack([dark - 2, dark + 2])
    raw = (dark + (flat - dark) * transmission).astype(np.float32)
    noisy = rng.poisson(np.maximum(raw, 0)).astype(np.float32)
    return dict(
        raw=raw,
        noisy_raw=noisy,
        flats=flats,
        darks=darks,
        transmission=transmission,
        attenuation=attenuation,
        angles=angles,
    )
