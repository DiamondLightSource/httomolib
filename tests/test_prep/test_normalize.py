"""CPU normalization semantics, native binding safety and optional GPU parity."""

import itertools
import numpy as np
import pytest

from httomolib import dark_flat_field_correction
from httomolib.core.modules import dark_flat_field_correction_C


def reference(data, flats, darks, fm=1.0, dm=1.0, upper=None, lower=None):
    flat = (
        flats.mean(axis=0, dtype=np.float32)
        if flats.ndim == 3
        else flats.astype(np.float32)
    )
    dark = (
        darks.mean(axis=0, dtype=np.float32)
        if darks.ndim == 3
        else darks.astype(np.float32)
    )
    flat *= fm
    dark *= dm
    denominator = flat - dark
    denominator[denominator < np.float32(1e-7)] = np.float32(1e-7)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (data.astype(np.float32) - dark) / denominator
    upper = np.float32(1e12 if upper is None else upper)
    lower = np.float32(-1e12 if lower is None else lower)
    result[result > upper] = upper
    result[result <= lower] = lower
    return result


@pytest.mark.parametrize(
    "dtypes", list(itertools.product([np.uint16, np.float32], repeat=3))
)
@pytest.mark.parametrize("stack", [False, True])
@pytest.mark.parametrize(
    "layout", ["contiguous", "strided", "fortran", "readonly", "unaligned"]
)
def test_cpu_matches_reference_and_preserves_inputs(dtypes, stack, layout):
    rng = np.random.default_rng(3)
    arrays = [
        rng.integers(low, high, size=shape).astype(dtype)
        for low, high, shape, dtype in (
            (10, 90, (5, 4, 6), dtypes[0]),
            (90, 120, (3, 4, 6) if stack else (4, 6), dtypes[1]),
            (1, 9, (2, 4, 6) if stack else (4, 6), dtypes[2]),
        )
    ]
    if layout == "strided":
        arrays = [a[..., ::-1] for a in arrays]
    elif layout == "fortran":
        arrays = [np.asfortranarray(a) for a in arrays]
    elif layout == "readonly":
        for a in arrays:
            a.flags.writeable = False
    elif layout == "unaligned":
        arrays = [
            np.ndarray(a.shape, dtype=a.dtype, buffer=b"x" + a.tobytes(), offset=1)
            for a in arrays
        ]
    originals = [a.copy() for a in arrays]
    result = dark_flat_field_correction(
        *arrays,
        flats_multiplier=1.25,
        darks_multiplier=0.5,
        upper_bound=0.8,
        lower_bound=0.2,
    )
    np.testing.assert_allclose(
        result, reference(*arrays, fm=1.25, dm=0.5, upper=0.8, lower=0.2), rtol=2e-6
    )
    assert result.dtype == np.float32 and result.flags.c_contiguous
    for a, original in zip(arrays, originals):
        np.testing.assert_array_equal(a, original)
        assert not np.shares_memory(result, a)


@pytest.mark.parametrize("flat_stack,dark_stack", [(False, True), (True, False)])
def test_calibration_stacks_are_independent(flat_stack, dark_stack):
    data = np.full((3, 2, 4), 12, dtype=np.uint16)
    flat = np.full((2, 4), 22, dtype=np.uint16)
    dark = np.full((2, 4), 2, dtype=np.float32)
    if flat_stack:
        flat = np.stack([flat - 2, flat + 2])
    if dark_stack:
        dark = np.stack([dark - 2, dark + 2])
    np.testing.assert_allclose(dark_flat_field_correction(data, flat, dark), 0.5)


def test_epsilon_floor_default_limits_and_nonfinite_values():
    data = np.array([[[2, 0, 2, np.nan, np.inf, -np.inf]]], np.float32)
    flats = np.array([[1, 1, 0, 2, 2, 2]], np.float32)
    darks = np.ones((1, 6), np.float32)
    result = dark_flat_field_correction(data, flats, darks)
    np.testing.assert_allclose(result, reference(data, flats, darks), equal_nan=True)
    np.testing.assert_allclose(result[0, 0, :3], [1e7, -1e7, 1e7])
    assert result[0, 0, 4] == np.float32(1e12)
    assert result[0, 0, 5] == np.float32(-1e12)


@pytest.mark.parametrize("bound", ["upper_bound", "lower_bound"])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("enabled", [False, True])
def test_clipping_warnings(bound, count, enabled, capsys):
    clipped, other = (0.75, 0.25) if bound == "upper_bound" else (0.25, 0.75)
    data = np.array([clipped] * count + [other] * (4 - count), np.float32).reshape(
        1, 2, 2
    )
    dark_flat_field_correction(
        data,
        np.ones((2, 2), np.float32),
        np.zeros((2, 2), np.float32),
        **{bound: 0.5},
        clipping_warning=enabled,
    )
    expected = (
        "Warning! The output data of 'dark_flat_field_correction' method contains "
        f"\033[31m{count*25}\033[0m percent of '{bound}' clipped data.\n"
        if enabled and count >= 2
        else ""
    )
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("name", ["data", "flats", "darks"])
@pytest.mark.parametrize("invalid", ["list", "dtype", "empty", "shape", "endian"])
def test_invalid_arrays(name, invalid):
    arrays = dict(
        data=np.ones((2, 3, 4), np.float32),
        flats=np.ones((3, 4), np.float32),
        darks=np.zeros((3, 4), np.float32),
    )
    a = arrays[name]
    if invalid == "list":
        arrays[name] = a.tolist()
    elif invalid == "dtype":
        arrays[name] = a.astype(np.float64)
    elif invalid == "empty":
        arrays[name] = a[:0]
    elif invalid == "shape":
        arrays[name] = np.ones((3, 1), np.float32)
    else:
        arrays[name] = a.astype(">f4")
    with pytest.raises((ValueError, TypeError)):
        dark_flat_field_correction(**arrays)


@pytest.mark.parametrize(
    "options",
    [
        {"flats_multiplier": "1"},
        {"darks_multiplier": None},
        {"upper_bound": []},
        {"lower_bound": "0"},
        {"clipping_warning": 1},
    ],
)
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        dark_flat_field_correction(
            np.ones((1, 2, 3), np.float32),
            np.ones((2, 3), np.float32),
            np.zeros((2, 3), np.float32),
            **options,
        )


@pytest.mark.parametrize("kind", ["shape", "dtype", "strides", "empty", "calibration"])
def test_binding_rejects_unsafe_direct_calls(kind):
    data = np.ones((2, 3, 4), np.float32)
    flats = np.ones((3, 4), np.float32)
    if kind == "shape":
        data = data[0]
    elif kind == "dtype":
        data = data.astype(np.float64)
    elif kind == "strides":
        data = data[..., ::-1]
    elif kind == "empty":
        data = data[:0]
    else:
        flats = flats[:1]
    with pytest.raises(ValueError):
        dark_flat_field_correction_C(
            data, flats, np.zeros((3, 4), np.float32), 1e12, -1e12
        )


def test_cpu_gpu_parity(host_data, host_flats, host_darks):
    try:
        from httomolibgpu import cupywrapper
        from httomolibgpu.prep.normalize import (
            dark_flat_field_correction as gpu_correct,
        )
    except ImportError:
        pytest.skip("HTTomolibGPU is not installed")
    if not cupywrapper.cupy_run:
        pytest.skip("CUDA is unavailable")
    cp = cupywrapper.cp
    options = dict(
        flats_multiplier=1.1, darks_multiplier=0.9, upper_bound=0.8, lower_bound=0.1
    )
    cpu = dark_flat_field_correction(host_data, host_flats, host_darks, **options)
    gpu = gpu_correct(
        cp.asarray(host_data), cp.asarray(host_flats), cp.asarray(host_darks), **options
    )
    np.testing.assert_allclose(cpu, gpu.get(), rtol=2e-6, atol=2e-7)
