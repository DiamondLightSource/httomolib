"""HTTomolibGPU correctness regressions copied for the CPU implementation.

Expected numerical values, tolerances, shape/dtype checks and warning assertions
are retained from tests/test_prep/test_normalize.py in HTTomolibGPU. Only backend
operations and fixtures are adapted: NumPy arrays, host fixtures and -np.log.
The CUDA timing scaffold is deliberately not copied.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from httomolib.prep.normalize import dark_flat_field_correction


def test_dark_flat_field_correction_1D_raises(host_data, host_flats, host_darks):
    _data_1d = np.ones(10)
    with pytest.raises(ValueError):
        dark_flat_field_correction(_data_1d, host_flats, host_darks)
    with pytest.raises(ValueError):
        dark_flat_field_correction(host_data, _data_1d, host_darks)


def test_dark_flat_field_upper_bound(host_data, host_flats, host_darks):
    data_normalize = dark_flat_field_correction(
        np.copy(host_data),
        host_flats,
        host_darks,
        flats_multiplier=1,
        darks_multiplier=1,
        upper_bound=0.8,
        lower_bound=None,
    )
    assert data_normalize.dtype == np.float32
    assert_allclose(np.mean(data_normalize), 0.6904512, rtol=1e-06)
    assert_allclose(np.mean(data_normalize, axis=(1, 2)).sum(), 124.28119, rtol=1e-06)
    assert data_normalize.flags.c_contiguous


def test_dark_flat_field_lower_bound(host_data, host_flats, host_darks):
    data_normalize = dark_flat_field_correction(
        np.copy(host_data),
        host_flats,
        host_darks,
        flats_multiplier=1,
        darks_multiplier=1,
        upper_bound=None,
        lower_bound=0.1,
    )
    assert data_normalize.dtype == np.float32
    assert_allclose(np.mean(data_normalize), 0.8285064, rtol=1e-06)
    assert_allclose(np.mean(data_normalize, axis=(1, 2)).sum(), 149.13116, rtol=1e-06)
    assert data_normalize.flags.c_contiguous


def test_dark_flat_field_upper_and_lower_bound(host_data, host_flats, host_darks):
    data_normalize = dark_flat_field_correction(
        np.copy(host_data),
        host_flats,
        host_darks,
        flats_multiplier=1,
        darks_multiplier=1,
        upper_bound=0.7,
        lower_bound=0.2,
    )
    assert data_normalize.dtype == np.float32
    assert_allclose(np.mean(data_normalize), 0.6218485, rtol=1e-06)
    assert_allclose(np.mean(data_normalize, axis=(1, 2)).sum(), 111.93274, rtol=1e-06)
    assert data_normalize.flags.c_contiguous


@pytest.mark.parametrize(
    "clipping_warning", [None, False, True], ids=["default", "off", "on"]
)
@pytest.mark.parametrize(
    "clipped_count", [1, 2, 3], ids=["25_percent", "50_percent", "75_percent"]
)
@pytest.mark.parametrize("bound", ["upper_bound", "lower_bound"])
def test_dark_flat_field_clipping_warning(
    clipping_warning, clipped_count, bound, capsys
):
    clipped_value, other_value = (
        (0.75, 0.25) if bound == "upper_bound" else (0.25, 0.75)
    )
    data_host = np.array(
        [clipped_value] * clipped_count + [other_value] * (4 - clipped_count),
        dtype=np.float32,
    ).reshape(1, 2, 2)
    flats = np.ones((1, 2, 2), dtype=np.float32)
    darks = np.zeros((1, 2, 2), dtype=np.float32)
    kwargs = {bound: 0.5}
    if clipping_warning is not None:
        kwargs["clipping_warning"] = clipping_warning
    result = dark_flat_field_correction(np.asarray(data_host), flats, darks, **kwargs)
    captured = capsys.readouterr()
    if clipping_warning and clipped_count >= 2:
        assert (
            captured.out
            == f"Warning! The output data of 'dark_flat_field_correction' method contains \x1b[31m{clipped_count * 25}\x1b[0m percent of '{bound}' clipped data.\n"
        )
    else:
        assert captured.out == ""
    assert captured.err == ""
    expected = (
        np.minimum(data_host, 0.5)
        if bound == "upper_bound"
        else np.maximum(data_host, 0.5)
    )
    assert_allclose(result, expected)


def test_dark_flat_field_minus_log_correction(host_data, host_flats, host_darks):
    data_normalize = dark_flat_field_correction(
        np.copy(host_data), host_flats, host_darks
    )
    data_normalize = -np.log(data_normalize)
    assert data_normalize.dtype == np.float32
    assert_allclose(np.mean(data_normalize), 0.2892469, rtol=1e-06)
    assert_allclose(np.mean(data_normalize, axis=(1, 2)).sum(), 52.064465, rtol=1e-06)
    assert_allclose(np.median(data_normalize), 0.01723744, rtol=1e-06)
    assert_allclose(np.std(data_normalize), 0.524382, rtol=1e-06)
    assert data_normalize.flags.c_contiguous


def test_dark_flat_field_minus_log_scale(host_data, host_flats, host_darks):
    data_normalize = dark_flat_field_correction(
        np.copy(host_data),
        host_flats,
        host_darks,
        flats_multiplier=10.0,
        darks_multiplier=10.0,
    )
    data_normalize = -np.log(data_normalize)
    assert data_normalize.dtype == np.float32
    assert_allclose(np.mean(data_normalize), 2.5918312, rtol=1e-06)
    assert_allclose(np.mean(data_normalize, axis=(1, 2)).sum(), 466.5298, rtol=1e-06)
    assert_allclose(np.median(data_normalize), 2.3198225, rtol=1e-06)
    assert_allclose(np.std(data_normalize), 0.5243825, rtol=1e-06)
    assert data_normalize.flags.c_contiguous


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("flat_stack", [False, True], ids=["2d-flats", "3d-flats"])
@pytest.mark.parametrize("dark_stack", [False, True], ids=["2d-darks", "3d-darks"])
def test_calibration_images_keep_their_detector_rows(dtype, flat_stack, dark_stack):
    flat_image = np.asarray([[22, 22, 22], [42, 42, 42]], dtype=dtype)
    dark_image = np.asarray([[2, 2, 2], [6, 6, 6]], dtype=dtype)
    flats = np.stack([flat_image - 2, flat_image + 2]) if flat_stack else flat_image
    darks = np.stack([dark_image - 2, dark_image + 2]) if dark_stack else dark_image
    data = np.asarray([[[12, 12, 12], [24, 24, 24]]] * 2, dtype=dtype)
    originals = [array.copy() for array in (data, flats, darks)]
    result = dark_flat_field_correction(data, flats, darks)
    assert_allclose(result, 0.5)
    assert result.shape == data.shape
    assert result.dtype == np.float32
    for array, original in zip((data, flats, darks), originals):
        np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("name", ["flats", "darks"])
@pytest.mark.parametrize("shape", [(2, 1), (1, 1, 3), (0, 2, 3), (0, 3)])
def test_calibration_requires_nonempty_matching_detector_images(name, shape):
    data = np.ones((2, 2, 3), dtype=np.float32)
    calibration = {
        "flats": np.ones((2, 3), dtype=np.float32),
        "darks": np.zeros((2, 3), dtype=np.float32),
    }
    calibration[name] = np.ones(shape, dtype=np.float32)
    with pytest.raises(ValueError, match=name):
        dark_flat_field_correction(data, **calibration)
