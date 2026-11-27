"""CPU Paganin regression references copied from HTTomolibGPU.

Use the GPU units, parameters, expected values and numerical tolerances.
"""

import numpy as np
import pytest
from httomolib.prep.phase import paganin_filter
from numpy.testing import assert_allclose

eps = 1e-6


def test_paganin_filter_1D_raises():
    _data = np.ones(10)
    with pytest.raises(ValueError):
        paganin_filter(_data)
    _data = None


@pytest.mark.parametrize(
    "padding",
    [
        ("something", None),
        ("something", [122, 133]),
        ("next_power_of_2", [0, 0]),
        ("next_fast_length", [20, 20]),
        ("use_pad_x_y", [20, "20"]),
        ("use_pad_x_y", [10, 20, 30]),
        ("use_pad_x_y", [20, 20, 30]),
        ("use_pad_x_y", (20, 20)),
        ("use_pad_x_y", None),
    ],
)
def test_paganin_filter_invalid_padding_raises(padding):
    _data = np.ones(10)
    padding_method, pad_x_y = padding
    with pytest.raises(ValueError):
        paganin_filter(
            _data, calculate_padding_value_method=padding_method, pad_x_y=pad_x_y
        )


def test_paganin_filter(host_data):
    filtered_data = paganin_filter(host_data)
    assert filtered_data.ndim == 3
    assert_allclose(np.mean(filtered_data), -6.725061, rtol=eps)
    assert_allclose(np.max(filtered_data), -6.367116, rtol=eps)
    assert filtered_data.dtype == np.float32
    assert filtered_data.flags.c_contiguous


def test_paganin_filter_energy100(host_data):
    filtered_data = paganin_filter(host_data, energy=100.0)
    assert_allclose(np.mean(filtered_data), -6.7109337, rtol=1e-05)
    assert_allclose(np.min(filtered_data), -6.9103956, rtol=eps)
    assert filtered_data.ndim == 3
    assert filtered_data.dtype == np.float32


def test_paganin_filter_dist3(host_data):
    filtered_data = paganin_filter(host_data, distance=3.0, ratio_delta_beta=500)
    assert_allclose(np.sum(np.mean(filtered_data, axis=(1, 2))), -1214.3943, rtol=1e-06)
    assert_allclose(np.sum(filtered_data), -24870786.0, rtol=1e-06)


@pytest.mark.parametrize(
    "test_case",
    [
        ("next_power_of_2", None, -6.725061, -6.367116),
        ("next_fast_length", None, -6.677313, -6.096187),
        ("use_pad_x_y", [0, 0], -6.677313, -6.096187),
        ("use_pad_x_y", [80, 80], -6.73193, -6.405338),
        ("use_pad_x_y", [45, 75], -6.726483, -6.37466),
    ],
)
def test_paganin_filter_padding_options(host_data, test_case):
    padding_method, pad_x_y, test_mean, test_max = test_case
    filtered_data = paganin_filter(
        host_data, calculate_padding_value_method=padding_method, pad_x_y=pad_x_y
    )
    assert filtered_data.ndim == 3
    assert_allclose(np.mean(filtered_data), test_mean, rtol=eps)
    assert_allclose(np.max(filtered_data), test_max, rtol=eps)
    assert filtered_data.dtype == np.float32
    assert filtered_data.flags.c_contiguous


@pytest.mark.parametrize(
    "options",
    [
        {"pixel_size": 0},
        {"pixel_size": np.inf},
        {"pixel_size": True},
        {"distance": -1},
        {"distance": np.nan},
        {"energy": 0},
        {"energy": -1},
        {"ratio_delta_beta": -1},
        {"ratio_delta_beta": np.inf},
        {"calculate_padding_value_method": "use_pad_x_y", "pad_x_y": [-1, 2]},
    ],
)
def test_paganin_rejects_invalid_physical_parameters(options):
    with pytest.raises(ValueError):
        paganin_filter(np.ones((2, 3, 4), np.float32), **options)


@pytest.mark.parametrize("shape", [(1, 0, 4), (0, 3, 4), (2, 3)])
def test_paganin_requires_a_nonempty_projection_stack(shape):
    with pytest.raises(ValueError):
        paganin_filter(np.ones(shape, np.float32))


@pytest.mark.parametrize("options", [{"distance": 0}, {"ratio_delta_beta": 0}])
def test_zero_distance_or_material_ratio_is_only_minus_log(options):
    data = np.linspace(0.2, 1.2, 2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7)
    original = data.copy()
    result = paganin_filter(data, **options)
    assert_allclose(result, -np.log(data), atol=6e-7)
    np.testing.assert_array_equal(data, original)
    assert result.dtype == np.float32 and result.flags.c_contiguous


@pytest.mark.parametrize(
    "padding,pad",
    [("next_power_of_2", None), ("next_fast_length", None), ("use_pad_x_y", [3, 5])],
)
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_cpu_gpu_paganin_parity(padding, pad, dtype):
    try:
        from httomolibgpu import cupywrapper
        from httomolibgpu.prep.phase import paganin_filter as gpu_paganin
    except ImportError:
        pytest.skip("HTTomolibGPU unavailable")
    if not cupywrapper.cupy_run:
        pytest.skip("CUDA unavailable")
    cp = cupywrapper.cp
    data = np.random.default_rng(3).integers(1000, 1100, size=(3, 15, 17)).astype(dtype)
    original = data.copy()
    kwargs = dict(
        pixel_size=1.3,
        distance=0.8,
        energy=70,
        ratio_delta_beta=350,
        calculate_padding_value_method=padding,
        pad_x_y=pad,
    )
    result = paganin_filter(data, **kwargs)
    expected = gpu_paganin(cp.asarray(data), **kwargs).get()
    assert np.isfinite(result).all() and np.isfinite(expected).all()
    assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(data, original)
