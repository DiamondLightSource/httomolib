from typing import Literal
import numpy as np
import pytest

from httomolib.misc.rescale import rescale_to_int


def test_rescale_no_change():
    data = np.random.randint(0, 255, size=(50, 10, 50), dtype=np.uint8).astype(
        np.float32
    )

    res_cpu = rescale_to_int(data, bits=8, glob_stats=(0.0, 255.0, 100.0, data.size))

    assert res_cpu.dtype == np.uint8
    np.testing.assert_array_equal(res_cpu, data)


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_rescale_no_change_no_stats(bits: Literal[8, 16, 32]):
    data = np.ones((30, 10, 50), dtype=np.float32)
    data[0, 0] = 0.0
    data[13, 1] = (2**bits) - 1

    res_cpu = rescale_to_int(data, bits=bits)

    assert res_cpu.dtype.itemsize == bits // 8


def test_rescale_double():
    data = np.ones((30, 5, 50), dtype=np.float32)

    res_cpu = rescale_to_int(data, bits=8, glob_stats=(0, 2, 100, data.size))

    np.testing.assert_array_almost_equal(res_cpu, 127.0)


def test_rescale_double_offset():
    data = np.ones((30, 10, 50), dtype=np.float32) + 10

    res_cpu = rescale_to_int(data, bits=8, glob_stats=(10, 12, 100, data.size))

    np.testing.assert_array_almost_equal(res_cpu, 127.0)


@pytest.mark.parametrize("bits", [8, 16])
def test_rescale_double_offset_min_percentage(bits: Literal[8, 16, 32]):
    data = np.ones((30, 10, 50), dtype=np.float32) + 15
    data[0, 0, 0] = 10
    data[0, 0, 1] = 20

    res_cpu = rescale_to_int(
        data,
        bits=bits,
        glob_stats=(10, 20, 100, data.size),
        perc_range_min=10.0,
        perc_range_max=90.0,
    )

    max = (2**bits) - 1
    num = int(5 / 8 * max)
    # note: with 32bit, the float type actually overflows and the result is not full precision
    res_cpu = res_cpu.astype(np.float32)
    np.testing.assert_array_almost_equal(res_cpu[1:, :, :], num)
    assert res_cpu[0, 0, 0] == 0.0
    assert res_cpu[0, 0, 1] == max


def test_tomo_data_scale(host_data):

    res_cpu = rescale_to_int(
        host_data.astype(np.float32), perc_range_min=10, perc_range_max=90, bits=8
    )

    assert res_cpu.dtype == np.uint8


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_uint_endpoints_are_saturated_before_conversion(bits):
    data = np.array([[[-1, 0, 0.5, 1, 2]]], dtype=np.float32)
    result = rescale_to_int(data, bits=bits, glob_stats=(0, 1, 0, data.size))
    assert result[0, 0, 0] == result[0, 0, 1] == 0
    assert result[0, 0, 3] == result[0, 0, 4] == np.iinfo(result.dtype).max
    assert int(result[0, 0, 2]) == (2**31 if bits == 32 else (2**bits - 1) // 2)


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("global_stats", [False, True])
def test_nonfinite_values_are_zero_for_statistics_and_scaling(bits, global_stats):
    data = np.array([[[10, 20, np.nan, np.inf, -np.inf]]], dtype=np.float32)
    original = data.copy()
    clean = np.array([[[10, 20, 0, 0, 0]]], dtype=np.float32)
    kwargs = {"glob_stats": (0, 20, 0, data.size)} if global_stats else {}
    np.testing.assert_array_equal(
        rescale_to_int(data, bits=bits, **kwargs),
        rescale_to_int(clean, bits=bits, **kwargs),
    )
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_all_nonfinite_and_constant_data_produce_zeros(bits):
    for data in (
        np.array([[[np.nan, np.inf, -np.inf]]], np.float32),
        np.full((2, 3, 4), 5, np.float32),
    ):
        np.testing.assert_array_equal(rescale_to_int(data, bits=bits), 0)
    np.testing.assert_array_equal(
        rescale_to_int(
            np.arange(4, dtype=np.float32).reshape(1, 1, 4),
            bits=bits,
            perc_range_min=50,
            perc_range_max=50,
        ),
        0,
    )


@pytest.mark.parametrize("layout", ["strided", "readonly", "unaligned"])
def test_rescale_buffer_layouts_and_input_ownership(layout):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    if layout == "strided":
        data = data[..., ::-1]
    elif layout == "readonly":
        data.flags.writeable = False
    else:
        data = np.ndarray(
            data.shape, dtype=data.dtype, buffer=b"x" + data.tobytes(), offset=1
        )
    original = data.copy()
    result = rescale_to_int(data)
    np.testing.assert_array_equal(result, rescale_to_int(original))
    np.testing.assert_array_equal(data, original)
    assert result.flags.c_contiguous and not np.shares_memory(data, result)


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("limits", ["large", "tiny"])
def test_extreme_float32_ranges_are_safe(bits, limits):
    largest = np.finfo(np.float32).max
    smallest = np.nextafter(np.float32(0), np.float32(1))
    data = np.array(
        [[[-largest, 0, largest] if limits == "large" else [0, smallest]]], np.float32
    )
    result = rescale_to_int(data, bits=bits)
    assert result.flat[0] == 0
    assert result.flat[-1] == np.iinfo(result.dtype).max
    if limits == "large":
        assert 0 < result.flat[1] < result.flat[-1]


@pytest.mark.parametrize(
    "options",
    [
        {"perc_range_min": -1},
        {"perc_range_max": 101},
        {"perc_range_min": 90, "perc_range_max": 10},
        {"perc_range_min": np.nan},
        {"perc_range_max": np.inf},
        {"glob_stats": ()},
        {"glob_stats": (0, 1, 0)},
        {"glob_stats": (1, 0, 0, 3)},
        {"glob_stats": (np.nan, 1, 0, 3)},
        {"glob_stats": (0, np.inf, 0, 3)},
        {"glob_stats": (False, 1, 0, 3)},
        {"glob_stats": ("zero", 1, 0, 3)},
        {"glob_stats": (0, 1e100, 0, 3)},
    ],
)
def test_rescale_invalid_parameters(options):
    with pytest.raises(ValueError):
        rescale_to_int(np.ones((1, 2, 3), np.float32), **options)


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize(
    "kind", ["empty", "unaligned", "reversed", "nan_bounds", "negative_factor"]
)
def test_rescale_binding_rejects_unsafe_calls(bits, kind):
    from httomolib.core import modules

    binding = getattr(modules, f"rescale_to_int_{bits}bit_C")
    data = np.ones((1, 2, 3), np.float32)
    lo, hi, factor = 0, 1, 1
    if kind == "empty":
        data = data[:0]
    elif kind == "unaligned":
        data = np.ndarray(
            data.shape, dtype=data.dtype, buffer=b"x" + data.tobytes(), offset=1
        )
    elif kind == "reversed":
        lo, hi = 1, 0
    elif kind == "nan_bounds":
        lo = np.nan
    else:
        factor = -1
    with pytest.raises(ValueError):
        binding(data, lo, hi, factor)


@pytest.mark.parametrize("bits", [8, 16])
def test_rescale_cpu_gpu_parity(bits):
    try:
        from httomolibgpu import cupywrapper
        from httomolibgpu.misc.rescale import rescale_to_int as gpu_rescale
    except ImportError:
        pytest.skip("HTTomolibGPU not installed")
    if not cupywrapper.cupy_run:
        pytest.skip("CUDA unavailable")
    cp = cupywrapper.cp
    data = np.arange(256, dtype=np.float32).reshape(4, 8, 8)
    data[0, 0, :3] = [np.nan, np.inf, -np.inf]
    kwargs = dict(perc_range_min=10, perc_range_max=90, bits=bits)
    np.testing.assert_array_equal(
        rescale_to_int(data, **kwargs), gpu_rescale(cp.asarray(data), **kwargs).get()
    )
