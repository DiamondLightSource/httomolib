import numpy as np
import pytest

from numpy.testing import assert_equal

from httomolib.misc.utils import data_checker, __zeros_check


def test_data_checker_naninfs_uint16_1():
    data_input = np.ones(shape=(10, 10, 10)).astype(np.uint16) * 100
    data_output = data_checker(data_input.copy(), infsnans_correct=True)

    assert data_output.dtype == data_input.dtype
    assert data_output.shape == (10, 10, 10)


def test_data_checker_naninfs_float32_1():
    data_input = np.random.randint(0, 255, size=(10, 10, 10), dtype=np.uint8).astype(
        np.float32
    )
    data_input[1, 1, 1] = -np.inf
    data_input[1, 1, 2] = np.inf
    data_input[1, 1, 3] = np.nan

    data_output = data_checker(data_input.copy(), infsnans_correct=True)

    assert_equal(
        data_output[1, 1, 1],
        0,
    )
    assert_equal(
        data_output[1, 1, 2],
        0,
    )
    assert_equal(
        data_output[1, 1, 3],
        0,
    )
    assert data_output.dtype == data_output.dtype
    assert data_output.shape == (10, 10, 10)


@pytest.mark.parametrize("datatype", [np.uint16, np.float32])
def test_zeros_1(datatype):
    data_input = np.ones(shape=(10, 10, 10), dtype=datatype) * 100
    zeros_count = __zeros_check(
        data_input.copy(), verbosity=True, percentage_threshold=50, method_name=None
    )

    assert zeros_count == 0


@pytest.mark.parametrize("datatype", [np.uint16, np.float32])
def test_zeros_2(datatype):
    data_input = np.ones(shape=(10, 10, 10), dtype=datatype) * 100
    data_input[2:7, 1, 1] = 0
    zeros_count = __zeros_check(
        data_input.copy(), verbosity=True, percentage_threshold=50, method_name=None
    )

    assert zeros_count == 5


@pytest.mark.parametrize("datatype", [np.uint16, np.float32])
def test_zeros_3(datatype):
    data_input = np.ones(shape=(10, 10, 10), dtype=datatype) * 100
    data_input[2:7, :, :] = 0
    zeros_count = __zeros_check(
        data_input.copy(), verbosity=True, percentage_threshold=50, method_name=None
    )

    assert zeros_count == 500


@pytest.mark.parametrize("layout", ["strided", "readonly", "unaligned"])
def test_data_checker_returns_the_corrected_working_buffer(layout):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    data[0, 0, 0] = np.nan
    data[1, 1, 1] = np.inf
    if layout == "strided":
        data = data[..., ::-1]
    elif layout == "readonly":
        data.flags.writeable = False
    else:
        data = np.ndarray(
            data.shape, dtype=data.dtype, buffer=b"x" + data.tobytes(), offset=1
        )
    expected = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
    result = data_checker(data, verbosity=False)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_zero_count_is_exact_beyond_float32_integer_precision(dtype):
    from httomolib.core import modules

    function = (
        modules.count_zeros_16bit_data_C
        if dtype == np.uint16
        else modules.count_zeros_32bit_float_data_C
    )
    data = np.zeros((1, 1, 2**24 + 1), dtype=dtype)
    assert int(function(data)[0]) == data.size


@pytest.mark.parametrize(
    "name",
    [
        "count_zeros_16bit_data_C",
        "count_zeros_32bit_float_data_C",
        "check_nans_infs_32bit_float_data_C",
    ],
)
def test_inspection_binding_rejects_empty_arrays(name):
    from httomolib.core import modules

    dtype = np.uint16 if "16bit" in name else np.float32
    with pytest.raises(ValueError):
        getattr(modules, name)(np.empty((0, 2, 3), dtype))


def test_validation_does_not_modify_the_callers_type_list():
    from httomolib.misc.utils import __check_variable_type

    expected = [int]
    __check_variable_type(1, expected, "value", [], "test")
    assert expected == [int]
