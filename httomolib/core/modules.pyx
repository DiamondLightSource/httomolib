cimport numpy as np
import cython
import numpy as np

cdef void _validate_check_buffer(np.ndarray data, bint writable=False) except *:
    if data.size == 0 or not data.flags.aligned:
        raise ValueError("inputData must be nonempty and aligned")
    if writable and not data.flags.writeable:
        raise ValueError("inputData must be writable for in-place correction")


def count_zeros_16bit_data_C(np.ndarray[np.uint16_t, ndim=3, mode="c"] inputData):
    _validate_check_buffer(inputData)
    cdef size_t count = 0
    cdef size_t total = <size_t>inputData.size
    with nogil:
        count_zeros_16bit_data(<const unsigned short*>inputData.data, &count, total)
    return np.array([count], dtype=np.uintp)


def count_zeros_32bit_float_data_C(np.ndarray[np.float32_t, ndim=3, mode="c"] inputData):
    _validate_check_buffer(inputData)
    cdef size_t count = 0
    cdef size_t total = <size_t>inputData.size
    with nogil:
        count_zeros_32bit_float_data(<const float*>inputData.data, &count, total)
    return np.array([count], dtype=np.uintp)


def check_nans_infs_32bit_float_data_C(np.ndarray[np.float32_t, ndim=3, mode="c"] inputData):
    _validate_check_buffer(inputData, writable=True)
    cdef unsigned char found = 0
    cdef size_t total = <size_t>inputData.size
    with nogil:
        check_nans_infs_32bit_float_data(<float*>inputData.data, &found, total)
    return np.array([found], dtype=np.uint8)


cdef void _validate_rescale_input(np.ndarray data, float input_min,
                                 float input_max, float factor) except *:
    if data.size == 0:
        raise ValueError("inputData must be nonempty")
    if not data.flags.aligned:
        raise ValueError("inputData must be aligned")
    if not np.isfinite(input_min) or not np.isfinite(input_max) or input_min > input_max:
        raise ValueError("input bounds must be finite and ordered")
    if np.isnan(factor) or factor < 0:
        raise ValueError("factor must be nonnegative and not NaN")


def rescale_to_int_8bit_C(np.ndarray[np.float32_t, ndim=3, mode="c"] inputData,
                             float input_min, float input_max, float factor):
    _validate_rescale_input(inputData, input_min, input_max, factor)
    cdef size_t total_elements = <size_t>inputData.size
    cdef np.ndarray[np.uint8_t, ndim=3, mode="c"] outputData = np.empty(
        (inputData.shape[0], inputData.shape[1], inputData.shape[2]), dtype=np.uint8
    )
    with nogil:
        rescale_float_to_int8(<const float*>inputData.data,
            <unsigned char*>outputData.data, input_min, input_max, factor, total_elements)
    return outputData


def rescale_to_int_16bit_C(np.ndarray[np.float32_t, ndim=3, mode="c"] inputData,
                             float input_min, float input_max, float factor):
    _validate_rescale_input(inputData, input_min, input_max, factor)
    cdef size_t total_elements = <size_t>inputData.size
    cdef np.ndarray[np.uint16_t, ndim=3, mode="c"] outputData = np.empty(
        (inputData.shape[0], inputData.shape[1], inputData.shape[2]), dtype=np.uint16
    )
    with nogil:
        rescale_float_to_int16(<const float*>inputData.data,
            <unsigned short*>outputData.data, input_min, input_max, factor, total_elements)
    return outputData


def rescale_to_int_32bit_C(np.ndarray[np.float32_t, ndim=3, mode="c"] inputData,
                             float input_min, float input_max, float factor):
    _validate_rescale_input(inputData, input_min, input_max, factor)
    cdef size_t total_elements = <size_t>inputData.size
    cdef np.ndarray[np.uint32_t, ndim=3, mode="c"] outputData = np.empty(
        (inputData.shape[0], inputData.shape[1], inputData.shape[2]), dtype=np.uint32
    )
    with nogil:
        rescale_float_to_int32(<const float*>inputData.data,
            <unsigned int*>outputData.data, input_min, input_max, factor, total_elements)
    return outputData


cdef extern from "dark_flat_field_correction.h":
    void dark_flat_field_correction_float32(
        const float* data, const float* flats, const float* darks, float* output,
        float upper_bound, float lower_bound, size_t detector_pixels,
        size_t total_elements) noexcept nogil
    void dark_flat_field_correction_uint16(
        const unsigned short* data, const float* flats, const float* darks,
        float* output, float upper_bound, float lower_bound,
        size_t detector_pixels, size_t total_elements) noexcept nogil


def dark_flat_field_correction_C(
    np.ndarray inputData,
    np.ndarray[np.float32_t, ndim=2, mode="c"] flats,
    np.ndarray[np.float32_t, ndim=2, mode="c"] darks,
    float upper_bound, float lower_bound,
):
    """Correct contiguous projections using scaled, mean calibration images."""
    if inputData.ndim != 3 or inputData.size == 0:
        raise ValueError("inputData must be a nonempty 3D array")
    if inputData.dtype not in (np.dtype("float32"), np.dtype("uint16")):
        raise ValueError("inputData must be native float32 or uint16")
    if not inputData.flags.c_contiguous or not inputData.flags.aligned:
        raise ValueError("inputData must be C-contiguous and aligned")
    if not flats.flags.aligned or not darks.flags.aligned:
        raise ValueError("calibration arrays must be aligned")
    if (flats.shape[0] != inputData.shape[1] or
        flats.shape[1] != inputData.shape[2] or
        darks.shape[0] != inputData.shape[1] or
        darks.shape[1] != inputData.shape[2]):
        raise ValueError("calibration detector shapes must match inputData")
    cdef size_t detector_pixels = <size_t>inputData.shape[1] * <size_t>inputData.shape[2]
    cdef size_t total_elements = <size_t>inputData.size
    cdef np.ndarray[np.float32_t, ndim=3, mode="c"] output = np.empty(
        (inputData.shape[0], inputData.shape[1], inputData.shape[2]), dtype=np.float32
    )
    if inputData.dtype == np.dtype("float32"):
        with nogil:
            dark_flat_field_correction_float32(
                <const float*>inputData.data, <const float*>flats.data,
                <const float*>darks.data, <float*>output.data,
                upper_bound, lower_bound, detector_pixels, total_elements)
    else:
        with nogil:
            dark_flat_field_correction_uint16(
                <const unsigned short*>inputData.data, <const float*>flats.data,
                <const float*>darks.data, <float*>output.data,
                upper_bound, lower_bound, detector_pixels, total_elements)
    return output
