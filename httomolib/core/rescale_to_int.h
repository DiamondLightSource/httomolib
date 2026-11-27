/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#ifndef HTTOMOLIB_RESCALE_TO_INT_H
#define HTTOMOLIB_RESCALE_TO_INT_H
#include <stddef.h>

#ifdef _WIN32
#define HTTOMOLIB_RESCALE_API __declspec(dllexport)
#else
#define HTTOMOLIB_RESCALE_API
#endif

/* Non-overlapping contiguous buffers; finite ordered input bounds, nonnegative
 * factor (positive infinity selects overflow-safe scaling). Returns zero. */
HTTOMOLIB_RESCALE_API int rescale_float_to_int8(
    const float *input, unsigned char *output, float input_min, float input_max,
    float factor, size_t total_elements);
HTTOMOLIB_RESCALE_API int rescale_float_to_int16(
    const float *input, unsigned short *output, float input_min, float input_max,
    float factor, size_t total_elements);
HTTOMOLIB_RESCALE_API int rescale_float_to_int32(
    const float *input, unsigned int *output, float input_min, float input_max,
    float factor, size_t total_elements);
#endif
