/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#ifndef HTTOMOLIB_DARK_FLAT_FIELD_CORRECTION_H
#define HTTOMOLIB_DARK_FLAT_FIELD_CORRECTION_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define HTTOMOLIB_NORMALIZE_API __declspec(dllexport)
#else
#define HTTOMOLIB_NORMALIZE_API
#endif

/* Calibration arrays contain detector_pixels float32 means, with multipliers
 * already applied. Inputs and output are contiguous and must not overlap.
 * detector_pixels must be positive; total_elements is a multiple of it. */
HTTOMOLIB_NORMALIZE_API void dark_flat_field_correction_float32(
    const float *data, const float *flats, const float *darks, float *output,
    float upper_bound, float lower_bound, size_t detector_pixels,
    size_t total_elements);
HTTOMOLIB_NORMALIZE_API void dark_flat_field_correction_uint16(
    const uint16_t *data, const float *flats, const float *darks, float *output,
    float upper_bound, float lower_bound, size_t detector_pixels,
    size_t total_elements);

#endif
