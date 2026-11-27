/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#include "dark_flat_field_correction.h"

/* Match the GPU's comparison order, including NaN propagation and clipping.
 * In particular a nonpositive denominator is floored, not made absolute. */
static inline float correct_pixel(float data, float flat, float dark,
                                  float upper_bound, float lower_bound)
{
    float denominator = flat - dark;
    if (denominator < 1.0e-7f) denominator = 1.0e-7f;
    float value = (data - dark) / denominator;
    if (value > upper_bound) value = upper_bound;
    if (value <= lower_bound) value = lower_bound;
    return value;
}

void dark_flat_field_correction_float32(
    const float *data, const float *flats, const float *darks, float *output,
    float upper_bound, float lower_bound, size_t detector_pixels,
    size_t total_elements)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        const size_t pixel = i % detector_pixels;
        output[i] = correct_pixel(data[i], flats[pixel], darks[pixel],
                                  upper_bound, lower_bound);
    }
}

void dark_flat_field_correction_uint16(
    const uint16_t *data, const float *flats, const float *darks, float *output,
    float upper_bound, float lower_bound, size_t detector_pixels,
    size_t total_elements)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        const size_t pixel = i % detector_pixels;
        output[i] = correct_pixel((float)data[i], flats[pixel], darks[pixel],
                                  upper_bound, lower_bound);
    }
}
