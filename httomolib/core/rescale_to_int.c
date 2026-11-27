/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#include "rescale_to_int.h"
#include <math.h>
#include <limits.h>

/* Keep ordinary float32 arithmetic compatible with the GPU kernel. Use double
 * only when the float32 factor or subtraction overflows. Always saturate before
 * conversion: float32(UINT32_MAX) is 2**32, outside the uint32 conversion range. */
static inline double scaled_value(float value, float input_min, float input_max,
                                  float factor, double output_max)
{
    if (!isfinite(value)) value = 0.0f;
    if (value < input_min) value = input_min;
    if (value > input_max) value = input_max;
    if (input_min == input_max) return 0.0;
    float rebased = value - input_min;
    double scaled;
    if (!isfinite(factor) || !isfinite(rebased)) {
        scaled = ((double)value - input_min) /
                 ((double)input_max - input_min) * output_max;
    } else {
        /* Separate float32 steps also avoid fused multiply/subtract rounding. */
        float product = rebased * factor;
        scaled = product;
    }
    if (scaled <= 0.0) return 0.0;
    if (scaled >= output_max) return output_max;
    return scaled;
}

int rescale_float_to_int8(const float *input, unsigned char *output,
                         float input_min, float input_max, float factor,
                         size_t total_elements)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        output[i] = (unsigned char)scaled_value(input[i], input_min, input_max,
                                               factor, UCHAR_MAX);
    }
    return 0;
}

int rescale_float_to_int16(const float *input, unsigned short *output,
                          float input_min, float input_max, float factor,
                          size_t total_elements)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        output[i] = (unsigned short)scaled_value(input[i], input_min, input_max,
                                                factor, USHRT_MAX);
    }
    return 0;
}

int rescale_float_to_int32(const float *input, unsigned int *output,
                          float input_min, float input_max, float factor,
                          size_t total_elements)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        output[i] = (unsigned int)scaled_value(input[i], input_min, input_max,
                                              factor, UINT_MAX);
    }
    return 0;
}
