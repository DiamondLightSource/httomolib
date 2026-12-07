/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#include "data_check.h"
#include <math.h>

int check_nans_infs_32bit_float_data(float *input, unsigned char *present,
                                    size_t total_elements)
{
    int found = 0;
    #pragma omp parallel for schedule(static) reduction(|:found)
    for (size_t i = 0; i < total_elements; ++i) {
        if (!isfinite(input[i])) {
            input[i] = 0.0f;
            found = 1;
        }
    }
    present[0] = (unsigned char)found;
    return 0;
}

int count_zeros_16bit_data(const unsigned short *input, size_t *output,
                         size_t total_elements)
{
    size_t count = 0;
    #pragma omp parallel for schedule(static) reduction(+:count)
    for (size_t i = 0; i < total_elements; ++i) {
        if (input[i] == 0) ++count;
    }
    output[0] = count;
    return 0;
}

int count_zeros_32bit_float_data(const float *input, size_t *output,
                               size_t total_elements)
{
    size_t count = 0;
    #pragma omp parallel for schedule(static) reduction(+:count)
    for (size_t i = 0; i < total_elements; ++i) {
        if (input[i] == 0.0f) ++count;
    }
    output[0] = count;
    return 0;
}
