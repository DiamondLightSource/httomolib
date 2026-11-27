/* Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0 */
#ifndef HTTOMOLIB_DATA_CHECK_H
#define HTTOMOLIB_DATA_CHECK_H
#include <stddef.h>
#ifdef _WIN32
#define HTTOMOLIB_CHECK_API __declspec(dllexport)
#else
#define HTTOMOLIB_CHECK_API
#endif
HTTOMOLIB_CHECK_API int count_zeros_16bit_data(
    const unsigned short *input, size_t *output, size_t total_elements);
HTTOMOLIB_CHECK_API int count_zeros_32bit_float_data(
    const float *input, size_t *output, size_t total_elements);
HTTOMOLIB_CHECK_API int check_nans_infs_32bit_float_data(
    float *input, unsigned char *present, size_t total_elements);
#endif
