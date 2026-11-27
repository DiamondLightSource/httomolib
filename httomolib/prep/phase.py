#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2022 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 23 June 2023
# ---------------------------------------------------------------------------
"""Modules for phase retrieval and phase-contrast enhancement"""

import math
from numbers import Real
from typing import Literal, Optional, Union

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, next_fast_len

__all__ = ["paganin_filter"]


def paganin_filter(
    data: np.ndarray,
    pixel_size: Union[float, int] = 1.28,
    distance: Union[float, int] = 1.0,
    energy: Union[float, int] = 53.0,
    ratio_delta_beta: Union[float, int] = 250,
    calculate_padding_value_method: Literal[
        "next_power_of_2", "next_fast_length", "use_pad_x_y"
    ] = "next_power_of_2",
    pad_x_y: Optional[list] = None,
) -> np.ndarray:
    """Retrieve single-material phase from corrected transmission projections.

    Parameters
    ----------
    data : numpy.ndarray
        Nonempty finite float32 or uint16 projection stack, in (views, rows,
        columns) order. Use dark/flat-corrected transmission values before -log.
        Inputs are unchanged.
    pixel_size : float or int
        Positive detector pixel size in microns, default 1.28.
    distance : float or int
        Nonnegative sample-to-detector distance in metres, default 1.
    energy : float or int
        Positive beam energy in keV, default 53.
    ratio_delta_beta : float or int
        Nonnegative delta/beta material ratio, default 250.
    calculate_padding_value_method : str
        'next_power_of_2' (default), 'next_fast_length', or 'use_pad_x_y'.
        Edges are padded before Fourier filtering and cropped afterwards.
    pad_x_y : list of int, optional
        Nonnegative per-side [horizontal, vertical] pixel padding. Required only
        for 'use_pad_x_y'. Padded detector dimensions must be at least two.

    Returns
    -------
    numpy.ndarray
        C-contiguous float32 phase-retrieved projections, including -log.

    Notes
    -----
    Pixel size is in microns, propagation distance in metres and energy in keV.
    The result includes the negative logarithm. No clipping is applied before
    -log; nonpositive filtered values can produce nonfinite output.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a NumPy array")
    if data.ndim != 3 or data.size == 0:
        raise ValueError("data must be a nonempty 3D projection stack")
    if data.dtype not in (np.dtype("float32"), np.dtype("uint16")):
        raise ValueError("data must have float32 or uint16 dtype")
    if not np.isfinite(data).all():
        raise ValueError("data must contain finite projection values")
    for name, value in (
        ("pixel_size", pixel_size),
        ("distance", distance),
        ("energy", energy),
        ("ratio_delta_beta", ratio_delta_beta),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real number")
        if not np.isfinite(value) or (
            value < 0 if name in ("distance", "ratio_delta_beta") else value <= 0
        ):
            raise ValueError(f"{name} has an invalid physical value")
    pixel_size, distance, energy, ratio_delta_beta = map(
        float, (pixel_size, distance, energy, ratio_delta_beta)
    )
    pad = _calculate_pad_size(data.shape, calculate_padding_value_method, pad_x_y)
    padded = np.pad(data, tuple(pad), mode="edge").astype(np.complex64)
    rows, columns = padded.shape[-2:]
    if min(rows, columns) < 2:
        raise ValueError("padded detector dimensions must be at least two")
    spectrum = fft2(padded, axes=(-2, -1), overwrite_x=True)
    coefficient = _calculate_alpha(energy, distance / 1e-6, ratio_delta_beta)
    row_coord = _reciprocal_coord(pixel_size, rows)
    col_coord = _reciprocal_coord(pixel_size, columns)
    phase_filter = fftshift(
        1.0 / (1.0 + coefficient * np.add.outer(row_coord**2, col_coord**2))
    )
    phase_filter /= phase_filter.max()
    spectrum *= phase_filter
    filtered = ifft2(spectrum, axes=(-2, -1), overwrite_x=True).real
    cropped = filtered[
        tuple(
            slice(before, before + size) for (before, _), size in zip(pad, data.shape)
        )
    ]
    return np.ascontiguousarray(-np.log(cropped), dtype=np.float32)


def _calculate_alpha(energy, distance_micron, ratio_delta_beta):
    return (
        _wavelength_micron(energy) * distance_micron / (4 * math.pi)
    ) * ratio_delta_beta


def _wavelength_micron(energy):
    return 2 * math.pi * 6.58211928e-19 * (299792458e2 * 10000.0) / energy


def _reciprocal_coord(pixel_size, num_grid):
    n = num_grid - 1
    coord = np.arange(-n, num_grid, 2, dtype=np.float32)
    coord *= 2 * math.pi / (n * pixel_size)
    return coord


def _calculate_pad_size(shape, method, pad_x_y):
    if method not in ("next_power_of_2", "next_fast_length", "use_pad_x_y"):
        raise ValueError("Unexpected calculate_padding_value_method")
    if method != "use_pad_x_y" and pad_x_y is not None:
        raise ValueError("pad_x_y requires use_pad_x_y")
    if method == "use_pad_x_y":
        if (
            not isinstance(pad_x_y, list)
            or len(pad_x_y) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in pad_x_y
            )
        ):
            raise ValueError("pad_x_y must be a list of two nonnegative integers")
    result = [(0, 0)]
    for axis, size in enumerate(shape[1:], start=1):
        if method == "next_power_of_2":
            padded_size = 1 << size.bit_length()
        elif method == "next_fast_length":
            padded_size = next_fast_len(size)
        else:
            padded_size = size + 2 * pad_x_y[2 - axis]
        difference = padded_size - size
        result.append((difference // 2, difference - difference // 2))
    return result
