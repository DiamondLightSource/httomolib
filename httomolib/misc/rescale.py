#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2023 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either ecpress or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 21 Aug 2025
# ---------------------------------------------------------------------------
"""Module for data rescaling."""

import numpy as np
from numbers import Real
from typing import Literal, Optional, Tuple

from httomolib.core.modules import (
    rescale_to_int_8bit_C,
    rescale_to_int_16bit_C,
    rescale_to_int_32bit_C,
)

from httomolib.misc.utils import (
    __check_variable_type,
    __check_if_data_3D_array,
    __check_if_data_correct_type,
)

__all__ = [
    "rescale_to_int",
]


def rescale_to_int(
    data: np.ndarray,
    perc_range_min: float = 0.0,
    perc_range_max: float = 100.0,
    bits: Literal[8, 16, 32] = 8,
    glob_stats: Optional[Tuple[float, float, float, int]] = None,
) -> np.ndarray:
    """
    Rescales the data given as float32 type and converts it into the range of an unsigned integer type
    with the given number of bits. See more information in
    https://diamondlightsource.github.io/httomolibgpu/reference/methods_list/rescale/rescale_to_int.html

    Parameters
    ----------
    data : np.ndarray
        Nonempty 3D float32 NumPy array. Strided and read-only arrays are
        supported. NaNs and infinities are treated as zero for statistics and
        scaling; the input is unchanged.
    perc_range_min: float, int
        The lower cutoff point in the input data, in percent of the data range (defaults to 0).
        The lower bound is computed as min + perc_range_min/100*(max-min).
        Both cutoffs must be finite and satisfy 0 <= minimum <= maximum <= 100.
    perc_range_max: float, int
        The upper cutoff point in the input data, in percent of the data range (defaults to 100).
        The upper bound is computed as min + perc_range_max/100*(max-min)
    bits: Literal[8, 16, 32]
        The number of bits in the output integer range (defaults to 8).
        Allowed values are:
        - 8 -> uint8
        - 16 -> uint16
        - 32 -> uint32
    glob_stats: tuple, optional
        Global statistics of the full dataset (beyond the data passed into this call).
        It's a tuple with (min, max, sum, num_items). If not given, the min/max is
        computed from the cleaned data. Supply four entries with finite numeric
        minimum and maximum, ordered minimum <= maximum. Bounds must be
        representable in float32.

    Returns
    -------
    np.ndarray
        New C-contiguous uint8, uint16 or uint32 array. Values are clipped to
        the requested intensity range, scaled, truncated and saturated safely
        to the integer range. Equal cutoffs produce zeros. The C/OpenMP loop
        releases the GIL. Ordinary scaling uses float32 arithmetic (uint32
        therefore has float32 quantisation); extreme ranges use a double
        intermediate to avoid overflow.
    """
    ### Data and parameters checks ###
    methods_name = "rescale_to_int"
    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a NumPy array")
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32"], methods_name=methods_name
    )
    __check_variable_type(
        perc_range_min, [float, int], "perc_range_min", [], methods_name
    )
    __check_variable_type(
        perc_range_max, [float, int], "perc_range_max", [], methods_name
    )
    __check_variable_type(bits, [int], "bits", [8, 16, 32], methods_name)
    __check_variable_type(
        glob_stats, [tuple, type(None)], "glob_stats", [], methods_name
    )
    if not (
        np.isfinite(perc_range_min)
        and np.isfinite(perc_range_max)
        and 0 <= perc_range_min <= perc_range_max <= 100
    ):
        raise ValueError("percent ranges must satisfy 0 <= minimum <= maximum <= 100")

    perc_range_min, perc_range_max = float(perc_range_min), float(perc_range_max)
    output_dtype = {8: np.uint8, 16: np.uint16, 32: np.uint32}[bits]
    output_max = np.iinfo(output_dtype).max
    if glob_stats is None:
        # Match the GPU policy, allocating a clean buffer only when necessary.
        stats_data = data
        if not np.isfinite(data).all():
            stats_data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        min_value, max_value = float(np.min(stats_data)), float(np.max(stats_data))
    else:
        if len(glob_stats) != 4 or any(
            isinstance(bound, (bool, np.bool_))
            or not isinstance(bound, Real)
            or not np.isfinite(bound)
            for bound in glob_stats[:2]
        ):
            raise ValueError(
                "glob_stats must contain four entries with finite numeric min/max bounds"
            )
        min_value, max_value = float(glob_stats[0]), float(glob_stats[1])
        if min_value > max_value:
            raise ValueError("glob_stats minimum must not exceed its maximum")
    if max(abs(min_value), abs(max_value)) > float(np.finfo(np.float32).max):
        raise ValueError("global bounds must be representable in float32")
    span = max_value - min_value
    input_min = np.float32(min_value + perc_range_min / 100 * span)
    input_max = np.float32(min_value + perc_range_max / 100 * span)
    width = float(input_max) - float(input_min)
    # A factor too large for float32 is handled by the C kernel's double path.
    with np.errstate(over="ignore"):
        factor = np.float32(output_max / width) if width else np.float32(1)
    binding = {
        8: rescale_to_int_8bit_C,
        16: rescale_to_int_16bit_C,
        32: rescale_to_int_32bit_C,
    }[bits]
    return binding(
        np.require(data, requirements=["C", "A"]), input_min, input_max, factor
    )
