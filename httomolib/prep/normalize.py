# Copyright 2026 Diamond Light Source Ltd. SPDX-License-Identifier: Apache-2.0
"""CPU dark/flat-field correction using the OpenMP C implementation."""

from typing import Optional, Union

import numpy as np

from httomolib.core.modules import dark_flat_field_correction_C
from httomolib.misc.utils import (
    __check_if_data_3D_array,
    __check_if_data_correct_type,
    __check_variable_type,
)

__all__ = ["dark_flat_field_correction"]


def dark_flat_field_correction(
    data: np.ndarray,
    flats: np.ndarray,
    darks: np.ndarray,
    flats_multiplier: Union[float, int] = 1.0,
    darks_multiplier: Union[float, int] = 1.0,
    upper_bound: Optional[Union[float, int]] = None,
    lower_bound: Optional[Union[float, int]] = None,
    clipping_warning: bool = False,
) -> np.ndarray:
    """Convert raw detector counts to transmission using flat and dark images.

    Parameters
    ----------
    data : numpy.ndarray
        Nonempty 3D (views, detector rows, detector columns) array, float32 or
        uint16. Strided and read-only inputs are supported; inputs are unchanged.
    flats, darks : numpy.ndarray
        Nonempty float32 or uint16 images (rows, columns), or frame stacks
        (frames, rows, columns). Detector dimensions must match data. Each stack
        is averaged over frames in float32 before applying its multiplier.
        Data, flats and darks may have different supported dtypes.
    flats_multiplier, darks_multiplier : float or int
        Multipliers of the mean calibration images, both default to 1.
    upper_bound, lower_bound : float or int, optional
        Clip the corrected values, upper bound first, then lower bound. None
        uses 1e12 and -1e12 respectively.
    clipping_warning : bool
        Print a warning for each bound met by at least 50% of output pixels.
        Equality counts towards the bound.

    Returns
    -------
    numpy.ndarray
        New C-contiguous float32 array with the input shape, calculated as
        (data - dark) / max(flat - dark, 1e-7), followed by clipping.
        NaNs propagate; no negative logarithm is applied.

    Notes
    -----
    The C loop uses OpenMP and releases the Python GIL. Calibration means and
    multipliers use NumPy. Control OpenMP threads with OMP_NUM_THREADS.
    """
    method = "dark_flat_field_correction"
    for name, array in (("data", data), ("flats", flats), ("darks", darks)):
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array")
        __check_if_data_correct_type(array, ["float32", "uint16"], method)
    __check_if_data_3D_array(data, method)
    for name, array in (("flats", flats), ("darks", darks)):
        if array.ndim not in (2, 3) or 0 in array.shape:
            raise ValueError(f"{name} must be a nonempty 2D image or 3D stack")
        if array.shape[-2:] != data.shape[1:]:
            raise ValueError(f"{name} detector shape must match data")
    for name, value in (
        ("flats_multiplier", flats_multiplier),
        ("darks_multiplier", darks_multiplier),
    ):
        __check_variable_type(value, [int, float], name, [], method)
    for name, value in (("upper_bound", upper_bound), ("lower_bound", lower_bound)):
        __check_variable_type(value, [int, float, type(None)], name, [], method)
    __check_variable_type(clipping_warning, [bool], "clipping_warning", [], method)

    # Always own the calibration images: scaling must not change caller data.
    flat_mean = (
        np.mean(flats, axis=0, dtype=np.float32)
        if flats.ndim == 3
        else flats.astype(np.float32, copy=True)
    )
    dark_mean = (
        np.mean(darks, axis=0, dtype=np.float32)
        if darks.ndim == 3
        else darks.astype(np.float32, copy=True)
    )
    flat_mean *= flats_multiplier
    dark_mean *= darks_multiplier
    upper = np.float32(1e12 if upper_bound is None else upper_bound)
    lower = np.float32(-1e12 if lower_bound is None else lower_bound)
    output = dark_flat_field_correction_C(
        np.require(data, requirements=["C", "A"]),
        np.require(flat_mean, requirements=["C", "A"]),
        np.require(dark_mean, requirements=["C", "A"]),
        upper,
        lower,
    )
    if clipping_warning:
        for name, count in (
            ("upper_bound", np.count_nonzero(output >= upper)),
            ("lower_bound", np.count_nonzero(output <= lower)),
        ):
            percentage = count / output.size * 100
            if percentage >= 50:
                print(
                    "Warning! The output data of 'dark_flat_field_correction' method contains "
                    f"\033[31m{int(percentage)}\033[0m percent of '{name}' clipped data."
                )
    return output
