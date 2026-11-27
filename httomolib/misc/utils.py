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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 17 November 2025
# ---------------------------------------------------------------------------
"""Various utilities for data inspection and correction"""

import numpy as np
from typing import Optional

from httomolib.core.modules import (
    count_zeros_16bit_data_C,
    count_zeros_32bit_float_data_C,
    check_nans_infs_32bit_float_data_C,
)

__all__ = [
    "data_checker",
]


def data_checker(
    data: np.ndarray,
    infsnans_correct: bool = True,
    zeros_warning: bool = False,
    data_to_method_name: Optional[str] = None,
    verbosity: bool = True,
) -> np.ndarray:
    """Function that performs checks on input data to ensure its validity, performs corrections and prints the warnings.
    Currently it checks for the presence of Infs and NaNs in the data and corrects them.

    Parameters
    ----------
    data : np.ndarray
        Numpy array either float32 or uint16 data type.
    infsnans_correct: bool
        Perform correction of NaNs and Infs if they are present in the data.
    zeros_warning: bool
        Count the number of zeros in the data and produce a warning if more half of the data are zeros.
    verbosity : bool
        Print the warnings.
    data_to_method_name : str, optional.
        Method's name the output of which is tested. This is tailored for printing purposes when the method runs in HTTomo.

    Returns
    -------
    np.ndarray
        Returns corrected NumPy data. Writable contiguous input can be corrected
        in place; strided, unaligned or read-only inputs may return a new array.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a NumPy array")
    __check_if_data_3D_array(data, "data_checker")
    if data.dtype not in ["uint16", "float32"]:
        raise ValueError(
            "The input data of `uint16` and `float32` data types is accepted only."
        )

    if infsnans_correct and data.dtype in ["float32"]:
        data = __naninfs_check(
            data, verbosity=verbosity, method_name=data_to_method_name
        )

    if zeros_warning:
        __zeros_check(
            data,
            verbosity=verbosity,
            percentage_threshold=50,
            method_name=data_to_method_name,
        )

    return data


def __naninfs_check(
    data: np.ndarray,
    verbosity: bool = True,
    method_name: Optional[str] = None,
) -> np.ndarray:
    """
    This function corrects for NaN's, +-Inf's in the input data, corrects it and then prints the warnings if verbosity is enabled.
    """
    # The C function corrects in place. Return the working copy if conversion
    # is needed for strided, unaligned or read-only inputs.
    data = np.require(data, requirements=["C", "A", "W"])
    if_nans_infs_present = check_nans_infs_32bit_float_data_C(data)
    if np.max(if_nans_infs_present) == 1:
        if verbosity:
            print(
                "Warning! Output data of the \033[31m{}\033[0m method contains Inf's or/and NaN's. Corrected to zeros.".format(
                    method_name
                )
            )
    return data


def __zeros_check(
    data: np.ndarray,
    verbosity: bool,
    percentage_threshold: float,
    method_name: Optional[str] = None,
) -> int:
    """
    This function finds all zeros present in the data. If the amount of zeros is larger than percentage_threshold it prints the warning.
    """
    nonzero_elements_total = 1
    for tot_elements_mult in data.shape:
        nonzero_elements_total *= tot_elements_mult

    if data.dtype == "uint16":
        zeros_counted = count_zeros_16bit_data_C(
            np.require(data, requirements=["C", "A"])
        )
    else:
        zeros_counted = count_zeros_32bit_float_data_C(
            np.require(data, requirements=["C", "A"])
        )

    zero_elements_total = int(zeros_counted[0])

    if (zero_elements_total / nonzero_elements_total) * 100 >= percentage_threshold:
        if verbosity:
            print(
                "Warning! Output data of the \033[31m{}\033[0m method contains more than {} percent of zeros.".format(
                    method_name, percentage_threshold
                )
            )
    return zero_elements_total


def __check_variable_type(
    variable,
    expected_datatype: list,
    variable_name: str,
    literals: list,
    methods_name: str,
):
    expected_datatype = list(expected_datatype)
    datatype_int_extended = [np.int8, np.int16, np.int32, np.int64]
    datatype_float_extended = [np.float16, np.float32, np.float64]
    if int in expected_datatype:
        expected_datatype.extend(datatype_int_extended)
    if float in expected_datatype:
        expected_datatype.extend(datatype_float_extended)

    if type(variable) not in expected_datatype:
        # compare variable types and raise error
        err_str = f"Variable '{variable_name}' of '{methods_name}' method given as '{variable}' (type '{type(variable)}') must have a type {expected_datatype}."
        raise ValueError(err_str)
    if literals and variable is not None:
        # check if variable should be a literal
        if variable not in literals:
            err_str = f"Variable '{variable_name}' of '{methods_name}' method given as '{variable}' must be provided as {literals}."
            raise ValueError(err_str)


def __check_if_data_3D_array(data, methods_name: str):
    if not hasattr(data, "ndim") or not hasattr(data, "shape"):
        raise TypeError(f"The input data for {methods_name} must be an array")
    if data.ndim == 3:
        if 0 in data.shape:
            err_str = f"The length of one of input data dimensions of method '{methods_name}' is equal to zero."
            raise ValueError(err_str)
    else:
        raise ValueError(
            f"The input data for method '{methods_name}' must be a 3D array."
        )


def __check_if_data_correct_type(data, accepted_type: list, methods_name: str):
    if not hasattr(data, "dtype"):
        raise TypeError(f"The input data for {methods_name} must be an array")
    if data.dtype not in accepted_type:
        err_str = f"The input data type of method '{methods_name}' must be of {accepted_type}."
        raise ValueError(err_str)


def __check_if_positive_nonzero(
    variable, variable_name: str, positive: bool, nonzero: bool, methods_name: str
):
    if positive and variable < 0:
        err_str = f"Variable '{variable_name}' of '{methods_name}' must be positive."
        raise ValueError(err_str)
    if nonzero and variable == 0:
        err_str = f"Variable '{variable_name}' of '{methods_name}' must be nonzero."
        raise ValueError(err_str)
