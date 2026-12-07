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
# Created By  : <scientificsoftware@diamond.ac.uk>
# Created Date: 27/October/2022
# ---------------------------------------------------------------------------
"""Module for loading/saving images"""

import asyncio
from io import BytesIO
import os
import pathlib
from typing import List, Optional, Union, Literal
import httomolib

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import aiofiles
import decimal

from httomolib.misc.utils import (
    __check_variable_type,
    __check_if_data_correct_type,
)

__all__ = [
    "save_to_images",
]


# number of asyncio workers to use to process saving images
# 40-ish seems to be the sweet spot, but it doesn't matter much
NUM_WORKERS = 40


def save_to_images(
    data: np.ndarray,
    out_dir: Union[str, os.PathLike],
    subfolder_name: str = "images",
    axis: int = 1,
    file_format: Literal["tif", "jpeg", "png"] = "tif",
    jpeg_quality: int = 95,
    offset: int = 0,
    watermark_vals: Optional[tuple] = None,
    asynchronous: bool = False,
    bit_depth: int = 32,
):
    """
    Saves data as 2D tif, png or jpeg images. The images will be saved using the same data type as the input data,
    i.e., data rescaling of the input data is not performed. If the data rescaling is needed,
    please rescale using the `rescale_to_int` function, also available in this library.

    Parameters
    ----------
    data : np.ndarray
        Required input NumPy ndarray.
    out_dir : str
        The main output directory for images.
    subfolder_name : str
        Subfolder name within the main output directory.
        Defaults to 'images'.
    axis : int
        Specify the axis to use to slice the data (if `data` is a 3D array).
    file_format : str
        Specify the file format to use, e.g. "png", "jpeg", or "tif".
        Defaults to "tif".
    jpeg_quality : int
        Specify the quality of the jpeg image.
    offset: int
        The offset to start file indexing from, e.g. if offset is 100, images will start at
        00100.tif. This is used when executed in parallel context and only partial data is
        passed in this run. A single 2D image retains one-based numbering,
        so its filename index is 1 + offset.
    watermark_vals: tuple, optional
        A tuple with the values that will be written in the image as watermarks. The tuple length must
        match data.shape[axis] for a stack, or contain one value for a 2D image.
    asynchronous: bool
        Perform write operations synchronously or asynchronously.
    bit_depth: int
        The function will rescale the data into 8 or 16 bit, assuming that the input is 32 bit
    """

    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a NumPy array")

    ### Data and parameters checks ###
    methods_name = "save_to_images"
    __check_if_data_correct_type(
        data,
        accepted_type=["float64", "float32", "uint8", "uint16", "uint32"],
        methods_name=methods_name,
    )
    if not isinstance(out_dir, (str, os.PathLike)):
        raise TypeError("out_dir must be a string or path-like object")
    __check_variable_type(subfolder_name, [str], "subfolder_name", [], methods_name)
    __check_variable_type(axis, [int], "axis", [], methods_name)
    __check_variable_type(
        file_format, [str], "file_format", ["tif", "jpeg", "png"], methods_name
    )
    __check_variable_type(jpeg_quality, [int], "jpeg_quality", [], methods_name)
    __check_variable_type(offset, [int], "offset", [], methods_name)
    __check_variable_type(
        watermark_vals,
        [tuple, type(None)],
        "watermark_vals",
        [],
        methods_name,
    )
    __check_variable_type(asynchronous, [bool], "asynchronous", [], methods_name)
    __check_variable_type(bit_depth, [int], "bit_depth", [8, 16, 32], methods_name)
    ###################################
    if data.ndim not in (2, 3) or data.size == 0:
        raise ValueError("data must be a nonempty 2D or 3D array")
    if offset < 0:
        raise ValueError("offset must be nonnegative")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    if watermark_vals is not None:
        expected = data.shape[axis] if data.ndim == 3 else 1
        if len(watermark_vals) != expected:
            raise ValueError("watermark_vals must match the number of saved images")
    # Saving images must not overwrite the caller's NaNs or infinities.
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if bit_depth != 32:
        data = _float32_to_uint16_8(data, bit_depth)

    bits_data_type = data.dtype.itemsize * 8

    if file_format != "tif" and bits_data_type in [16, 32, 64]:
        raise ValueError(
            "In order to save the images in jpeg or png format, the data needs to be rescaled to 8 bit first, please use the 'rescale_to_int' function"
        )

    fill_val = np.min(data)
    stroke_val = np.max(data)
    if data.dtype in ["uint8", "uint16", "uint32"]:
        fill_val = "black"
        stroke_val = "white"

    # create the output folder
    subfolder_name = f"{subfolder_name}{str(bits_data_type)}bit_{str(file_format)}"
    path_to_images_dir = pathlib.Path(out_dir) / subfolder_name
    path_to_images_dir.mkdir(parents=True, exist_ok=True)

    queue: Optional[asyncio.Queue] = None
    if asynchronous:
        # async task queue - we push our tasks for every 2D image here
        queue = asyncio.Queue()

    watermark_jobs = []

    if data.ndim == 3:
        slice_dim_size = np.shape(data)[axis]
        for idx in range(slice_dim_size):

            filename = f"{idx + offset:05d}.{file_format}"
            filepath_name = os.path.join(path_to_images_dir, f"{filename}")
            # note: data.take call is far more time consuming
            if axis == 0:
                d = data[idx, :, :]
            elif axis == 1:
                d = data[:, idx, :]
            else:
                d = data[:, :, idx]

            if asynchronous:
                # give the actual saving to the background task
                assert queue is not None
                queue.put_nowait(
                    (
                        d,
                        jpeg_quality,
                        "TIFF" if file_format == "tif" else file_format,
                        filepath_name,
                    )
                )
            else:
                Image.fromarray(d).save(filepath_name, quality=jpeg_quality)

            # after saving the image we check if the watermark needs to be added to that image
            if watermark_vals is not None:
                if isinstance(watermark_vals[idx], str):
                    formatted_string = watermark_vals[idx]
                else:
                    dec_points = __find_decimals(watermark_vals[idx])
                    string_to_format = "." + str(dec_points) + "f"
                    formatted_string = format(watermark_vals[idx], string_to_format)
                watermark_jobs.append(
                    (
                        filepath_name,
                        formatted_string,
                        fill_val,
                        stroke_val,
                        jpeg_quality,
                    )
                )

    else:
        filename = f"{1 + offset:05d}.{file_format}"
        filepath_name = os.path.join(path_to_images_dir, f"{filename}")

        if asynchronous:
            # give the actual saving to the background task
            assert queue is not None
            queue.put_nowait(
                (
                    data,
                    jpeg_quality,
                    "TIFF" if file_format == "tif" else file_format,
                    filepath_name,
                )
            )
        else:
            Image.fromarray(data).save(filepath_name, quality=jpeg_quality)

        # after saving the image we check if the watermark needs to be added to that image
        if watermark_vals is not None:
            if isinstance(watermark_vals[0], str):
                formatted_string = watermark_vals[0]
            else:
                dec_points = __find_decimals(watermark_vals[0])
                string_to_format = "." + str(dec_points) + "f"
                formatted_string = format(watermark_vals[0], string_to_format)
            watermark_jobs.append(
                (filepath_name, formatted_string, fill_val, stroke_val, jpeg_quality)
            )
    if asynchronous:
        # Start the event loop to save the images - and wait until it's done
        assert queue is not None
        asyncio.run(_waiting_loop(queue))
    # All files now exist, including those saved by the asynchronous workers.
    for job in watermark_jobs:
        _add_watermark(*job)


def _add_watermark(
    filepath_name: str,
    watermark_str: str,
    fill_val: Union[str, float],
    stroke_val: Union[str, float],
    jpeg_quality: int = 95,
    font_size_perc: int = 4,
    margin_perc: int = 3,
):
    """Adding two watermarks, bottom left and bottom right corners"""
    # Detach the image before overwriting its file (also safe on Windows).
    with Image.open(filepath_name) as source:
        image_format = source.format
        original_image = source.copy()
    draw = ImageDraw.Draw(original_image)
    image_width, image_height = original_image.size  # the image can be a non-square one
    font_size_relative = max(
        1, int(image_height / 100 * font_size_perc)
    )  # relative to height
    margin_relative_w = int(image_width / 100 * margin_perc)
    margin_relative_h = int(image_height / 100 * margin_perc)

    # as pillow doesn't provide fonts and the default one cannot be scaled,
    # we need to ship the font with httomolib ourselves
    path_to_font = os.path.dirname(httomolib.__file__)
    font = ImageFont.truetype(
        path_to_font + "/misc" + "/DejaVuSans.ttf", font_size_relative
    )
    text_height = font_size_relative
    text_width = draw.textlength(watermark_str, font)

    # Calculating positions
    position_left = (margin_relative_w, image_height - margin_relative_h - text_height)
    position_right = (
        image_width - margin_relative_w - text_width,
        image_height - margin_relative_h - text_height,
    )
    draw.text(
        position_left,
        watermark_str,
        fill=fill_val,
        stroke_fill=stroke_val,
        font=font,
    )
    draw.text(
        position_right,
        watermark_str,
        fill=stroke_val,
        stroke_fill=fill_val,
        font=font,
    )
    original_image.save(filepath_name, format=image_format, quality=jpeg_quality)
    original_image.close()


async def _save_single_image(data: np.ndarray, quality: float, format: str, path: str):
    # We need a binary buffer in order to use aiofiles to write - PIL does not have
    # async methods itself.
    # So we convert image into a bytes array synchronously first
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, quality=quality, format=format)

    # and then we write the buffer asynchronously to a file
    async with aiofiles.open(path, "wb") as file:
        await file.write(buffer.getbuffer())


async def _image_save_worker(queue):
    """Asynchronous worker task that waits on the given queue for tasks to save images"""
    while True:
        # Get a "work item" out of the queue - this is a suspend point for the task
        data, quality, format, path = await queue.get()

        await _save_single_image(data, quality, format, path)

        # Notify the queue that the "work item" has been processed.
        queue.task_done()


async def _waiting_loop(queue) -> None:
    """Async loop that assigns workers to process queue tasks and
    waits for them to finish"""

    # First, create  worker tasks to process the queue concurrently.
    tasks: List[asyncio.Task] = []
    for _ in range(NUM_WORKERS):
        task = asyncio.create_task(_image_save_worker(queue))
        tasks.append(task)

    completed = asyncio.create_task(queue.join())
    try:
        done, _ = await asyncio.wait(
            [completed, *tasks], return_when=asyncio.FIRST_COMPLETED
        )
        # A failed worker must propagate its exception instead of leaving join()
        # waiting forever on a queue with unprocessed work.
        for task in done:
            if task is not completed:
                task.result()
    finally:
        completed.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(completed, *tasks, return_exceptions=True)


def __find_decimals(value):
    return abs(decimal.Decimal(str(value)).as_tuple().exponent)


def _float32_to_uint16_8(data, bit_depth):
    original = np.asarray(data)
    with np.errstate(over="ignore", under="ignore"):
        data = np.asarray(original, dtype=np.float32)
    dmin = data.min()
    dmax = data.max()

    with np.errstate(over="ignore", invalid="ignore"):
        span = dmax - dmin
    if np.isfinite(span) and span > 0:
        scaled = (data - dmin) / span
    else:
        # Preserve real contrast if float32 conversion overflows or collapses
        # distinct float64 values. Normalise magnitude before subtracting so
        # even a [-float64_max, +float64_max] range stays finite.
        values = np.asarray(original, dtype=np.float64)
        low, high = float(values.min()), float(values.max())
        dtype = np.uint8 if bit_depth == 8 else np.uint16
        if low == high:
            return np.zeros(values.shape, dtype=dtype)
        magnitude = max(abs(low), abs(high))
        scaled = (values / magnitude - low / magnitude) / (
            high / magnitude - low / magnitude
        )
    maximum = 255 if bit_depth == 8 else 65535
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    return np.clip((scaled * maximum).round(), 0, maximum).astype(dtype)
