"""Installed distribution resources and public entry points."""

from importlib.machinery import EXTENSION_SUFFIXES
from importlib.resources import files

import httomolib
from httomolib.core import modules


def test_c_extension_is_available():
    assert any(modules.__file__.endswith(suffix) for suffix in EXTENSION_SUFFIXES)
    assert callable(modules.dark_flat_field_correction_C)
    assert callable(modules.rescale_to_int_32bit_C)


def test_watermark_font_is_packaged():
    font = files("httomolib").joinpath("misc", "DejaVuSans.ttf")
    assert font.is_file()
    assert font.read_bytes()[:4] == b"\x00\x01\x00\x00"


def test_public_processing_exports_are_available():
    for name in (
        "dark_flat_field_correction",
        "paganin_filter",
        "data_reducer",
        "binary_thresholding",
        "rescale_to_int",
        "data_checker",
        "save_to_images",
    ):
        assert callable(getattr(httomolib, name))
