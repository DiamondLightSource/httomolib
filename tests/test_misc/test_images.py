import pathlib

import numpy as np
import pytest
from httomolib.misc.images import save_to_images
from PIL import Image
import time


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32])
def test_save_to_images(host_data: np.ndarray, tmp_path: pathlib.Path, dtype: np.dtype):

    images = host_data[:, 50:60, :].astype(dtype)
    save_to_images(images, tmp_path / "save_to_images")

    folder = tmp_path / "save_to_images" / f"images{dtype(0).nbytes * 8}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))

    assert len(files) == 10
    for f in files:
        assert f.name[-3:] == "tif"
        assert Image.open(f).size == (host_data.shape[2], host_data.shape[0])


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.uint16, np.uint32, np.float32, np.float64]
)
def test_save_to_images_watermark(
    host_data: np.ndarray, tmp_path: pathlib.Path, dtype: np.dtype
):

    images = host_data[:, 50:53, :].astype(dtype)
    watermark_vals = (0.1, 0.343, 10)
    save_to_images(images, tmp_path / "save_to_images", watermark_vals=watermark_vals)

    folder = tmp_path / "save_to_images" / f"images{dtype(0).nbytes * 8}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))

    assert len(files) == 3
    for f in files:
        assert f.name[-3:] == "tif"
        assert Image.open(f).size == (host_data.shape[2], host_data.shape[0])


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.uint16, np.uint32, np.float32, np.float64]
)
def test_save_to_images_watermark_strings(
    host_data: np.ndarray, tmp_path: pathlib.Path, dtype: np.dtype
):

    images = host_data[:, 50:53, :].astype(dtype)
    watermark_vals = ("one", "two", "three")
    save_to_images(images, tmp_path / "save_to_images", watermark_vals=watermark_vals)

    folder = tmp_path / "save_to_images" / f"images{dtype(0).nbytes * 8}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))

    assert len(files) == 3
    for f in files:
        assert f.name[-3:] == "tif"
        assert Image.open(f).size == (host_data.shape[2], host_data.shape[0])


@pytest.mark.parametrize("dtype", [np.uint8])
@pytest.mark.parametrize("file_format", ["jpeg", "png"])
def test_save_to_images_jpeg_png_uint8(
    host_data: np.ndarray, tmp_path: pathlib.Path, file_format: str, dtype: np.dtype
):
    images = host_data[:, 50:53, :].astype(dtype)
    save_to_images(images, tmp_path / "save_to_images", file_format=file_format)

    folder = (
        tmp_path / "save_to_images" / f"images{dtype(0).nbytes * 8}bit_{file_format}"
    )
    assert folder.exists()
    files = list(folder.glob("*"))
    assert len(files) == 3
    for f in files:
        assert Image.open(f).size == (host_data.shape[2], host_data.shape[0])


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.float32, np.float64])
@pytest.mark.parametrize("file_format", ["jpeg", "png"])
def test_save_to_images_jpeg_png_other_bit_type_error(
    host_data: np.ndarray, tmp_path: pathlib.Path, file_format: str, dtype: np.dtype
):
    images = host_data[:, 50:53, :].astype(dtype)
    with pytest.raises(ValueError):
        save_to_images(images, tmp_path / "save_to_images", file_format=file_format)


def test_save_to_images_2D(host_data: np.ndarray, tmp_path: pathlib.Path):
    DTYPE = np.uint8
    bits = np.dtype(DTYPE).itemsize * 8
    save_to_images(
        np.squeeze(host_data[:, 1, :]).astype(DTYPE),
        tmp_path / "save_to_images",
        file_format="tif",
    )

    folder = tmp_path / "save_to_images" / f"images{bits}bit_tif"
    assert folder.exists()
    files = [f.name for f in folder.glob("*")]

    assert files == ["00001.tif"]


def test_save_to_images_tiff_float32(
    host_data: np.ndarray, host_flats: np.ndarray, tmp_path: pathlib.Path
):
    host_data_norm = np.float32(host_data / np.mean(host_flats, axis=0))

    bits = host_data_norm.dtype.itemsize * 8
    save_to_images(
        host_data_norm,
        tmp_path / "save_to_images",
        file_format="tif",
    )

    folder = tmp_path / "save_to_images" / f"images{bits}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))
    assert len(files) == 128


def test_save_to_images_uint16_from_float32(
    host_data: np.ndarray, host_flats: np.ndarray, tmp_path: pathlib.Path
):
    host_data_norm = np.float32(host_data / np.mean(host_flats, axis=0))

    save_to_images(
        host_data_norm,
        tmp_path / "save_to_images",
        file_format="tif",
        bit_depth=16,
    )

    folder = tmp_path / "save_to_images" / f"images{'16'}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))
    assert len(files) == 128


def test_save_to_images_uint8_from_float32(
    host_data: np.ndarray, host_flats: np.ndarray, tmp_path: pathlib.Path
):
    host_data_norm = np.float32(host_data / np.mean(host_flats, axis=0))

    save_to_images(
        host_data_norm,
        tmp_path / "save_to_images",
        file_format="tif",
        bit_depth=8,
    )

    folder = tmp_path / "save_to_images" / f"images{'8'}bit_tif"
    assert folder.exists()
    files = list(folder.glob("*"))
    assert len(files) == 128


def test_save_to_images_watermark_2D(host_data: np.ndarray, tmp_path: pathlib.Path):
    DTYPE = np.uint8
    bits = np.dtype(DTYPE).itemsize * 8
    watermark_vals = tuple(range(0, 1))

    save_to_images(
        np.squeeze(host_data[:, 1, :]).astype(DTYPE),
        tmp_path / "save_to_images",
        file_format="tif",
        watermark_vals=watermark_vals,
    )

    folder = tmp_path / "save_to_images" / f"images{bits}bit_tif"
    assert folder.exists()
    files = [f.name for f in folder.glob("*")]

    assert files == ["00001.tif"]


@pytest.mark.parametrize("offset", [0, 10, 35])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_save_to_images_offset_axis(
    host_data: np.ndarray, tmp_path: pathlib.Path, offset: int, axis: int
):
    DTYPE = np.uint8
    bits = np.dtype(DTYPE).itemsize * 8
    save_to_images(
        host_data[:10, :10, :10].astype(DTYPE),
        tmp_path / "save_to_images",
        offset=offset,
        file_format="tif",
        axis=axis,
    )

    folder = tmp_path / "save_to_images" / f"images{bits}bit_tif"
    assert folder.exists()
    # convert file names without extension to numbers and sort them
    files = sorted([int(f.name[:-4]) for f in folder.glob("*")])

    assert len(files) == 10
    assert files == list(range(offset, offset + len(files)))


@pytest.mark.perf
def test_save_to_images_performance(tmp_path: pathlib.Path):
    data = np.random.randint(low=0, high=255, size=(160, 1800, 160), dtype=np.uint8)

    start = time.perf_counter_ns()
    save_to_images(data, tmp_path / "save_to_images1", axis=1, asynchronous=False)
    end = time.perf_counter_ns()
    duration_ms_old = (end - start) * 1e-6

    start = time.perf_counter_ns()
    save_to_images(data, tmp_path / "save_to_images2", axis=1, asynchronous=True)
    end = time.perf_counter_ns()
    duration_ms = (end - start) * 1e-6

    assert duration_ms_old == duration_ms


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_async_images_are_saved_before_watermarks(tmp_path, axis):
    data = np.arange(2 * 30 * 40, dtype=np.uint16).reshape(2, 30, 40).astype(np.uint8)
    save_to_images(
        data,
        tmp_path,
        axis=axis,
        asynchronous=True,
        watermark_vals=tuple(f"view {i}" for i in range(data.shape[axis])),
    )
    files = list((tmp_path / "images8bit_tif").glob("*.tif"))
    assert len(files) == data.shape[axis]


def test_image_saving_does_not_replace_nonfinite_input_in_place(tmp_path):
    data = np.array([[np.nan, np.inf], [-np.inf, 1]], np.float32)
    original = data.copy()
    save_to_images(data, tmp_path)
    np.testing.assert_array_equal(data, original)
    with Image.open(tmp_path / "images32bit_tif" / "00001.tif") as image:
        np.testing.assert_array_equal(np.asarray(image), [[0, 0], [0, 1]])


def test_watermark_length_uses_the_selected_axis(tmp_path):
    data = np.ones((2, 3, 4), np.uint8)
    with pytest.raises(ValueError, match="watermark_vals"):
        save_to_images(data, tmp_path, axis=2, watermark_vals=("a", "b"))


def test_async_write_errors_propagate_without_waiting_forever(monkeypatch):
    import asyncio
    from httomolib.misc import images

    async def fail(*args):
        raise OSError("test write failure")

    monkeypatch.setattr(images, "_save_single_image", fail)

    async def check():
        queue = asyncio.Queue()
        queue.put_nowait((np.ones((2, 3)), 95, "TIFF", "unused"))
        with pytest.raises(OSError, match="test write failure"):
            await asyncio.wait_for(images._waiting_loop(queue), timeout=2)

    asyncio.run(check())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_single_image_offset_preserves_one_based_numbering(tmp_path, asynchronous):
    save_to_images(
        np.ones((8, 8), np.uint8), tmp_path, offset=7, asynchronous=asynchronous
    )
    assert (tmp_path / "images8bit_tif" / "00008.tif").is_file()


def test_watermarked_jpeg_keeps_requested_quality(tmp_path, monkeypatch):
    calls = []
    original = Image.Image.save

    def save(self, *args, **kwargs):
        calls.append(kwargs.get("quality"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)
    save_to_images(
        np.ones((32, 32), np.uint8),
        tmp_path,
        file_format="jpeg",
        jpeg_quality=98,
        watermark_vals=("label",),
    )
    assert calls == [98, 98]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize(
    "values",
    [
        [-np.finfo(np.float64).max, 0, np.finfo(np.float64).max],
        [0, 1e-300, 2e-300],
        [1, 1 + 1e-9, 1 + 2e-9],
        [-np.finfo(np.float32).max, 0, np.finfo(np.float32).max],
    ],
)
def test_image_rescaling_handles_finite_extreme_ranges(tmp_path, bits, values):
    data = np.array([values], np.float64)
    with np.errstate(all="raise"):
        save_to_images(data, tmp_path, bit_depth=bits)
    with Image.open(tmp_path / f"images{bits}bit_tif" / "00001.tif") as image:
        output = np.asarray(image)
    assert output[0, 0] == 0
    assert output[0, -1] == 2**bits - 1
    assert 0 < output[0, 1] < output[0, -1]


@pytest.mark.parametrize(
    "options", [{"offset": -1}, {"jpeg_quality": -1}, {"jpeg_quality": 101}]
)
def test_export_rejects_invalid_controls_before_creating_folders(tmp_path, options):
    with pytest.raises(ValueError):
        save_to_images(np.ones((2, 3), np.uint8), tmp_path, **options)
    assert not list(tmp_path.iterdir())


def test_export_accepts_custom_pathlike(tmp_path):
    class OutputDirectory:
        def __fspath__(self):
            return str(tmp_path)

    save_to_images(np.ones((2, 3), np.uint8), OutputDirectory())
    assert (tmp_path / "images8bit_tif" / "00001.tif").exists()
