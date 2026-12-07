import numpy as np
import pytest

from httomolib.misc.blend import seam_blend_stitched_data


def test_seam_blend_stitched_data(data_stitched):

    result = seam_blend_stitched_data(
        data_stitched, overlap=20, seam_index=151, shift_seam_index=None
    )

    assert result.flags.c_contiguous
    assert result.dtype == np.uint16
    assert result.shape == (300, 4, 280)
    np.testing.assert_array_almost_equal(int(np.mean(result)), 11520)


def test_seam_blend_stitched_data_shift(data_stitched):

    result = seam_blend_stitched_data(
        data_stitched, overlap=20, seam_index=151, shift_seam_index=10
    )

    assert result.flags.c_contiguous
    assert result.dtype == np.uint16
    assert result.shape == (300, 4, 280)
    np.testing.assert_array_almost_equal(int(np.mean(result)), 11506)


@pytest.mark.parametrize("overlap", [-1, 4, 100, 1.5, True])
def test_overlap_must_fit_both_sides(overlap):
    data = np.zeros((2, 3, 7), dtype=np.float32)
    with pytest.raises(ValueError):
        seam_blend_stitched_data(data, overlap=overlap, seam_index=3)
