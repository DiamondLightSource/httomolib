Data conventions and a first CPU workflow
=========================================

Start with :doc:`installation` for the environment, or :doc:`httomo` for managed
pipelines. Public methods are described in :doc:`../reference/methods`.

Array layout and units
----------------------

.. list-table:: Common conventions
   :header-rows: 1
   :widths: 25 40 35

   * - Quantity
     - Layout or units
     - Details
   * - Projection stack
     - ``(angles, detector rows, detector columns)``
     - NumPy arrays; check each method's accepted dtypes.
   * - Flats and darks
     - ``(rows, columns)`` or ``(frames, rows, columns)``
     - Each stack is averaged independently; detector dimensions must match.
   * - Paganin parameters
     - Microns, metres, keV and delta/beta
     - Supply transmission before the logarithm.
   * - Detector offsets and overlap
     - Detector pixels
     - Update associated geometry after cropping, reducing or stitching.
   * - Image export
     - Two-dimensional image or three-dimensional stack
     - ``axis`` selects stack slices; it is not a reconstruction geometry setting.

Processing order
----------------

#. Inspect data with :func:`~httomolib.misc.utils.data_checker`. It may correct
   writable contiguous input in place; use a copy to preserve it.
#. Convert raw detector counts to transmission with
   :func:`~httomolib.prep.normalize.dark_flat_field_correction`.
#. For absorption use ``-numpy.log(transmission)``. For single-material phase
   retrieval use :func:`~httomolib.prep.phase.paganin_filter`, which already
   includes the negative logarithm. Do not apply it twice.
#. Pass line integrals to a reconstruction package, then use segmentation,
   rescaling and image export where useful. HTTomolib itself has no reconstruction
   algorithm. XRF emission data must not undergo transmission normalisation/log.

.. code-block:: python

    import numpy as np
    from httomolib import dark_flat_field_correction, paganin_filter, rescale_to_int

    transmission = dark_flat_field_correction(raw, flats, darks, lower_bound=1e-6)
    line_integrals = -np.log(transmission)
    # Alternative route, before taking the logarithm:
    phase_retrieved = paganin_filter(
        transmission,
        pixel_size=1.28,
        distance=1.0,
        energy=53.0,
        ratio_delta_beta=250,
    )
    preview = rescale_to_int(line_integrals, bits=8)

``raw``, ``flats`` and ``darks`` above are your loaded arrays. For a fully
self-contained example, start with :doc:`../validation/preprocessing/synthetic_preprocessing`.
Clipping, the single-material assumption and missing acquisition metadata can
change scientific interpretation; the examples do not estimate these quantities.
