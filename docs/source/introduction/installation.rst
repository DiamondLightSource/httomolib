Installation
============

Python 3.12 or newer is required. A compatible prebuilt wheel can be installed::

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install httomolib

Building from source
--------------------

The C extension needs a C compiler with OpenMP support. NumPy, Cython >= 3 and
setuptools build requirements are declared in ``pyproject.toml``. On Linux use
GCC and its OpenMP runtime; macOS requires libomp; Windows uses MSVC OpenMP::

    git clone https://github.com/DiamondLightSource/httomolib.git
    cd httomolib
    python -m pip install -e '.[dev,validation]'

After editing C or Cython sources, rebuild by reinstalling the editable package.
No CUDA toolkit or NVIDIA GPU is required. ``data_reducer`` additionally supports
CuPy input when CuPy is installed, but all examples here execute on the CPU.

Check the installation
-----------------------

.. code-block:: python

    import numpy as np
    from httomolib import dark_flat_field_correction

    data = np.full((2, 3, 4), 12, dtype=np.float32)
    corrected = dark_flat_field_correction(
        data, np.full((3, 4), 22, np.float32), np.full((3, 4), 2, np.float32)
    )
    np.testing.assert_allclose(corrected, 0.5)

Set ``OMP_NUM_THREADS`` before Python starts to control C/OpenMP concurrency.
:doc:`../benchmarks/index` describes how threading affects timing measurements.
For documentation-only dependencies see :doc:`../scripts/README`.

For shared code-quality tools, installed-wheel tests and release checks, see
:doc:`development`.
