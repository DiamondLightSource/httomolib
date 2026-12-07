.. _cpu_validation:

Validation
==========

Executable CPU notebooks combine plots, numerical acceptance checks, parameters,
software provenance and limitations. Examples use local or synthetic data and
run on the CPU. Documentation builds render the saved outputs; notebook
execution runs separately.

.. toctree::
   :maxdepth: 1

   preprocessing/index
   image_processing/index

Running the validation
----------------------

From a source checkout, install the CPU package and notebook dependencies::

    python -m pip install -e '.[validation]'
    OMP_NUM_THREADS=4 python -m pytest --nbmake --nbmake-timeout=600 --overwrite docs/source/validation

The synthetic notebooks need no data download. The bundled-data notebook reads
``tests/test_data/tomo_standard.npz`` from the checkout and prints its SHA-256.
Use a Python kernel from the same environment as the installed CPU extension.
The notebook finds the repository by walking upward from its working directory.

Commit refreshed notebooks after execution so figures, assertions and provenance
remain reviewable. Documentation CI renders these saved outputs without executing
the notebooks. Re-run before interpreting outputs after a source or parameter change.

Interpreting the results
------------------------

Each notebook states what its numerical checks establish. Synthetic calibration
uses a known detector model; the Paganin smoothing example does not simulate
Fresnel propagation. The bundled archive supports inspection and numerical checks,
but does not provide known specimen ground truth.
See :doc:`../benchmarks/index` for separate timing measurements.
