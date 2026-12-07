Generate CPU data and method figures
====================================

Generate reproducible method illustrations from small synthetic arrays.
The helper and generator are checked into this directory:

* :download:`methods_to_generate_images.py <methods_to_generate_images.py>`
* :download:`_validation_utils.py <_validation_utils.py>`

The generator creates a small deterministic attenuation fixture, synthetic flat
and dark frames, a noiseless detector model and a seeded Poisson illustration.
It exercises every public CPU method, saves eight labelled PNG illustrations and
a ``generation_manifest.json`` recording parameters and environment. This is not
a wave-propagation simulator or a substitute for experimental validation.

Requirements and execution
---------------------------

Install the library and example dependencies, then run from the repository root::

    python -m pip install -e '.[validation]'
    OMP_NUM_THREADS=4 python docs/source/scripts/methods_to_generate_images.py

The default output is ``docs/source/_static/figures/method_guides``. Supply
``--output /path/to/fresh-folder`` to keep a separate set of figures. Existing
files in the selected output directory may be overwritten. The generator uses
a noninteractive Matplotlib backend; it needs no display or GPU.

Synthetic-data conventions
---------------------------

Arrays use ``(views, rows, columns)``. The detector model is
``raw = dark + (flat - dark) * exp(-attenuation)``. Paired calibration frames
average to the known flat and dark images. Normalisation figures distinguish raw
counts from transmission; they do not share incompatible intensity units.
Phase-retrieval panels use shared limits on line-integral values. The saved
notebooks in :doc:`../validation/index` supply acceptance checks and limitations.
The separate bundled-data notebook reuses ``tests/test_data/tomo_standard.npz``.

Build the documentation
-----------------------

The documentation environment includes Sphinx, Sphinx Book Theme, Sphinx Design,
copy buttons, nbsphinx, bibliography support and Pandoc. It does not need a GPU::

    conda env create -f docs/source/doc-conda-requirements.yml
    conda activate httomolib-docs
    bash docs/sphinx-build.sh

This renders the saved outputs without executing notebook code. The build treats
warnings as failures and verifies that each public method has a guide and each
API entry links to it. The maintainer build instructions are in
``docs/sphinx_build_setup.rst``.
