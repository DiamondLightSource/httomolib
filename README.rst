HTTomolib is a library of methods for tomography
-------------------------------------------------

**HTTomolib** is a collection of CPU-only image processing methods in Python for computed tomography.

Purpose of HTTomolib
====================

**HTTomolib** can be used as a stand-alone library, however, it has been specifically developed to
work together with the `HTTomo <https://diamondlightsource.github.io/httomo/>`_ package.
HTTomo is a user interface (UI) written in Python for fast big data processing using MPI protocols.
**HTTomolib** methods for processing using GPU are accessible in the dedicated
`HTTomolibGPU <https://github.com/DiamondLightSource/httomolibgpu>`_ repository.

Run with HTTomo
===============

All HTTomolib processing methods can be run within
`HTTomo <https://diamondlightsource.github.io/httomo/>`_, the framework for
high-throughput tomography processing. Define a pipeline and let HTTomo manage
data loading, memory-aware blocks, data movement, parallel execution and saving
results. See `Run with HTTomo <https://diamondlightsource.github.io/httomolib/introduction/httomo.html>`_
for an overview, or visit the `HTTomo main page <https://diamondlightsource.github.io/httomo/>`_
to get started.

Installation
============

HTTomolib is available on PyPI, so it can be installed into either a virtual environment or a
conda environment.

Virtual environment
~~~~~~~~~~~~~~~~~~~
.. code-block:: console

   $ python -m venv httomolib
   $ source httomolib/bin/activate
   $ pip install httomolib

Conda environment
~~~~~~~~~~~~~~~~~
.. code-block:: console

   $ conda create --name httomolib # create a fresh conda environment
   $ conda activate httomolib # activate the environment
   $ pip install httomolib

Setup the development environment:
==================================

.. code-block:: console

   $ git clone git@github.com:DiamondLightSource/httomolib.git # clone the repo
   $ conda create --name httomolib # create a fresh conda environment
   $ conda activate httomolib # activate the environment
   $ pip install -e . # development mode


Documentation and CPU examples
==============================

Explore the
`method guides <https://diamondlightsource.github.io/httomolib/reference/methods.html>`_,
`API <https://diamondlightsource.github.io/httomolib/reference/api.html>`_,
`validation notebooks <https://diamondlightsource.github.io/httomolib/validation/index.html>`_
and `CPU benchmarks <https://diamondlightsource.github.io/httomolib/benchmarks/index.html>`_.

The source checkout includes three executable validation notebooks, a benchmark
notebook and a deterministic CPU figure generator. Install their dependencies
with ``python -m pip install -e '.[validation]'``. See
``docs/source/validation/index.rst`` for execution commands and data provenance,
and ``docs/sphinx_build_setup.rst`` for the documentation build.
