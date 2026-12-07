Development and continuous integration
======================================

Continuous integration checks code quality, installed packages, documentation
and releases. Builds include the C/OpenMP extension and run without CUDA dependencies.

.. list-table:: Automated checks
   :header-rows: 1
   :widths: 30 70

   * - Workflow
     - What is checked
   * - Code quality
     - Shared pre-commit hooks: actionlint, YAML/TOML syntax, Ruff, Black,
       documentation examples, notebook formatting and repository hygiene.
   * - CPU tests and package validation
     - Python 3.12, 3.13 and 3.14: isolated source/wheel builds, strict metadata
       checks and full tests against the installed wheel outside the checkout.
       A separate CPython 3.12 manylinux job builds, repairs and tests a portable
       Linux wheel, including the OpenMP runtime dependency.
   * - CPU validation notebooks
     - Execute the three validation notebooks when source, relevant data or
       examples change; save a test report and executed notebooks as artifacts.
       Benchmarks stay opt-in rather than becoming timing gates.
   * - Documentation
     - Warning-as-error Sphinx build and downloadable HTML artifact on pull
       requests. A separate publishing job updates Pages only from main.
   * - PyPI release
     - On version tags: validate the source archive, build/test CPython
       3.12--3.14 manylinux x86_64 wheels from that archive, validate metadata,
       and then pass those artifacts to the protected PyPI publishing job.
       Manual dispatch builds artifacts without publishing them.

Local checks
------------

Install the development tools and the compiled CPU library::

    python -m pip install -e '.[dev,validation]'
    pre-commit install
    pre-commit run --all-files --show-diff-on-failure
    OMP_NUM_THREADS=2 python -m pytest

Formatter and linter versions are pinned in ``pyproject.toml`` and
``.pre-commit-config.yaml``. Saved documentation notebook
outputs are excluded from nbstripout, so validation figures remain published.
Formatting changes notebook code only. Review any automatic changes before
committing. New files need to be tracked for an all-files pre-commit run.

Testing distributions
----------------------

The runtime/test requirements are in ``tests/requirements.txt``; they deliberately
exclude CuPy. Build and inspect both distributions::

    python -m pip install build twine -r tests/requirements.txt
    python -m build
    python -m twine check --strict dist/*

CI installs the wheel and runs pytest from a temporary directory with importlib
mode, ensuring that source-tree imports cannot hide missing packaged resources.
Tests check the compiled extension, the watermark font and numerical behaviour.
The source archive includes the tests and their existing fixture data so the
portable-wheel builder can run the same suite. Generated Cython C at the package
root is excluded; Cython regenerates the extension from its declared sources.

Portable wheels use cibuildwheel 4.3.5, the manylinux_2_28 image and x86_64.
A local manylinux build requires Docker or Podman::

    python -m pip install cibuildwheel==4.3.5
    python -m cibuildwheel --platform linux --output-dir wheelhouse

Only Linux binary wheels are configured; other platforms can build the source
distribution with a compatible compiler and OpenMP runtime. These jobs do not
claim untested Windows/macOS wheel coverage.

Documentation and releases
---------------------------

See :doc:`../validation/index` for numerical examples and
:doc:`../scripts/README` for rendering saved results. PR documentation builds do
not publish. The publish job needs the repository's existing Pages permissions.
PyPI uses the existing ``pypi`` environment and trusted-publisher registration;
no long-lived upload secret is added to a workflow. Release publication is
restricted to version-tag pushes in the canonical repository.
