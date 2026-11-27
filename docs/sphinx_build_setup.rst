Building the documentation
==========================

Create or update the documentation environment from the repository root::

    conda env create -f docs/source/doc-conda-requirements.yml
    conda activate httomolib-docs

For an existing environment::

    conda env update -f docs/source/doc-conda-requirements.yml --prune

The environment contains the documentation tools. Installing the library is not
required to render the documentation: optional scientific imports are mocked in
``conf.py``. Dependency ranges target Sphinx 9 and Sphinx Book Theme 1.4.
Notebook rendering uses nbsphinx and Pandoc. Notebook
execution is disabled during builds; install the validation extra and execute
notebooks separately to refresh their saved figures and numerical outputs.

Generate the API pages and build HTML::

    bash docs/sphinx-build.sh

Open ``docs/build/index.html`` in a browser. An optional first argument selects
a different output directory. The script stops on errors and treats Sphinx
warnings as failures. It updates generated API pages without deleting the
source or build directories. CI uses the same script.


Documentation structure
------------------------

Documentation covers installation, workflows, method guides, the API,
validation, benchmarks, references and figure generation. ``method_guides.json`` maps every public
method to its guide; the build checks coverage and adds API-to-guide links.

Refresh examples before building::

    python -m pip install -e '.[validation]'
    OMP_NUM_THREADS=4 python -m pytest --nbmake --nbmake-timeout=600 --overwrite docs/source/validation
    OMP_NUM_THREADS=4 python -m pytest --nbmake --nbmake-timeout=600 --overwrite docs/source/benchmarks
    python docs/source/scripts/methods_to_generate_images.py

The numerical environment must contain the compiled CPU extension. Documentation
CI uses mocked scientific imports and renders saved notebook outputs only.
