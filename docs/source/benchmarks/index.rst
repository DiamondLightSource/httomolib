Performance benchmarks
======================

Saved measurements record CPU/software provenance, source revision, shape,
OpenMP settings, warm-up and repetition counts. Scientific validation is separate.
Timings depend on the processor, thread count, array shape and data type.

.. toctree::
   :maxdepth: 1

   CPU preprocessing and rescaling <cpu_processing>

Running benchmarks
------------------

Prepare dependencies as in :doc:`../validation/index`, then execute serially on
an otherwise idle machine::

    OMP_NUM_THREADS=4 python -m pytest --nbmake --nbmake-timeout=600 --overwrite docs/source/benchmarks/cpu_processing.ipynb

Compare only runs with compatible data, parameters and environments. Timings
include output allocation and exclude fixture generation and plotting. OpenMP
thread count should be set before Python starts; more threads do not guarantee
faster execution on these small examples. Documentation CI renders saved results
and does not execute benchmarks.
