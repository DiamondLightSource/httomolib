"""Build the OpenMP C/Cython extension for all setuptools build commands."""

import platform

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

if platform.system() == "Windows":
    compile_args = ["/O2", "/openmp"]
    link_args = []
elif platform.system() == "Darwin":
    # Apple's compiler uses the separately installed libomp runtime.
    compile_args = ["-O2", "-Xpreprocessor", "-fopenmp"]
    link_args = ["-lomp"]
else:
    compile_args = ["-O2", "-Wall", "-fopenmp"]
    link_args = ["-fopenmp"]

extension = Extension(
    "httomolib.core.modules",
    sources=[
        "httomolib/core/rescale_to_int.c",
        "httomolib/core/dark_flat_field_correction.c",
        "httomolib/core/data_check.c",
        "httomolib/core/modules.pyx",
    ],
    include_dirs=[numpy.get_include(), "httomolib/core"],
    extra_compile_args=compile_args,
    extra_link_args=link_args,
)
setup(
    ext_modules=cythonize([extension], language_level=3, build_dir="build/cython"),
    zip_safe=False,
)
