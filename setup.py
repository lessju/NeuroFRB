from Cython.Build import cythonize
from setuptools import Extension, setup
import numpy as np

extensions = [
    Extension(
        "neurofrb.cython.snd_kernels",
        ["neurofrb/cython/snd_kernels.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"],
    ),
    Extension(
        "neurofrb.cython.matched_filters",
        ["neurofrb/cython/matched_filters.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"],
    ),
]

setup(ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}))
