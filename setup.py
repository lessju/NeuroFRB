from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension(
        "neurofrb.cython.sdg_kernels",
        ["neurofrb/cython/sdg_kernels.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"],
    ),
    Extension(
        "neurofrb.cython.matched_filters",
        ["neurofrb/cython/matched_filters.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"],
    )
]

setup(
    name="SDG Cython Optimization",
    ext_modules=cythonize(extensions, compiler_directives={'language_level': "3"}),
)