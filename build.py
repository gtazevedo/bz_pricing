import os
import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup


def build(setup_kwargs):
    """Configura e compila todas as extensões Cython em `src/bz_pricing/core`."""
    extensions = []
    core_dir = os.path.join("src", "bz_pricing", "core")
    extra_compile_args = ["/O2", "/Oi", "/Ot"] if sys.platform.startswith("win") else ["-O3", "-fno-math-errno"]
    define_macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]

    if os.path.exists(core_dir):
        for file in sorted(os.listdir(core_dir)):
            if file.endswith(".pyx"):
                module_name = f"bz_pricing.core.{file[:-4]}"
                file_path = os.path.join(core_dir, file)
                extensions.append(
                    Extension(
                        module_name,
                        [file_path],
                        define_macros=define_macros,
                        extra_compile_args=extra_compile_args,
                    )
                )

    if extensions:
        setup_kwargs.update({
            "ext_modules": cythonize(
                extensions,
                compiler_directives={
                    "language_level": "3",
                    "boundscheck": False,
                    "wraparound": False,
                    "cdivision": True,
                    "initializedcheck": False,
                    "embedsignature": True,
                },
                include_path=["src"],
                build_dir=os.path.join("build", "cython"),
            ),
            "include_dirs": [np.get_include(), "src"],
        })


if __name__ == "__main__":
    kwargs = {}
    build(kwargs)
    kwargs["package_dir"] = {"": "src"}
    setup(**kwargs)
