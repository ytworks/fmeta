"""Exercise Triton's runtime compiler without a CUDA device or model files."""

from triton.runtime.build import compile_module_from_src

MODULE = """
#include <Python.h>
static struct PyModuleDef probe = {
    PyModuleDef_HEAD_INIT, "fmeta_probe", NULL, -1, NULL
};
PyMODINIT_FUNC PyInit_fmeta_probe(void) { return PyModule_Create(&probe); }
"""

if __name__ == "__main__":
    module = compile_module_from_src(MODULE, "fmeta_probe")
    print(f"Triton compiled and imported {module.__name__}")
