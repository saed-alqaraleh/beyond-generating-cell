# Execution environments

## Frozen numerical replay

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3. The pinned dependencies are in `requirements-replay.txt`. Run with assertions enabled (the default).

## Experiment execution

The statistical execution environment additionally used SciPy 1.17.0 and Numba 0.65.1. The C++ samplers require a C++17 compiler. Raw-data execution uses NumPy and SciPy; case plots use Matplotlib. The full enumeration and Toronto execution manifests record the original environment versions and input hashes. The replay environment is not a claim that the raw-data experiments used identical versions.
