"""Pytest configuration.

Present so that pytest inserts the repository root at the front of ``sys.path``
(rootdir conftest collection), which is what makes ``from src.xxx import ...`` work
in the test modules without an editable install or a PYTHONPATH dance.
"""
import os

# Reduce MKL/OpenMP thread conflicts in the conda env (numpy from PyPI uses
# OpenBLAS, but sklearn's compiled extensions still reference MKL internals).
os.environ.setdefault("OMP_NUM_THREADS", "1")
