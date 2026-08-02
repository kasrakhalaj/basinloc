"""Pytest configuration.

Present so that pytest inserts the repository root at the front of ``sys.path``
(rootdir conftest collection), which is what makes ``from src.xxx import ...`` work
in the test modules without an editable install or a PYTHONPATH dance.
"""
