"""
conftest.py — Regression test suite package marker.

Custom CLI options (e.g. --save) are registered in the root tests/conftest.py
because pytest_addoption must be called before argument parsing, which happens
before sub-directory conftest files are loaded.
"""
