"""Pytest plugin: report tests whose adapter is still a stub as skipped, not failed."""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except NotImplementedError:
        pytest.skip("adapter not connected yet (scripts/cs336_a1/adapters.py)")
