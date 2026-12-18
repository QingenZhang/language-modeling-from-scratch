"""Connects this repository's modules to the CS336 Assignment 1 test suite.

A1's tests import every function they call from ``tests/adapters.py``. The runner,
``run_tests.py``, copies A1's tests into a temporary folder, renames A1's own adapters
to ``_a1_adapters.py`` and puts this file in their place. Any adapter not overridden
below falls through to A1's stub, which raises ``NotImplementedError``; the runner
reports those tests as skipped.

To connect a component, override its adapter here with a call into ``lm_scratch``.
Keep the signature from A1's ``tests/adapters.py``, for example::

    def run_rmsnorm(d_model, eps, weights, in_features):
        from lm_scratch.model.norm import RMSNorm

        norm = RMSNorm(d_model, eps=eps)
        norm.load_state_dict({"weight": weights})
        return norm(in_features)

See docs/cs336/assignments.md for which A1 problem matches which plan section.
"""

from . import _a1_adapters


def __getattr__(name):
    # Anything not defined in this file comes from A1's stubs.
    return getattr(_a1_adapters, name)
