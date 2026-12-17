"""Shared test fixtures.

The instance owner is pinned on first attestation for the life of the
process (core.instance), so each test must start unpinned or an earlier
test's owner would refuse a later test's FRACTAL_USER_ID. Reset only
when the module is already imported, so suites that never touch the
instance identity do not pay its import cost.
"""
import sys

import pytest


@pytest.fixture(autouse=True)
def _reset_pinned_instance_owner():
    module = sys.modules.get("core.instance")
    if module is not None:
        module.reset_instance_user_id()
    yield
    module = sys.modules.get("core.instance")
    if module is not None:
        module.reset_instance_user_id()
