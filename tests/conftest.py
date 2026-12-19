"""Suite-wide pytest configuration.

- ``tests/test_integration.py`` runs the profiler on the real host, so its outcome depends on the machine. It only
  means something on a provisioned OCI instance and is skipped unless ``TURBOINFERENCE_INTEGRATION=1``.
- Every other test must fake hardware: reaching the real ``run_cmd`` (nvidia-smi, free, df) fails the test.
"""

from __future__ import annotations

import importlib
import os

import pytest

INTEGRATION_ENV = "TURBOINFERENCE_INTEGRATION"
INTEGRATION_FILE = "test_integration.py"


def pytest_collection_modifyitems(config, items):
    if os.environ.get(INTEGRATION_ENV) == "1":
        return
    skip = pytest.mark.skip(
        reason=f"reads the real host's GPU/RAM/disk: set {INTEGRATION_ENV}=1 on a provisioned OCI instance"
    )
    for item in items:
        if item.path.name == INTEGRATION_FILE:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _unit_tests_never_probe_real_hardware(request, monkeypatch):
    if request.node.path.name == INTEGRATION_FILE:
        return

    def refuse(cmd):
        raise AssertionError(
            f"unit test ran the real command {cmd!r}; patch profiler.detect.run_cmd instead"
        )

    for module in ("profiler.detect", "profiler.benchmark"):
        try:
            importlib.import_module(module)
        except Exception:  # the test that needs the module reports its own import error
            continue
        monkeypatch.setattr(f"{module}.run_cmd", refuse)
