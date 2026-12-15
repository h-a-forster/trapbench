import pytest

from trapbench import sandbox


@pytest.fixture(scope="session", autouse=True)
def pinned_sandbox():
    """Build the pinned sandbox environment once (uv sync --frozen) and install its guard."""
    return sandbox.ensure()
