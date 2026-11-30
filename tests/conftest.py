"""Shared fixtures."""

import pytest

from volkit.surface import SurfaceResult, fit_snapshot
from volkit.surface.demo import synthetic_snapshot


@pytest.fixture(scope="session")
def demo_result() -> SurfaceResult:
    """Pipeline output on the synthetic demo chain (seed 0), fitted once."""
    return fit_snapshot(synthetic_snapshot(seed=0))
