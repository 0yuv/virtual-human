"""Tests for the column-population module.

Each test pins one claim the results make, so a reader can see what is checked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import population as pop  # noqa: E402


def test_baseline_column_oscillates():
    """The baseline column (p=200) has a real peak; the module never uses the
    canonical default p=90, which is a fixed point."""
    f, P = pop.column_psd()
    bw, pk = pop._hp_bandwidth(f, P)
    assert 9.0 <= pk <= 12.5, f"baseline peak {pk}"
    assert P.max() > 1e-3, "baseline column is a fixed point, not a rhythm"


def test_resolution_is_fine():
    """The Welch grid is fine enough that bandwidth is not bin-quantized."""
    f, _ = pop.column_psd()
    assert f[1] - f[0] < 0.1


def test_drive_spread_does_not_broaden_much():
    """Spreading the drive p leaves the spectrum nearly as sharp as one column,
    because the peak frequency barely moves with p in the sustained regime."""
    f0, P0 = pop.column_psd()
    bw0, _ = pop._hp_bandwidth(f0, P0)
    f1, P1, _ = pop.population_psd("p", 150.0, 300.0)
    bw1, _ = pop._hp_bandwidth(f1, P1)
    # Broadens a little, but stays far below the measured scalp width.
    assert bw1 < 1.0, f"p-spread bandwidth {bw1} unexpectedly large"


def test_drive_spread_broadens_more_than_gain():
    """Broadening the drive over the whole sustained regime widens the sum more
    than a gain spread does, because p 150-300 spans frequency bands while B moves
    the peak only within a narrow range."""
    fp, Pp, _ = pop.population_psd("p", 150.0, 300.0)
    bwp, _ = pop._hp_bandwidth(fp, Pp)
    fb, Pb, _ = pop.population_psd("B", 16.0, 28.0)
    bwb, _ = pop._hp_bandwidth(fb, Pb)
    assert bwp > bwb, f"p-spread {bwp} should exceed B-spread {bwb}"


def test_bandwidth_does_not_reach_scalp():
    """The honest result: even the widest heterogeneity tested stays far below the
    measured 1.95 Hz. If this ever fails, the finding has changed."""
    fb, Pb, _ = pop.population_psd("B", 16.0, 28.0)
    bwb, _ = pop._hp_bandwidth(fb, Pb)
    assert bwb < 1.0, (
        f"population bandwidth {bwb} Hz now approaches the scalp width; "
        "the negative result no longer holds")


def test_population_psd_has_no_nans():
    f, P, info = pop.population_psd("p", 150.0, 300.0, n=4)
    assert np.all(np.isfinite(P))
    assert np.all(P >= 0)
    assert info["n"] == 4
