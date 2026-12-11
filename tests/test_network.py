"""Tests for the stage-2 network module: noise, floor, and mixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from network import equal_power_mixture, ou_noise, pink_noise  # noqa: E402
from scipy.signal import welch  # noqa: E402


def test_ou_noise_reaches_requested_standard_deviation():
    rng = np.random.default_rng(7)
    x = ou_noise(250_000, 250.0, 3.0, 0.1, rng)
    assert abs(x.std() - 3.0) < 0.15


def test_pink_noise_level_matches_request():
    rng = np.random.default_rng(11)
    level = 5.0
    x = pink_noise(120_000, 250.0, level, rng)
    f, p = welch(x, fs=250.0, nperseg=4096)
    band = (f >= 3.0) & (f <= 6.0)
    assert 0.5 * level < np.median(p[band]) < 1.5 * level


def test_equal_power_mixture_broadens_with_density():
    # Four narrow generators make a bimodal spectrum that measures narrow per
    # lobe; a dense mixture across the same band fills a broad hump.
    rows = equal_power_mixture([(4, 9.8, 11.6), (32, 9.5, 11.5)])
    assert rows[1]["bw_hz"] > 1.5
    assert rows[0]["bw_hz"] < 0.5
    assert 8.0 <= rows[1]["peak_hz"] <= 13.0
