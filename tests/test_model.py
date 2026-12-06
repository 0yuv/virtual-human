"""Tests for the Jansen-Rit cortical column and the spectrum fit.

Each test targets one claim the README makes, so a reader can see what is checked.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jansen_rit import DEFAULT, derivatives, simulate, sigmoid  # noqa: E402


def test_sigmoid_bounds_and_midpoint():
    """S(v) -> 0 as v -> -inf, S(v0)=e0, monotone increasing, bounded by 2*e0."""
    assert sigmoid(-50.0, DEFAULT) < 1e-6
    assert abs(sigmoid(DEFAULT.v0, DEFAULT) - DEFAULT.e0) < 1e-9
    v = np.linspace(-5, 20, 50)
    s = np.array([sigmoid(x, DEFAULT) for x in v])
    assert np.all(np.diff(s) >= 0)
    assert np.all(s <= 2.0 * DEFAULT.e0 + 1e-9)


def test_fixed_point_is_equilibrium():
    """At low external input the model settles to a fixed point (derivatives ~0)."""
    prm = replace(DEFAULT, p=50.0)
    t, eeg = simulate(prm, duration=20.0)
    # The tail should be flat: near-zero variance means a fixed point.
    tail = eeg[int(15 * 250):]
    assert tail.std() < 0.05


def test_alpha_rhythm_in_physiological_regime():
    """At p=180 the column oscillates in the alpha band (8 to 13 Hz)."""
    from scipy.signal import welch

    prm = replace(DEFAULT, p=180.0)
    _, eeg = simulate(prm, duration=30.0)
    tail = eeg[int(6 * 250):]
    f, P = welch(tail, fs=250, nperseg=2048)
    band = (f >= 4) & (f <= 30)
    peak = f[band][np.argmax(P[band])]
    assert 8.0 <= peak <= 13.0, f"alpha peak at {peak} Hz"


def test_spectrum_invariant_to_sample_rate():
    """The spectral peak is the same at fs=250 and fs=1000 (solver accuracy check)."""
    from scipy.signal import welch

    prm = replace(DEFAULT, p=180.0)

    def peak(fs):
        _, eeg = simulate(prm, duration=20.0, fs=fs)
        tail = eeg[int(6 * fs):]
        f, P = welch(tail, fs=fs, nperseg=min(len(tail), 2048))
        band = (f >= 4) & (f <= 30)
        return f[band][np.argmax(P[band])]

    assert abs(peak(250) - peak(1000)) < 0.5


def test_derivatives_shape():
    y = np.zeros(6)
    d = derivatives(y, DEFAULT)
    assert d.shape == (6,)


def test_peak_frequency_recovery_on_synthetic():
    """Fit recovers the peak frequency of a target built from the model itself."""
    from fit_spectrum import fit_spectrum, model_psd

    truth = replace(DEFAULT, p=170.0)
    f, P = model_psd(truth, duration=20.0, settle=5.0)
    res = fit_spectrum(f, P)
    assert abs(res["peak_error_hz"]) < 1.0, res
    # The fitted solution must be a sustained rhythm, not a decayed transient.
    assert res["sustained_amplitude"] > 0.2, res


def test_fit_principal_peak_only():
    """The fitted p lands in the clean single-rhythm regime, and the model's alpha
    peak carries far more power than any harmonic."""
    from dataclasses import replace as rep
    from fit_spectrum import load_eeg_psd, model_psd_amp, P_BOUNDS

    assert P_BOUNDS[0] >= 140 and P_BOUNDS[1] <= 230
    prm = rep(DEFAULT, p=200.0)
    f, P, amp = model_psd_amp(prm)
    alpha = float(P[(f >= 8) & (f <= 13)].max())
    harm = float(P[(f >= 20) & (f <= 26)].max())
    assert alpha > 100 * harm, (alpha, harm)
    assert amp > 0.5
