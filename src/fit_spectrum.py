"""Fit the Jansen-Rit cortical-column model to a measured EEG power spectrum.

What is fitted, and why only one parameter: the column reproduces the alpha
rhythm over a wide range of external drive ``p`` with the canonical Jansen-Rit
gains. The peak frequency is controlled almost entirely by ``p``; letting the
gains float as well admits *damped* solutions whose decaying transient mimics a
peak in a short window but is gone by 60 seconds. Fitting ``p`` alone keeps the
model in the sustained limit-cycle regime, which is the regime a resting EEG is
actually in. The gains stay at their published values.

The objective removes a log-linear 1/f background before comparing, because real
EEG carries 1/f from sources one column does not represent, and rewards landing on
the measured peak frequency. A multi-start scan over ``p`` guarantees it does not
stall in the slow-wave regime near the saddle.

Absolute amplitude is not matched: it is set by the scalp transfer (skull, tissue,
electrode), which is not part of the cortical model.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import detrend, welch

from jansen_rit import DEFAULT, Params, simulate

FS = 250.0
BAND = (4.0, 30.0)
PEAK_BAND = (6.0, 16.0)

# A 20 s window with 5 s settle (15 s of sustained rhythm) is enough for a stable
# spectrum and keeps each evaluation fast.
SIM_DURATION = 20.0
SIM_SETTLE = 5.0

# The clean single-rhythm alpha regime is roughly p = 140 to 230. Above it the
# column develops period-doubled / slow-wave solutions that are not scalp alpha,
# so the fit is confined to this band and that restriction is stated in the README.
P_BOUNDS = (140.0, 230.0)

# Multi-start scan over the drive. The sustained alpha regime is roughly 140-320;
# these points bracket it so the search cannot stall in the slow-wave saddle.
P_STARTS = (110.0, 150.0, 170.0, 190.0, 220.0, 260.0, 300.0)

CH_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz",
            "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz",
            "P2", "POz"]


def model_psd_amp(prm: Params, duration: float = SIM_DURATION, fs: float = FS,
                  settle: float = SIM_SETTLE) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (freqs, psd, amplitude). Amplitude is the post-settle std, used to
    reject fixed-point (non-rhythmic) solutions."""
    _, eeg = simulate(prm, duration=duration, fs=fs)
    tail = detrend(eeg[int(settle * fs):])
    amp = float(tail.std())
    f, P = welch(tail, fs=fs, nperseg=min(len(tail), 1024))
    return f, P, amp


def model_psd(prm: Params, duration: float = SIM_DURATION, fs: float = FS,
              settle: float = SIM_SETTLE) -> tuple[np.ndarray, np.ndarray]:
    f, P, _ = model_psd_amp(prm, duration=duration, fs=fs, settle=settle)
    return f, P


def band_mask(f: np.ndarray) -> np.ndarray:
    return (f >= BAND[0]) & (f <= BAND[1])


def detrend_1f(f: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """Remove a log-linear 1/f background from a log power spectrum."""
    coef = np.polyfit(f, logp, 1)
    return logp - np.polyval(coef, f)


def peak_freq(f: np.ndarray, P: np.ndarray,
              lo: float = PEAK_BAND[0], hi: float = PEAK_BAND[1]) -> float:
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(P[m])])


def half_power_bw(f: np.ndarray, P: np.ndarray,
                  lo: float = PEAK_BAND[0], hi: float = PEAK_BAND[1]) -> float:
    """-3 dB bandwidth around the spectral peak."""
    m = (f >= lo) & (f <= hi)
    ff, pp = f[m], P[m]
    k = int(np.argmax(pp))
    half = pp[k] / 2.0
    left = np.where(pp[:k] <= half)[0]
    right = np.where(pp[k:] <= half)[0]
    fl = ff[left[-1]] if len(left) else ff[0]
    fr = ff[k + right[0]] if len(right) else ff[-1]
    return float(fr - fl)


def _shape_loss(p: float, tf: np.ndarray, tlog: np.ndarray, tpeak: float,
                min_amp: float) -> float:
    prm = replace(DEFAULT, p=float(p))
    try:
        f, P, amp = model_psd_amp(prm)
    except Exception:
        return 1e6
    if amp < min_amp:            # fixed point, not a rhythm
        return 1e6
    pm = np.interp(tf, f, P)
    mlog = detrend_1f(tf, np.log(pm + 1e-12))
    shape = float(np.mean((mlog - tlog) ** 2))
    pf = peak_freq(f, P)
    # Penalise a strong second harmonic: the clean alpha regime has a single
    # dominant peak; a period-doubled solution (a spurious ~2x peak) is not the
    # rhythm a scalp alpha is.
    alpha = float(P[(f >= 8) & (f <= 13)].max())
    harm = float(P[(f >= 20) & (f <= 26)].max())
    harm_ratio = harm / alpha if alpha > 0 else 0.0
    return shape + 2.0 * (pf - tpeak) ** 2 + 20.0 * max(0.0, harm_ratio - 0.02)


def fit_spectrum(
    target_f: np.ndarray,
    target_psd: np.ndarray,
    p_bounds: tuple[float, float] = P_BOUNDS,
) -> dict:
    """Fit the drive ``p`` so the model rhythm matches the target spectrum.

    Canonical gains are held fixed so the solution stays on a sustained limit
    cycle. Returns the fitted ``p``, the peak match, and the bandwidth (which the
    model does not match, and that is stated).
    """
    m = band_mask(target_f)
    tf = target_f[m]
    tp = target_psd[m]
    tlog = detrend_1f(tf, np.log(tp + 1e-12))
    tpeak = peak_freq(target_f, target_psd)

    # Amplitude floor: half the median sustained amplitude of the canonical
    # alpha regime, so a decayed transient is rejected but a real rhythm passes.
    _, _, ref_amp = model_psd_amp(replace(DEFAULT, p=180.0))
    min_amp = 0.5 * ref_amp

    # The objective is nearly flat across the sustained-alpha plateau (the peak
    # frequency barely moves with p from 150 to 200), so a dense grid scan is
    # more robust than a derivative-free optimiser that assumes a smooth bowl.
    grid = np.arange(p_bounds[0], p_bounds[1] + 1, 5.0)
    losses = np.array([_shape_loss(p, tf, tlog, tpeak, min_amp) for p in grid])
    k = int(np.argmin(losses))
    p = float(grid[k])
    # Refine to 1 Hz around the best grid point.
    lo, hi = max(p_bounds[0], p - 5), min(p_bounds[1], p + 5)
    fine = np.arange(lo, hi + 0.5, 1.0)
    if len(fine):
        fl = np.array([_shape_loss(q, tf, tlog, tpeak, min_amp) for q in fine])
        p = float(fine[int(np.argmin(fl))])

    prm = replace(DEFAULT, p=p)
    f, P, amp = model_psd_amp(prm)
    pm = np.interp(tf, f, P)
    mlog = detrend_1f(tf, np.log(pm + 1e-12))
    peak_fit = peak_freq(f, P)
    return {
        "params": {"p": p, "A": DEFAULT.A, "B": DEFAULT.B},
        "objective": float(np.min(losses)),
        "sustained_amplitude": amp,
        "peak_hz_fit": peak_fit,
        "peak_hz_target": tpeak,
        "peak_error_hz": abs(peak_fit - tpeak),
        "bandwidth_hz_fit": half_power_bw(f, P),
        "bandwidth_hz_target": half_power_bw(target_f, target_psd),
        "corr_detrended_log": float(np.corrcoef(mlog, tlog)[0, 1]),
        "n_grid": int(len(losses)),
    }


def load_eeg_psd(mat_path: str, run_index: int = 0, channel: str = "Pz",
                 n_channels_keep: int = 22) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load one baseline run from a BCI IV 2a .mat file and return its PSD."""
    import scipy.io as sio
    from scipy.signal import butter, sosfiltfilt

    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    run = mat["data"][run_index]
    X = run.X[:, :n_channels_keep]
    sos = butter(4, [1, 40], btype="bandpass", fs=FS, output="sos")
    Xf = sosfiltfilt(sos, X, axis=0)
    j = CH_NAMES.index(channel)
    f, P = welch(detrend(Xf[:, j]), fs=FS, nperseg=1024)
    meta = {
        "run_index": run_index,
        "channel": channel,
        "duration_s": round(float(Xf.shape[0] / FS), 1),
        "fs": FS,
    }
    return f, P, meta


def fit_all_channels(mat_path: str, run_index: int = 0,
                     channels: tuple[str, ...] = ("Cz", "Pz", "CPz", "P1", "P2")
                     ) -> list[dict]:
    """Fit several channels and return per-channel records."""
    records = []
    for ch in channels:
        f, P, meta = load_eeg_psd(mat_path, run_index=run_index, channel=ch)
        fit = fit_spectrum(f, P)
        records.append({"eeg": meta, "fit": fit})
    return records


if __name__ == "__main__":
    import sys

    mat = sys.argv[1] if len(sys.argv) > 1 else (
        str(Path.home() / "dev/portfolio/repos/eeg-motor-imagery/"
            "data/bciciv2a/A01T.mat"))
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)

    records = fit_all_channels(mat, run_index=0)
    (out / "brain_slice_fit.json").write_text(
        json.dumps({"mat": mat, "records": records}, indent=2))
    for r in records:
        ft = r["fit"]
        print(f"{r['eeg']['channel']:4s}  peak fit={ft['peak_hz_fit']:5.2f} "
              f"target={ft['peak_hz_target']:5.2f}  err={ft['peak_error_hz']:.2f} Hz  "
              f"p={ft['params']['p']:.0f}  amp={ft['sustained_amplitude']:.2f}  "
              f"bw={ft['bandwidth_hz_fit']:.2f}/{ft['bandwidth_hz_target']:.2f}")
