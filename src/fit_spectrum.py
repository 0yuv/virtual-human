"""Fit the Jansen-Rit cortical-column model to a measured EEG power spectrum.

What is fitted and why: the model has many parameters, but only a few spectral
features are robustly identifiable from a single resting recording: the dominant
rhythm's peak frequency, and whether a peak exists at all. Absolute amplitude is
set by the scalp transfer (skull, tissue, electrode), which is not part of the
cortical model, so the fit matches spectral shape, not power.

The objective removes a log-linear 1/f background before comparing, because real
EEG carries 1/f from many sources a single column does not represent. The fit
rewards two things: matching that residual layer and landing on the measured peak
frequency.

Robustness: the simplex search is run from a grid of starting points (multi-start)
and the best result is kept. A single start can stall in the slow-wave regime near
p=125, where the rhythm is 7 Hz rather than 10.7; multi-start escapes it.

Parameters fitted: external input ``p`` (regime and frequency), and the
excitatory/inhibitory gains ``A``, ``B`` (sharpness). The rest stay canonical, so
the fit cannot wander into unidentifiable territory.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.signal import detrend, welch

from jansen_rit import DEFAULT, Params, simulate

FS = 250.0
BAND = (4.0, 30.0)
PEAK_BAND = (6.0, 16.0)

# A 20 s window at fs is enough for a stable 1 Hz-resolution spectrum and keeps
# each evaluation to about a second.
SIM_DURATION = 20.0
SIM_SETTLE = 5.0

# Multi-start grid over the input drive. A, B start at their canonical values.
P_STARTS = (100.0, 140.0, 160.0, 180.0, 220.0, 260.0)

CH_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz",
            "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz",
            "P2", "POz"]


def model_psd(prm: Params, duration: float = SIM_DURATION, fs: float = FS,
              settle: float = SIM_SETTLE) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs, psd) of the simulated EEG over the analysis band."""
    _, eeg = simulate(prm, duration=duration, fs=fs)
    tail = detrend(eeg[int(settle * fs):])
    f, P = welch(tail, fs=fs, nperseg=min(len(tail), 1024))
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


def _loss_for(theta: np.ndarray, tf: np.ndarray, tlog: np.ndarray,
              tpeak: float) -> float:
    p, A, B = theta
    if not (40.0 <= p <= 420.0 and 2.0 <= A <= 6.0 and 10.0 <= B <= 40.0):
        return 1e6
    prm = replace(DEFAULT, p=float(p), A=float(A), B=float(B))
    try:
        f, P = model_psd(prm)
    except Exception:
        return 1e6
    pm = np.interp(tf, f, P)
    mlog = detrend_1f(tf, np.log(pm + 1e-12))
    shape = float(np.mean((mlog - tlog) ** 2))
    pf = peak_freq(f, P)
    return shape + 2.0 * (pf - tpeak) ** 2


def fit_spectrum(
    target_f: np.ndarray,
    target_psd: np.ndarray,
    x0: tuple[float, float, float] = (170.0, 3.25, 22.0),
    maxiter: int = 50,
    multistart: bool = True,
) -> dict:
    """Fit (p, A, B) so the model rhythm matches the target's 1/f-detrended shape."""
    m = band_mask(target_f)
    tf = target_f[m]
    tp = target_psd[m]
    tlog = detrend_1f(tf, np.log(tp + 1e-12))
    tpeak = peak_freq(target_f, target_psd)

    starts = [x0]
    if multistart:
        starts = [(p, 3.25, 22.0) for p in P_STARTS]

    best = None
    for s in starts:
        res = minimize(_loss_for, np.array(s), args=(tf, tlog, tpeak),
                       method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-3,
                                "fatol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res

    p, A, B = best.x
    prm = replace(DEFAULT, p=float(p), A=float(A), B=float(B))
    f, P = model_psd(prm)
    pm = np.interp(tf, f, P)
    mlog = detrend_1f(tf, np.log(pm + 1e-12))
    peak_fit = peak_freq(f, P)
    bw_fit = half_power_bw(f, P)
    bw_tgt = half_power_bw(target_f, target_psd)
    corr = float(np.corrcoef(mlog, tlog)[0, 1])
    return {
        "params": {"p": float(p), "A": float(A), "B": float(B)},
        "objective": float(best.fun),
        "peak_hz_fit": peak_fit,
        "peak_hz_target": tpeak,
        "peak_error_hz": abs(peak_fit - tpeak),
        "bandwidth_hz_fit": bw_fit,
        "bandwidth_hz_target": bw_tgt,
        "corr_detrended_log": corr,
        "n_starts": len(starts),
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
              f"bw fit={ft['bandwidth_hz_fit']:.2f} tgt={ft['bandwidth_hz_target']:.2f}")
