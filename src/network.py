"""Stage 2: spatial structure and stochasticity for the scalp spectrum.

Stage 1 and the population test showed that one deterministic Jansen-Rit column,
or a sum of them with spread parameters, cannot reproduce the scalp rhythm's
bandwidth (0.12-0.55 Hz modelled against 1.95 Hz measured). Stage 2 adds what a
deterministic single area has no term for:

  1. neural noise: an Ornstein-Uhlenbeck drive on each column, independent across
     areas (the cortex is stochastic, and the noise is not shared by every patch);
  2. spatial structure: a spread of intrinsic frequencies across the areas that
     sum under one electrode (inhibitory gain B spans 9.5-11 Hz peaks);
  3. the 1/f background: other sources and amplifier noise, added at the scalp
     level with the amplitude measured from the same recording, not tuned.

The comparison metric is the same half-power width used everywhere else, on the
raw spectrum (background included), against the measured Pz rhythm.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import odeint
from scipy.signal import detrend, lfilter, welch

from jansen_rit import DEFAULT, derivatives
from population import FS, NPERSEG, SETTLE, _hp_bandwidth, measured_psd

DUR = 40.0
N_AREAS = 8
B_RANGE = (16.0, 28.0)   # intrinsic-frequency spread: ~8-13 Hz alpha generators
P_FIT = 200.0
SEED = 20261211


def ou_noise(n: int, fs: float, sd: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    """Ornstein-Uhlenbeck process, unit variance before scaling by ``sd``.

    x[i] = a x[i-1] + b w[i], integrated with an IIR filter for speed.
    """
    theta = 1.0 / tau
    dt = 1.0 / fs
    a = 1.0 - theta * dt
    b = np.sqrt(2.0 * theta * dt)
    x = lfilter([b], [1.0, -a], rng.standard_normal(n))
    x = x / (x.std() + 1e-12)  # unit variance, then scale to `sd` (1/s)
    return sd * x


def simulate_with_drive(prm, drive: np.ndarray, fs: float = FS):
    """Integrate the column with the given external drive (one value per sample)."""
    duration = len(drive) / fs
    t = np.arange(0.0, duration, 1.0 / fs)
    n = len(t)

    def rhs(yy, tt):
        i = min(int(tt * fs), n - 1)
        return derivatives(yy, prm, float(drive[i]))

    Y = odeint(rhs, np.zeros(6), t, rtol=1e-6, atol=1e-8, hmax=1.0 / fs)
    return Y[:, 1] - Y[:, 2]


def area_psd(B: float, noise_sd: float, tau: float, seed: int):
    n = int(DUR * FS)
    rng = np.random.default_rng(seed)
    drive = ou_noise(n, FS, noise_sd, tau, rng)
    eeg = simulate_with_drive(replace(DEFAULT, p=P_FIT, B=B), drive)
    tail = detrend(eeg[int(SETTLE * FS):])
    return welch(tail, fs=FS, nperseg=min(len(tail), NPERSEG))


def pink_noise(n: int, fs: float, level: float, rng: np.random.Generator) -> np.ndarray:
    """1/f noise scaled so its median PSD over 3-6 Hz equals ``level``."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    f[0] = f[1]
    spec /= np.sqrt(f)  # amplitude ~ 1/sqrt(f) -> power ~ 1/f
    x = np.fft.irfft(spec, n)
    fw, p = welch(x, fs=fs, nperseg=min(n, NPERSEG))
    band = (fw >= 3.0) & (fw <= 6.0)
    scale = level / (np.median(p[band]) + 1e-30)
    return x * np.sqrt(scale)


def measured_background(fm: np.ndarray, Pm: np.ndarray) -> tuple[float, float]:
    """Background level and its ratio to the alpha peak, both from the recording.

    The ratio is unit-free, which is what matters: model and measurement do not
    share a scale, so the floor is applied at the same fraction of the model peak.
    """
    band = (fm >= 3.0) & (fm <= 6.0)
    bg = float(np.median(Pm[band]))
    alpha = (fm >= 8.0) & (fm <= 13.0)
    peak = float(np.max(Pm[alpha]))
    return bg, bg / (peak + 1e-30)


def area_sum_psd(noise_sd: float, tau: float, seed: int = SEED):
    """Summed PSD over the areas under one electrode, before any floor."""
    acc = None
    Bs = np.linspace(*B_RANGE, N_AREAS)
    for j, B in enumerate(Bs):
        f, P = area_psd(float(B), noise_sd, tau, seed + j)
        acc = P if acc is None else acc + P
    return f, acc / len(Bs)


def scalp_psd(noise_sd: float, tau: float, bg_ratio: float, seed: int = SEED):
    """Area sum plus a 1/f floor at ``bg_ratio`` of the model's own alpha peak."""
    n = int(DUR * FS)
    rng = np.random.default_rng(seed + 1000)
    f, psd = area_sum_psd(noise_sd, tau, seed)
    alpha = (f >= 8.0) & (f <= 13.0)
    peak = float(np.max(psd[alpha]))
    bg = pink_noise(n, FS, bg_ratio * peak, rng)
    _, Pb = welch(detrend(bg[int(SETTLE * FS):]), fs=FS,
                  nperseg=min(n - int(SETTLE * FS), NPERSEG))
    return f, psd + Pb


def equal_power_mixture(configs: list[tuple[int, float, float]],
                        gamma_hz: float = 0.061) -> list[dict]:
    """What a flat mixture of equal-power narrow generators measures.

    Each generator is a Lorentzian with the single-column half-width (0.061 Hz,
    i.e. 0.12 Hz at half power). Sources are spread across a centre-frequency
    range; the half-power width of the sum is the number that matters. This is
    the constructive question left after the noise grid: how much power sharing
    across frequencies is needed to reach the scalp's 1.95 Hz?
    """
    f = np.arange(6.0, 16.0, 0.005)
    rows = []
    for n, lo, hi in configs:
        centers = np.linspace(lo, hi, n)
        acc = np.zeros_like(f)
        for c in centers:
            acc += 1.0 / (1.0 + ((f - c) / gamma_hz) ** 2)
        bw, pk = _hp_bandwidth(f, acc)
        rows.append({"sources": n, "centers_hz": [float(lo), float(hi)],
                     "peak_hz": pk, "bw_hz": bw})
    return rows


def run(mat_path: str) -> dict:
    fm, Pm = measured_psd(mat_path)
    meas_bw, meas_peak = _hp_bandwidth(fm, Pm)
    bg, bg_ratio = measured_background(fm, Pm)

    rows = []
    grid = []
    for noise_sd in (0.0, 40.0, 80.0, 120.0, 160.0):
        f, P = area_sum_psd(noise_sd, 0.1)
        bw_n, pk_n = _hp_bandwidth(f, P)
        rows.append({"case": f"noise {noise_sd:.0f}/s, no floor",
                     "noise_sd": noise_sd, "peak_hz": pk_n, "bw_hz": bw_n})

        f, P = scalp_psd(noise_sd, 0.1, bg_ratio)
        bw, pk = _hp_bandwidth(f, P)
        grid.append({"noise_sd": noise_sd, "tau_s": 0.1,
                     "peak_hz": pk, "bw_hz": bw,
                     "peak_no_floor": pk_n, "bw_no_floor": bw_n})
        print(f"  ratio={bg_ratio:.3f} measured_peak={meas_peak:.2f}")
        print(f"  noise {noise_sd:5.0f}/s: no-floor bw={bw_n:.3f} peak={pk_n:5.2f}"
              f" | +floor bw={bw:.3f} peak={pk:5.2f}", flush=True)

    mixtures = equal_power_mixture([(4, 9.8, 11.6), (16, 9.5, 11.5), (32, 9.5, 11.5), (64, 9.0, 12.0)])

    best = min(grid, key=lambda r: abs(r["bw_hz"] - meas_bw))
    return {
        "measured": {"channel": "Pz", "peak_hz": meas_peak, "bw_hz": meas_bw},
        "background_level": bg,
        "background_ratio": bg_ratio,
        "model": rows,
        "grid": grid,
        "equal_power_mixtures": mixtures,
        "best": best,
        "resolution_hz": round(float(fm[1] - fm[0]), 4),
        "conclusion": ("Intrinsic-frequency spread plus independent neural noise "
                       "plus the measured 1/f floor is compared against the scalp "
                       "rhythm; the grid row closest to the measured width is the "
                       "stage-2 configuration."),
    }


if __name__ == "__main__":
    mat = str(Path.home() / "dev/portfolio/repos/eeg-motor-imagery/"
              "data/bciciv2a/A01T.mat")
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    rec = run(mat)
    (out / "network.json").write_text(json.dumps(rec, indent=2))
    mm = rec["measured"]
    print(f"measured  peak={mm['peak_hz']:.2f}  bw={mm['bw_hz']:.3f} Hz  "
          f"background={rec['background_level']:.2e}")
    for r in rec["model"]:
        print(f"{r['case']:34s} peak={r['peak_hz']:5.2f}  bw={r['bw_hz']:5.3f} Hz")
    b = rec["best"]
    print(f"best: noise={b['noise_sd']} tau={b['tau_s']} "
          f"peak={b['peak_hz']:.2f} bw={b['bw_hz']:.3f}")
