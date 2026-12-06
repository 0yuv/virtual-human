"""Render the measured-vs-modelled spectrum overlay used in the README and Space.

Reads results/brain_slice_fit.json (written by fit_spectrum.py) for the fitted
parameters, then draws the real EEG spectrum and the model spectrum on the same
axes. Output: results/spectrum_overlay.png.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_spectrum import (  # noqa: E402
    BAND, detrend_1f, load_eeg_psd, model_psd, peak_freq,
)
from jansen_rit import DEFAULT, Params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    record = json.loads((RESULTS / "brain_slice_fit.json").read_text())
    rec = record["records"][1]  # Pz, the eyes-closed alpha channel
    meta = rec["eeg"]
    prm_json = rec["fit"]["params"]
    prm = replace(DEFAULT, p=prm_json["p"], A=prm_json["A"], B=prm_json["B"])

    mat = record["mat"]
    f, P, _ = load_eeg_psd(mat, run_index=meta["run_index"],
                           channel=meta["channel"])

    dur = 60.0
    fm, Pm = model_psd(prm, duration=dur)

    m = (f >= BAND[0]) & (f <= BAND[1])
    mm = (fm >= BAND[0]) & (fm <= BAND[1])

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    # Normalise each spectrum to its own band mean so the shapes overlay.
    t_norm = P[m] / P[m].mean()
    m_norm = Pm[mm] / Pm[mm].mean()
    ax.semilogy(f[m], t_norm, lw=1.6, label=f"EEG {meta['channel']} (measured)")
    ax.semilogy(fm[mm], m_norm, lw=1.6, label="Jansen-Rit column (fitted)")
    ax.axvspan(8, 13, color="grey", alpha=0.10)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (normalised)")
    ax.set_title(
        f"peak: measured {peak_freq(f, P):.2f} Hz, "
        f"model {peak_freq(fm, Pm):.2f} Hz")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = RESULTS / "spectrum_overlay.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
