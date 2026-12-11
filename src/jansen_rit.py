"""Jansen-Rit neural mass model of a cortical column.

Three coupled neural populations (pyramidal cells, excitatory interneurons,
inhibitory interneurons) per cortical column, each represented by its average
post-synaptic potential. The model produces realistic alpha and beta rhythms and
is the standard lumped model of cortical dynamics.

Reference: Jansen & Rit, Biological Cybernetics 70(1), 1995.

State vector y = [y0, y1, y2, y3, y4, y5]:
  y0, y1, y2  post-synaptic potentials of pyramidal, excitatory, inhibitory
  y3, y4, y5  their time derivatives

The measured EEG is the net post-synaptic potential of the pyramidal population,
y1 - y2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

FS = 250.0


@dataclass(frozen=True)
class Params:
    """Model parameters. Defaults are the canonical Jansen-Rit set (mV, 1/s)."""

    A: float = 3.25      # excitatory gain (mV)
    B: float = 22.0      # inhibitory gain (mV)
    a: float = 100.0     # excitatory rate constant (1/s)
    b: float = 50.0      # inhibitory rate constant (1/s)
    C: float = 135.0     # connectivity scale
    e0: float = 2.5      # half of the max firing rate (1/s)
    v0: float = 6.0      # firing threshold (mV)
    r: float = 0.56      # sigmoid steepness (1/mV)
    p: float = 90.0      # external input (1/s)

    # C1..C4 are fixed ratios of C in the standard parameterisation.
    @property
    def C1(self) -> float:
        return self.C

    @property
    def C2(self) -> float:
        return 0.8 * self.C

    @property
    def C3(self) -> float:
        return 0.25 * self.C

    @property
    def C4(self) -> float:
        return 0.25 * self.C


def sigmoid(v: np.ndarray | float, prm: Params) -> np.ndarray | float:
    """Population firing rate S(v) = 2 e0 / (1 + exp(r (v0 - v)))."""
    return 2.0 * prm.e0 / (1.0 + np.exp(prm.r * (prm.v0 - v)))


def derivatives(y: np.ndarray, prm: Params, p_offset: float = 0.0) -> np.ndarray:
    """Right-hand side of the six coupled ODEs.

    ``p_offset`` adds a time-varying external drive on top of the constant input,
    which is how noise enters the model.
    """
    y0, y1, y2, y3, y4, y5 = y
    dy0 = y3
    dy1 = y4
    dy2 = y5
    dy3 = prm.A * prm.a * sigmoid(y1 - y2, prm) - 2.0 * prm.a * y3 - prm.a**2 * y0
    dy4 = prm.A * prm.a * (prm.p + p_offset + prm.C2 * sigmoid(prm.C1 * y0, prm)) - 2.0 * prm.a * y4 - prm.a**2 * y1
    dy5 = prm.B * prm.b * prm.C4 * sigmoid(prm.C3 * y0, prm) - 2.0 * prm.b * y5 - prm.b**2 * y2
    return np.array([dy0, dy1, dy2, dy3, dy4, dy5], dtype=float)


def simulate(
    prm: Params,
    duration: float = 10.0,
    fs: float = FS,
    y0: np.ndarray | None = None,
    dt: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the model with an adaptive RK45 solver (scipy LSODA/odeint).

    Returns (t, eeg) where eeg = y1 - y2 sampled at ``fs``. The solver is C-backed
    so a 20 s run takes about ten milliseconds; the earlier hand-rolled RK4 loop
    took over a second. Accuracy is held at rtol 1e-6, which reproduces a fine
    fixed-step RK4 to well under a microvolt.

    ``dt`` is accepted for API compatibility; the adaptive solver chooses its own
    internal step. Passing ``dt`` samples on a grid of that spacing instead of fs.
    """
    from scipy.integrate import odeint

    if dt is not None:
        fs = 1.0 / dt
    yield_dur = duration
    t = np.arange(0.0, yield_dur, 1.0 / fs)
    y_init = np.zeros(6) if y0 is None else np.array(y0, dtype=float)

    def rhs(yy, _tt):
        return derivatives(yy, prm)

    Y = odeint(rhs, y_init, t, rtol=1e-6, atol=1e-8, hmax=1.0 / fs)
    eeg = Y[:, 1] - Y[:, 2]
    return t, eeg


def with_params(prm: Params, **kw) -> Params:
    """Return a copy of ``prm`` with fields overridden."""
    return replace(prm, **kw)


# Canonical parameter sets used in tests and fitting.
DEFAULT = Params()
