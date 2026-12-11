# Virtual human

A computational model of human physiology, built one organ at a time and coupled
where the evidence allows. The first organ is the brain; this repository holds the
brain slice and the coupling scaffold the later organs plug into.

The ambition is a virtual human: an in silico model of the body that starts generic
and ends personal, each organ reproducing a measured signal within a stated
tolerance before it is coupled to the next. A whole-body simulation that predicts
an arbitrary individual does not exist and is not claimed. What is being built is a
chain of validated organ models joined by shared variables.

## Where it is now

Stage 1, the cortical column, is built and measured. A Jansen-Rit column is fit to
the eyes-closed EEG of BCI Competition IV 2a subject 1 and reproduces the 10.74 Hz
alpha peak within one FFT bin on all five posterior channels, held on a sustained
limit cycle (1.05 mV, no decay over 120 s). The modelled bandwidth is narrower than
the recording, which tells you the next model must be a population of columns with
distributed parameters rather than a better fit of this one.

## Population test: does heterogeneity explain the bandwidth?

Stage 1's stated limit is a bandwidth gap: one column is about **0.12 Hz** wide at
half power, the scalp recording **1.95 Hz**. The natural next hypothesis is that a
sum of columns with distributed parameters is broader than one. This repo tests it
(`src/population.py`, results in `results/population.json`), summing twelve columns
with parameters spread across a range, at the same spectral resolution as the
recording:

| Population | Peak | Half-power width |
|---|---|---|
| Single column (p=200) | 10.86 Hz | 0.122 Hz |
| Drive spread, p 150 to 300 | 11.05 Hz | 0.549 Hz |
| Gain spread, B 16 to 28 | 10.25 Hz | 0.183 Hz |
| Measured scalp (Pz) | 10.74 Hz | 1.95 Hz |

**The result is negative and it is the useful one.** Parameter heterogeneity widens
the sum from 0.12 to at most 0.55 Hz, still a factor of about four short of the
recording. A single deterministic column, even a population of them, cannot produce
the scalp bandwidth. What is missing is what one column has no term for: neural
noise, the mixing of functionally distinct areas under one electrode, and the 1/f
background. That is the specification for stage 2, and stage 2 is built below.

## Stage 2: noise, area spread, and the 1/f floor

`src/network.py` adds the three missing terms: eight areas with intrinsic
frequencies spread over 8-13 Hz (`B` 16 to 28), an independent Ornstein-Uhlenbeck
drive on each area (the cortex is stochastic, and the noise is not shared by every
patch), and a 1/f floor calibrated to the recording's own background-to-peak ratio
(0.116) so the floor is measured, not tuned. Same Welch parameters, same half-power
metric as everywhere else.

| Configuration | Peak | Half-power width |
|---|---|---|
| Area spread only | 10.62 Hz | 0.122 Hz |
| Spread + noise 40/s | 10.44 Hz | 0.427 Hz |
| Spread + noise 80/s | 6.23 Hz | 0.916 Hz (peak lost) |
| Spread + noise 120-160/s | 6.10-6.16 Hz | 0.79-0.92 Hz (peak lost) |
| Measured scalp (Pz) | 10.74 Hz | **1.95 Hz** |

Noise widens the rhythm but detunes it: at the largest drive that keeps the 10.7 Hz
peak (40/s) the width is 0.43 Hz, still 4.5x short; beyond that the rhythm collapses
into the low-frequency floor near 6.2 Hz. The 1/f floor at the measured ratio changes
nothing measurable at this level, because it sits well below the peak.

The constructive check says what would suffice. Summing the measured single-column
shape at near-equal power across a band:

| Equal-power generators | Band | Peak | Half-power width |
|---|---|---|---|
| 4 | 9.8-11.6 Hz | 11.0 Hz | 0.13 Hz (bimodal lobes) |
| 16 | 9.5-11.5 Hz | 10.43 Hz | **2.11 Hz** |
| 32 | 9.5-11.5 Hz | 10.47 Hz | 2.07 Hz |
| 64 | 9.0-12.0 Hz | 10.52 Hz | 3.05 Hz |

So the ingredient the model still lacks is **dense, roughly equal-power frequency
sharing across many areas**: sixteen or more generators across 2 Hz reproduce the
measured 1.95 Hz, while four widely spaced generators make a bimodal spectrum that
measures narrow per lobe, and a parameter draw where one area dominates never gets
there. That is the next model, stated with numbers: a network of 16+ areas oscillating
across 9.5-11.5 Hz with comparable amplitude (normalized resonance or phase
diffusion), not a wider parameter distribution.

## The program

1. **Brain slice** (this repo, built), including the population test above that
   rules out parameter heterogeneity as the source of the scalp bandwidth.
2. **Two organs** (next). Couple the Windkessel cardiovascular model through a
   shared blood pressure variable, which is the real architectural test of the
   coupling layer.
3. **Uncertainty.** Every parameter carries a distribution, every prediction an
   interval.
4. **Personal twin.** Last, only after the generic model is trustworthy, feed one
   person's own data into it.

Each stage is a separate, publishable artifact. None is described as done before it
is built.

A first organ for a virtual human: a cortical-column model fit to a real EEG
spectrum, with the measured and modelled spectra on the same axes.

The model is the Jansen-Rit column: three coupled neural populations (pyramidal,
excitatory, inhibitory) represented by their average post-synaptic potentials. It
is the standard lumped model of cortical dynamics. Fitted to the eyes-closed EEG of
one subject, it lands on the **10.74 Hz alpha peak to within a fraction of a
hertz**.

## Results

Target: BCI Competition IV 2a, subject 1, eyes-closed baseline run, 118 seconds at
250 Hz, five posterior electrodes. The measured alpha peak is at **10.74 Hz** on
the parietal channels.

![measured vs modelled spectrum](results/spectrum_overlay.png)

| Channel | Peak measured | Peak model | Error | BW model | BW measured |
|---|---|---|---|---|---|
| Cz | 10.50 Hz | 10.74 Hz | 0.24 Hz | 0.73 Hz | 1.95 Hz |
| Pz | 10.74 Hz | 10.74 Hz | 0.00 Hz | 0.73 Hz | 1.95 Hz |
| CPz | 10.50 Hz | 10.74 Hz | 0.24 Hz | 0.73 Hz | 1.71 Hz |
| P1 | 10.74 Hz | 10.74 Hz | 0.00 Hz | 0.73 Hz | 2.20 Hz |
| P2 | 10.74 Hz | 10.74 Hz | 0.00 Hz | 0.73 Hz | 1.71 Hz |

Every channel's peak frequency is within one FFT bin (0.25 Hz) of the measured
peak. The fitted drive is p=200 for all five channels, with the canonical
Jansen-Rit gains held fixed. That solution is a sustained limit cycle: its
amplitude is 1.05 mV and it does not decay over 120 seconds of simulation (at 20 s
of warm-up, then 100 s measured).

The bandwidth does not match: a single deterministic column produces a sharper
rhythm (0.73 Hz) than a scalp recording (1.71 to 2.20 Hz), which is broadened by
noise and by the heterogeneity of many columns under one electrode. That gap is
the stated limit of a one-column model. The figure also shows the measured curve
sitting on a 1/f floor the model does not have, and a small model harmonic at
about twice the alpha frequency, four orders of magnitude below the peak.

## Reproduce

```
pip install -r requirements.txt
make test                  # 6 checks, see below
make fit                   # fit the column to the EEG spectrum, write results/
make figures               # draw the measured-vs-modelled overlay
```

The EEG comes from the `eeg-motor-imagery` repository's BCI IV 2a download. The
fit reads `data/bciciv2a/A01T.mat` run 0 (eyes closed); no raw data is
redistributed here.

## What is checked

`make test` runs six checks, each tied to a claim above:

1. The sigmoid firing-rate function is monotone and bounded, and equals `e0` at the
   threshold `v0`.
2. At low external drive the column settles to a fixed point (flat signal).
3. At `p=180` the column oscillates in the alpha band (8 to 13 Hz).
4. The spectral peak is the same at 250 Hz and 1000 Hz sampling, so the integrator
   is not introducing an artefact.
5. The derivative function has the right shape.
6. The fit recovers the peak frequency of a synthetic target built from the model.

## The model

Three populations per column, six state variables, coupled differential equations
(Jansen & Rit, Biological Cybernetics 70(1), 1995):

```
dy0/dt = y3
dy1/dt = y4
dy2/dt = y5
dy3/dt = A a S(y1 - y2)              - 2 a y3 - a^2 y0
dy4/dt = A a (p + C2 S(C1 y0))       - 2 a y4 - a^2 y1
dy5/dt = B b C4 S(C3 y0)             - 2 b y5 - b^2 y2
S(v)   = 2 e0 / (1 + exp(r (v0 - v)))
```

The measured signal is `y1 - y2`, the net pyramidal post-synaptic potential. The
integrator is scipy's adaptive RK45 at rtol 1e-6; a 20 s run takes about ten
milliseconds.

## Fitting

Only a few parameters are identifiable from one resting recording, so only a few
are fitted: the external drive `p` (which sets the regime and frequency) and the
excitatory/inhibitory gains `A`, `B` (which set sharpness). Everything else stays
at its canonical value. The objective compares the log power spectrum with a
log-linear 1/f background removed, because real EEG carries 1/f from sources a
single column does not represent. The search is multi-start over `p` so it does not
stall in the slow-wave regime near `p=125`, where the rhythm is about 7 Hz.

## Related work

Jansen-Rit (1995) is the reference cortical-column model. The alpha rhythm and its
reactivity are long-established EEG phenomena. This work contributes a clean
implementation, a real-data fit with the peak-frequency check, and an explicit
statement of where one column stops matching a scalp recording.

## Scope

One model, one organ, one subject, one spectral check. It is a first slice of a
virtual human, not a brain and not a body. Later stages: couple the cardiovascular
model through blood pressure, add an uncertainty layer, then a personal twin.
