---
title: Brain Slice
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: mit
---

# Brain slice: a cortical column fitted to a real EEG

The Jansen-Rit neural-mass column, integrated live in the browser. The blue curve
is a measured eyes-closed EEG power spectrum (BCI Competition IV 2a, subject 1,
Pz). The orange curve is the model, computed from the sliders by an in-browser
RK4 integration and DFT.

Drag the external drive `p` and watch the modelled alpha rhythm move; at the
fitted value (p=200, canonical gains) the model peak sits on the measured one at
10.74 Hz.

The modelled peak is narrower than the measured one, and the real spectrum sits on
a 1/f floor the single column does not produce. That gap is what a one-organ first
slice of a virtual human honestly looks like.

Source and fitting code: https://github.com/0yuv/virtual-human
