---
title: Virtual Human
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: mit
---

# Virtual human · organ 1: the cortex

A virtual human is a model of the body built one organ at a time, each reproducing a
measured signal before it is coupled to the next. This demo is the first link: a
Jansen-Rit cortical column, integrated live in the browser with RK4, fit against a
real eyes-closed EEG.

Pick an electrode, drag the column drive, and watch the modelled alpha rhythm move.
At the fitted drive the model peak sits on the measured one at 10.74 Hz. The model
bandwidth stays narrower than the recording, because one deterministic column has no
1/f floor and no heterogeneity across the thousand columns under one electrode. That
gap is the specification for organ stage 2.

Code and fitting: https://github.com/0yuv/virtual-human
