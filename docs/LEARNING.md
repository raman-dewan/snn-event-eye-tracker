# Learning notes

Plain-language explanations of what was built and why, with interview-style questions. Updated after each milestone.

## Part 1 — Data pipeline, ANN baseline (code built and tested on synthetic data)

**Event cameras.** A normal camera records full frames at a fixed rate. An event camera (DVS) has independent
pixels that each fire an *event* `(t, x, y, polarity)` whenever their log-brightness changes by a threshold:
polarity +1 if it got brighter, -1 if darker. Nothing changes → no data. Output is sparse, has microsecond timing
and no motion blur — ideal for fast eye movements (saccades) and low power.

**3ET+ and the task.** Events from a DVXplorer Mini (640×480) are recorded while 13 people move their eyes. A human
labelled the pupil centre `(x, y)` every 10 ms (100 Hz), plus a blink flag. The challenge downsamples the sensor 8×
to 80×60 and asks for the pupil centre at each label time. The official metric is the mean Euclidean pixel error.

**Turning events into tensors.** Networks need regular arrays, so we cut time into 10 ms *label steps* and
accumulate the events of each step into a grid. Two versions:
- *Voxel grid* (official baseline): 3 time bins, signed polarity, events spread over neighbouring bins by linear
  interpolation → shape `(3, 60, 80)`.
- *Per-polarity counts* (for the SNN): `n_bins` bins per step × 2 polarity channels, each cell an event count.
  The bin width (10 ms / `n_bins`) is a tunable hyper-parameter and is one of our ablations.

**Why split by participant, not by frame.** Consecutive frames are almost identical, and a given person's eye
(shape, lighting, habits) is recognisable. If frames of the same person are in both training and test sets, the model
can look good by memorising people rather than learning to track pupils. We hold out *whole subjects*. (The official
Kaggle test recordings come from the *same* subjects as training recordings, so a participant-level hold-out is also
a stricter test than the leaderboard.)

**ANN baseline (CNN + GRU).** Three convolutions extract spatial features from each time step's grid, a GRU (a
recurrent unit with gates) carries information across time steps, and a linear layer outputs `(x, y)`.

**The synthetic dataset.** A dark disc moves (fixations, saccades, smooth pursuit, blinks) and emits events on its
edges. It is written in the exact same file layout as the real data, so the whole pipeline (loader → cache →
training → evaluation) is tested without the real dataset, and a tiny model can learn it. It says nothing about
real-world accuracy.

### Interview questions
1. *Why use an event camera for eye tracking?* High temporal resolution (µs), no motion blur and sparse output, so
   fast saccades are captured and compute/power can scale with activity rather than frame rate.
2. *Why is a participant-level split important?* Frames of one subject are highly correlated and person-specific;
   a frame-level split leaks identity and inflates scores.
3. *What is a voxel grid and why do we need one?* A fixed-size tensor built from events (here: time bins, signed
   polarity) so that standard CNNs can consume sparse, asynchronous data.

## Part 2 — The spiking network (code built and tested on synthetic data)

**Leaky integrate-and-fire (LIF) neuron.** Each neuron has a *membrane potential* `u`. Every time step: `u ← β·u +
input` (β<1 is the leak), and if `u` crosses a threshold the neuron emits a binary *spike* and `u` is reduced
("reset by subtraction"). Information is carried by *when* and *how often* neurons spike; between spikes nothing is
communicated, which is why SNNs can be cheap on neuromorphic hardware.

**Surrogate gradients.** A spike is a step function of `u`, whose derivative is zero almost everywhere — so
back-propagation gets no signal. In the backward pass we replace it by a smooth "surrogate" (here a fast sigmoid), so
gradients can flow through time (back-propagation through time, BPTT). The forward pass stays truly spiking.

**Stateful across time.** The membrane potentials are *not* reset between label steps in a sequence, so the network
integrates evidence over many 10 ms steps — essential because a still pupil produces few events.

**Readout.** The last layer is a non-spiking leaky integrator: coordinates must be real numbers, not spikes. The
output of a label step is the mean readout potential over its bins.

**Efficiency metrics.** An ANN does *multiply-accumulates* (MACs) for every connection, every step, regardless of
input. An SNN does a cheap *accumulate* only when a spike arrives — a *synaptic operation* (SOP). We count both
exactly (see `efficiency.py`) and also report spike rates. Energy figures are *estimates* from per-operation costs
published by Horowitz (ISSCC 2014) for 45 nm CMOS and say nothing about real neuromorphic chips.

### Interview questions
1. *Why can't you train an SNN with plain back-propagation?* Spiking is a non-differentiable threshold; surrogate
   gradients substitute a smooth derivative in the backward pass only.
2. *What is a synaptic operation and why is it not a fair apples-to-apples with a MAC?* An accumulate triggered by
   a spike; it is cheaper in hardware than a multiply-accumulate, but only on hardware that exploits sparsity, and
   the first layer's inputs (event counts) may not be binary.
3. *Why keep neuron state across label steps?* A pupil that stops moving emits few events; the state is the network's
   memory of where it is.
