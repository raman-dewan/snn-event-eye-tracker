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

## Part 3 — Real data and the reproduced ANN baseline (v0.1.0)

**Checking the data before trusting it.** We did not assume file formats: the loader was written from the challenge
code, and `scripts/inspect_data.py` verifies the facts on the real files — timestamps sorted from 0 µs, coordinates
inside 640×480, one label per 10 ms (labels ≈ duration × 100 within ±4 steps), blink fraction 0–46 % per
recording, event rates from 33 k to 2.6 M events/s (a 80× spread that any model must cope with).
Our voxel grid was also compared with the official `custom_to_voxel_grid_numpy` on 77 real 10 ms windows: maximum
difference 3.8e-6 (float rounding).

**Participant-level hold-out.** 13 subjects → 8 train, 2 validation (subjects 5, 6), 3 held-out (3, 8, 11),
chosen with a fixed seed. Validation picks the epoch; the held-out subjects are only scored afterwards.
Note the *official* test recordings come from the same subjects as the training recordings, so our hold-out is
stricter than the leaderboard — and our train set is smaller (29 of 40 recordings).

**Why error varies so much.** Per recording the baseline's mean error ranges from 5.7 px to 18.7 px, depending on the
person (eyelids, lighting, event rate, blinks). A mean over 3 held-out subjects is therefore a noisy estimate, which is
why we quote seeds, per-subject numbers and bootstrap intervals over recordings.

**Is the baseline "reproduced"?** The official CNN-GRU reports 7.91 px on the Kaggle test set. Ours gets 7.97 px on our
held-out subjects (seed 0) and 8.50 ± 0.47 over three seeds. That is the same ballpark, but it is *not* a like-for-like
reproduction: different subjects, less training data, and our own implementation. A true check needs the official
test score (see README).

### Interview questions
1. *Why did you compare your voxel grid with the official one?* A silent preprocessing difference would invalidate
   every later comparison with published numbers; matching real windows to float precision removes that doubt.
2. *Why is the mean error different on validation (11.5 px) and held-out (8.0 px) subjects?* Subjects differ a lot
   (blink rate, event rate, eye appearance); with so few subjects, split-to-split variation is large, so one number
   is not enough.
3. *What does `mean_px_all` vs `mean_px_open` mean?* Mean error over all frames vs only frames where the eye is
   open; the official training code averages all frames, and the Kaggle rule for blinks is not documented.

## Part 4 — The SNN trained and evaluated (v0.2.0)

**What we trained.** A 0.68 M-parameter conv LIF network (3 strided convs → LIF → dense LIF → leaky readout), 5 count
bins (2 ms) per 10 ms label step, 30-step sequences, membrane state carried through the sequence, Adam + gradient
clipping, 20 epochs (~17 min on a GTX 1650). The checkpoint with the best *validation* error is evaluated once on
the held-out subjects.

**Result (single seed 0).** Held-out mean error 8.73 px vs 7.97 px for the CNN-GRU; on the validation subjects 12.68 vs
11.50 px. So the SNN is about 0.7–1.2 px worse here. Published SNNs on 3ET+ reach ~3.7 px and top ANNs 1.1–2 px, so both
our models are far from the state of the art: ours are small, trained on 29 recordings without augmentation, with a
participant-level hold-out and 10 ms bins.

**Where it is worse.** Mostly on blinks (the SNN's error on blink frames is ~11 px vs ~8.5 px). The error on
moving-pupil frames is close to the ANN's.

**Why training is noisy.** Validation error jumps by 2–3 px between epochs, and training loss keeps dropping while
validation does not improve: with only 8 training subjects both models overfit to the people they see. Picking the
best epoch on validation is itself a mild selection effect — it is why final numbers use the *held-out* subjects.

### Interview questions
1. *Your SNN is worse than the ANN; is that surprising?* No. SNNs trade some accuracy for sparsity; the interesting
   quantity is accuracy lost per unit of compute saved (next milestone).
2. *Why report results on held-out subjects instead of the best validation score?* The best epoch is chosen using the
   validation score, so that score is optimistically biased.
3. *What limits both models here?* Few subjects (overfitting), no augmentation, and large between-subject variance.

## Part 5 — Efficiency, seeds and ablations (v0.3.0)

**Three seeds.** Retraining with different seeds moves the held-out error by ±0.3–0.5 px, comparable to the ANN–SNN gap
we want to measure. So the main comparison uses 3 seeds per architecture: ANN 8.50 ± 0.47 px, SNN 9.08 ± 0.31 px
(held-out, frame-pooled). Averaged over seeds per recording, the SNN is worse on **all 7 held-out recordings** (mean
difference 0.60 px, 95 % bootstrap interval over recordings [0.38, 0.82] px) — but the recordings come from only 3 subjects.

**Operations.** Per 10 ms prediction the CNN-GRU does 195 M multiply-accumulates. The SNN does ~1.7 M synaptic
operations (accumulates triggered by spikes; mean spike rate ≈ 7 % of neuron-steps) plus 170 k neuron updates —
about 100× fewer arithmetic operations and 20× fewer parameters.

**Energy (an estimate!).** Multiplying op counts by Horowitz's (ISSCC 2014, 45 nm) per-operation energies gives
~897 µJ vs ~2.3 µJ per prediction. This ignores memory traffic (usually dominant) and assumes hardware that skips
silent neurons, so treat it as an upper bound on the benefit, not a measurement.

**Latency.** On one CPU thread our dense PyTorch SNN takes ~4.5 ms/step vs ~8.1 ms for the ANN: it does not exploit
sparsity in software, so the speed-up is far smaller than the op-count ratio.

**Ablations.** Bin width (1–10 bins per step), sequence length (10/30/60) and width (0.5×/1×/2×) all land within about
0.1–1 px on validation, and mostly inside the three-seed spread of the base model; only the shortest sequence (10 steps)
and the narrowest network look worse. The recurrent variant gave no gain (9.26 px held-out).

### Interview questions
1. *Why is "100× fewer operations" not the same as "100× less energy" in practice?* Memory access dominates energy,
   a CPU/GPU running a dense simulation does not skip zeros, and spikes only pay off on event-driven hardware.
2. *How do you know your SNN-vs-ANN difference is real?* Three seeds each, paired comparison per recording with
   bootstrap interval — but with only 3 held-out subjects the interval understates the true uncertainty.
3. *What does a synaptic operation count?* One accumulate per spike per outgoing connection (first layer: per event).

## Part 6 — Wrap-up: how to talk about this project

- **One-sentence summary:** a 0.7 M-parameter spiking network tracks the pupil from event data with ~0.6 px more error than a 14 M-parameter
  CNN+GRU baseline (9.1 vs 8.5 px on held-out people) while doing ~100× fewer arithmetic operations — and both are well behind published
  state-of-the-art results.
- **What was done carefully:** participant-level split, preprocessing verified against the official code, seeds, bootstrap over recordings,
  exact synaptic-operation counting, the test-label guard, and an environment rebuilt from scratch.
- **What is honestly missing:** official leaderboard score, per-task labels, data augmentation, ANN-to-SNN conversion, NIR export, real neuromorphic hardware.

### Interview questions
1. *What would you do next to close the accuracy gap?* Augmentation (spatial shifts, event dropout), train on all 40 recordings, finer time bins with
   streaming evaluation, and architecture changes as in the published spiking trackers; then measure the cost again.
2. *What would convince you the energy saving is real?* Deployment on event-driven hardware (e.g. Speck/Loihi) with measured power, including memory.
3. *What are the biggest threats to validity here?* Only 3 held-out subjects, the epoch chosen on 4 validation recordings, and an energy model
   without memory traffic.
