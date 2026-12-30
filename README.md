# snn-event-eye-tracker

[![CI](https://github.com/raman-dewan/snn-event-eye-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-dewan/snn-event-eye-tracker/actions/workflows/ci.yml)

![demo](figures/demo.gif)

*Demo: events from a held-out recording (blue = negative, red = positive polarity, 30 ms per frame) with the
ground-truth pupil centre (green circle) and the SNN's prediction (black circle).*

A small **spiking neural network** (snnTorch, leaky integrate-and-fire neurons, surrogate-gradient training) that
tracks the pupil centre from event-camera data, compared honestly with a conventional **CNN+GRU baseline** on
accuracy *and* efficiency (parameters, operations, spike rates, CPU latency, an energy *estimate*).

**Research question:** how close can a small SNN get to an ANN baseline's pupil-tracking accuracy, and at what
computational cost?

## Short answer

On participant-disjoint held-out subjects (3 seeds each, 80x60 input, 10 ms labels):

| | CNN+GRU (ANN) | Spiking tracker (SNN) |
|---|---|---|
| Mean pixel error, held-out, all frames | **8.50 ± 0.47 px** | 9.08 ± 0.31 px |
| p10 accuracy (error < 10 px) | 0.672 ± 0.042 | 0.633 ± 0.020 |
| Parameters | 13.99 M | **0.68 M** (20x fewer) |
| Operations per prediction | 195 M MACs | **~1.7 M synaptic ops** + 170 k neuron updates (~100x fewer ops) |
| Mean spike rate | – | ~6-7.5 % of neuron-steps |
| Energy estimate per prediction* | ~897 uJ | ~2.3 uJ |
| CPU latency per 10 ms step (1 thread, dense PyTorch) | 8.1 ms | 4.4-4.7 ms |

\*ops x per-operation energy (Horowitz, ISSCC 2014, 45 nm); ignores memory traffic and assumes hardware that skips
silent neurons. It is an indicative upper bound on the benefit, not a measurement. (± = standard deviation over 3
training seeds; "~" ranges are seed-to-seed.)

* The SNN is **~0.6 px worse** (paired difference per recording, ANN minus SNN: -0.60 px, 95 % bootstrap CI [-0.82, -0.38];
  the ANN is better on 7/7 held-out recordings) while using ~20x fewer parameters and ~100x fewer arithmetic operations.
* The gap is only about 1-2 seed standard deviations and rests on **3 held-out subjects**, so treat it as suggestive.
* **Both models are far from the state of the art** (published 3ET+ results are 1-4 px, see below). They are small, trained
  on 29 recordings with no augmentation, and evaluated on unseen people.
* A small [C++ engine](cpp/README.md) runs the SNN without PyTorch and skips silent neurons. It is about **10x faster than PyTorch**
  on one CPU thread and gives the same predictions (0.77 vs 7.3 ms per 10 ms step on a 2.1 GHz Xeon, a slower computer than the one used for the
  table above; synthetic input with the event and spike rates of the real recordings).

## Dataset

**3ET+**, the dataset of the CVPR 2024/2025 event-based eye-tracking challenges: DVXplorer Mini events at 640x480 (downsampled 8x
to 80x60 by the challenge protocol), 13 subjects, 40 labelled training recordings (336 s, 173 M events) and 11 test recordings,
labels `(x, y, blink)` at 100 Hz. Hosted on Kaggle (competition `event-based-eye-tracking-cvpr-2025`); **not redistributed here** - join the
competition, accept its rules and run `python scripts/download_data.py` (prints the exact steps if you have no token).

**Split (never by frame).** Participant-level, fixed seed: 8 subjects train (29 recordings), 2 validation (5, 6; 4 recordings),
3 held-out (3, 8, 11; 7 recordings, `results/runs/*/config.yaml`). Validation chooses the epoch and the ablation winners;
held-out subjects are scored only afterwards. The official test recordings are from the *same* subjects as training, so this
hold-out is stricter than the leaderboard.

**Official test labels.** The released `test/` folders contain `label.txt` files whose 8740 lines match the 8740 rows of
`sample_submission.csv` and look like real coordinates. They were **not** used: the loader deliberately never reads labels of the
`test` split (unit-tested), nothing was tuned on them, and there is no official score in this repo. No Kaggle submission was made.

**Citations.**
- Wang, Z. et al. *Event-based eye tracking. AIS 2024 challenge survey.* CVPRW 2024.
- Chen, Q. et al. *Event-Based Eye Tracking. 2025 Event-based Vision Workshop* (challenge survey), CVPRW 2025, arXiv:2504.18249.
- Chen, Q., Wang, Z., Liu, S.-C., Gao, C. *3ET: Efficient Event-based Eye Tracking using a Change-Based ConvLSTM Network.* BioCAS 2023.

## Methods

* **Event tensors** (`events.py`): 10 ms label steps on a global grid from the recording's first event. *Voxel grid* for the ANN: 3 time
  bins, signed polarity, bilinear in time, same quirks as the official code (verified against the official function on 77 real windows,
  max diff 3.8e-6). *Counts* for the SNN: per-polarity counts, `n_bins` bins per step (bin width = 10 ms / `n_bins`, default 5 -> 2 ms).
* **ANN baseline** (`CNNGRU`): 3 conv layers, max-pool, GRU(128), linear head - the official baseline architecture (36192-wide GRU input),
  20 epochs, Adam 1e-3, batch 20, 30-step sequences, official axis-weighted MSE.
* **SNN** (`SpikingTracker`, snnTorch `Leaky`): conv(5,s2) -> LIF -> conv(3,s2) -> LIF -> conv(3,s2) -> LIF -> dense LIF -> linear -> leaky-integrator
  readout; learnable decay per layer; membrane state carried across all bins and label steps of a sequence; fast-sigmoid surrogate gradient,
  BPTT, gradient clipping, Adam 2e-3, batch 16, 20 epochs. Variants tried: feed-forward and recurrent hidden layer. *ANN-to-SNN conversion was not attempted:* the baseline is a
  stateful regressor (GRU) with no rate-coded equivalent, so conversion would be a different model, not a faithful variant.
* **Metrics** (`metrics.py`): mean Euclidean error in 80x60 pixels over all frames (the official training log's definition) and over open-eye frames,
  p5/p10/p15. Whether Kaggle excludes blinks is not documented, so both are reported (they differ by < 0.2 px here).
* **Efficiency** (`efficiency.py`): ANN MACs counted analytically; SNN synaptic operations counted *exactly from measured spike trains* (first layer: per event);
  neuron updates charged at MAC cost; energy from Horowitz 2014 (add 0.9 pJ, multiply 3.7 pJ); latency = median of 100 streaming steps, batch 1, 1 CPU thread.
* **Uncertainty**: 3 training seeds per architecture; bootstrap over *recordings* (5000 resamples) for intervals.

## Results

### Accuracy by split and seed

| Run | Val mean px (4 rec.) | Held-out mean px (7 rec.) | Held-out p10 |
|---|---|---|---|
| ANN, seeds 0 / 1 / 2 | 11.50 / 11.18 / 12.19 | 7.97 / 8.65 / 8.88 | 0.713 / 0.674 / 0.629 |
| SNN, seeds 0 / 1 / 2 | 12.68 / 12.04 / 12.23 | 8.73 / 9.28 / 9.24 | 0.647 / 0.610 / 0.641 |
| SNN, recurrent hidden layer (seed 0) | 12.04 | 9.26 | 0.629 |

(Frame-pooled means. Recording-averaged, held-out: ANN 8.83 px [7.64, 10.12], SNN 9.44 px [8.17, 10.79], 95 % CI over recordings.)
Per-recording error varies from about 5.7 to 18.7 px; per subject (3-seed means, held-out): subject 3 ANN 9.10 / SNN 9.30, subject 8 7.13 / 7.67,
subject 11 10.45 / 11.25 (`results/per_subject_heldout.csv`).

![comparison](figures/comparison_heldout.png)

### Per-regime breakdown (proxy for the per-task breakdown)

The label files carry **no task field** (saccades / reading / pursuit / random / blinks), and none is provided in the released files or the challenge code, so a real
per-task breakdown was not possible. As a proxy, frames are grouped by the *label* speed (>= 1 px per 10 ms on the 80x60 grid = "fast", saccade-like)
and the blink flag. Held-out, mean px over 3 seeds:

| Regime | ANN | SNN |
|---|---|---|
| blink (n=489) | 8.56 | 11.23 |
| slow, fixation-like (n=5707) | 8.56 | 8.99 |
| fast, saccade-like (n=483) | 7.71 | 7.95 |

The SNN's deficit is concentrated on **blink frames**; on moving-pupil frames the two are close. (Blink frames are included in the headline numbers, as in the official log.)

![breakdown](figures/breakdown_heldout.png)

### Efficiency

![efficiency](figures/efficiency.png)

Per 10 ms prediction: ANN 195.0 M MACs; SNN 1.58-1.88 M synaptic operations (conv1 0.55 M, conv2 0.51 M, conv3 0.30 M, fc1 0.32 M) + 170 k neuron updates;
SNN mean spike rate 5.8-7.5 %. Neuron updates are about a third of the SNN energy estimate. CPU latency of the SNN is only ~1.8x lower than the ANN's because the PyTorch SNN
is dense and does not skip zeros. The [C++ engine](cpp/README.md) does skip them; the full benefit would need event-driven hardware.

### Ablations (SNN, validation subjects only, one seed each, 12 epochs)

| Bins per 10 ms (bin width) | 1 (10 ms) | 2 (5 ms) | 5 (2 ms, base) | 10 (1 ms) |
|---|---|---|---|---|
| val mean px | 12.99 | 12.20 | 12.34 | 12.95 |

| Sequence length (steps) | 10 | 30 (base) | 60 |
|---|---|---|---|
| val mean px | 13.30 | 12.34 | 12.46 |

| Width multiplier | 0.5 | 1.0 (base) | 2.0 |
|---|---|---|---|
| val mean px | 12.79 | 12.34 | 12.34 |

The three-seed range of the base model on validation is 12.04-12.68 px, so **most of these differences are within seed noise**; only the shortest sequence
(13.30) and possibly the narrowest network look worse, and 1 ms bins did not help. These are 4-recording validation numbers, not held-out.

![ablations](figures/ablations.png)

### Context from the literature (not like-for-like)

| Model | Dataset / protocol | Mean px error | Params |
|---|---|---|---|
| Challenge baseline CNN_GRU (official README) | 3ET+ Kaggle **test**, official training | 7.91 | ~14 M |
| 2025 challenge top-4 (Chen et al. 2025) | 3ET+ Kaggle test | 1.14 / 1.42 / 1.50 / 1.61 | 0.8-7.1 M |
| Spiking, "Neuromorphic Eye Tracking for Low-Latency Pupil Detection" (arXiv:2512.09969) | 3ET+, 1 ms bins, 1 kHz streaming | 3.66-4.10 | 107-352 k |
| Retina (Bonazzi et al., CVPRW 2024) | **Ini-30**, 64x64 (not 3ET+) | 3.24 | ~64 k |
| SpELL (Simpsi et al., Neuromorphic Comput. Eng. 2026) | mean over three datasets incl. 3ET+ (as summarised on its IOP page; not read in full) | 2.83 | - |
| **This work**, ANN / SNN | 3ET+, held-out subjects, 80x60, 10 ms, 29 train recordings | 8.50 / 9.08 | 14.0 M / 0.68 M |

My CNN-GRU lands near the official baseline (7.91 px) on held-out subjects, which is reassuring but not a like-for-like reproduction (different
subjects, less training data, my own implementation). My SNN is **clearly worse** than published spiking models (3.7 px vs 9.1 px): they use
finer 1 ms streaming, task-specific architectures and full training sets; no attempt was made to match them.

## Reproduce

```bash
conda env create -f environment.yml && conda activate snn-eye-tracker   # CUDA 13 PyTorch wheels (~3 GB)
python scripts/download_data.py                  # Kaggle token + accepted rules required
python scripts/inspect_data.py                   # caches data, writes results/data_summary.csv
python scripts/train.py --config configs/ann_baseline.yaml        # ~15 min on a GTX 1650
python scripts/train.py --config configs/snn_base.yaml            # ~17 min
python scripts/evaluate.py --checkpoint runs/snn_base.pt --split heldout
python scripts/efficiency.py --checkpoint runs/snn_base.pt   # spike statistics on held-out subjects
bash scripts/run_extra.sh                        # seeds, recurrent variant, ablations (~3 h)
python scripts/analyze.py && python scripts/make_figures.py --runs ann_baseline ann_baseline_s1 ann_baseline_s2 snn_base snn_base_s1 snn_base_s2 snn_rec
python scripts/make_demo_gif.py --checkpoint runs/snn_base.pt --recording 8_4 --start 300 --frames 100
pytest                                           # no dataset needed (synthetic events)
```

Before v1.0.0 the environment was rebuilt from scratch from `environment.yml`: 30 tests pass and re-evaluating the saved checkpoints on the held-out
subjects reproduced the reported means (ANN 7.969365 vs 7.969364 px, SNN 8.726282 vs 8.726282 px; CPU vs GPU float differences only).

Every run logs its config, seed, git commit, splits and metrics to `results/runs/<name>/`. Checkpoints (`runs/`, git-ignored) are not committed.

## Project structure

```
src/snn_eye_tracker/  events, data (cache, splits, datasets), models, training, evaluation, metrics,
                      efficiency, synthetic data generator, config
cpp/                  C++17 engine for the trained SNN: source, tests, tools, demo model (see cpp/README.md)
scripts/              train, evaluate, efficiency, analyze, run_ablations, run_extra.sh, make_figures,
                      make_demo_gif, make_submission, inspect_data, download_data
configs/              YAML configs (ann_baseline, snn_base, smoke_* for the synthetic dataset)
results/              run logs, evaluation tables, summary/paired/per-subject CSVs   figures/  plots and demo GIF
tests/                events, metrics, models, efficiency counts, pipeline, "moving blob" learnability
docs/LEARNING.md      plain-language explanations and interview questions
```

## Limitations

* **Three held-out subjects / seven recordings**, one split. Subject variance is large (recording errors 5.7-18.7 px), so intervals over recordings understate the
  uncertainty; the ANN-SNN gap is small relative to it. Ablations use 4 validation recordings and one seed each.
* **No official score.** Not like-for-like with the leaderboard (see above); official test labels were deliberately not used; `scripts/make_submission.py` can
  produce a Kaggle file but nothing was submitted.
* **Accuracy is poor relative to the literature** (small models, 29 training recordings, no augmentation, 10 ms prediction bins, 80x60 input).
* **Energy is an estimate** from published per-operation figures; memory traffic and real neuromorphic hardware are not modelled. SOPs assume event-driven execution; the CPU
  latency in the table is for dense PyTorch and does not reflect that (the C++ engine does).
* **Per-task breakdown not possible** (no task labels); the speed-based proxy is approximate. Blink frames are scored (official training log) and drive part of the SNN gap.
* **SNN training can stall** at a constant prediction for an unlucky random init (~1 in 10 seeds for a tiny 0.5x-width network in a unit test; none of the 7 full-size runs here stalled), so a failed run should be retried with another seed.
* No ANN-to-SNN conversion, no NIR export (stretch goal not attempted), no data augmentation, no tuning of the SNN beyond the ablations above.
* Windows are anchored on the recording's global 10 ms grid; the official code anchors sub-windows on the first event of each slice (a sub-10 ms shift).

## License and author

Code: MIT. Dataset: 3ET+ is distributed via Kaggle under that competition's terms and is not included. Author: Ramandeep Dewan.
