# snn-event-eye-tracker

[![CI](https://github.com/raman-dewan/snn-event-eye-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-dewan/snn-event-eye-tracker/actions/workflows/ci.yml)

A spiking neural network (SNN) that tracks the pupil centre from event-camera data, compared honestly with a
conventional ANN baseline on **accuracy and efficiency** (spike rates, synaptic operations, parameters, latency).

> **Status: work in progress.** The full pipeline (event tensors, ANN baseline, snnTorch spiking tracker, metrics,
> efficiency analysis, ablation runner, figures) is implemented and tested on a *synthetic* event dataset. Results on
> the real 3ET+ data have not been produced yet, so this README contains no accuracy claims. They arrive with the
> tagged releases.

Research question: how close can a small, surrogate-gradient-trained SNN get to an ANN baseline's pupil-tracking
accuracy, and at what computational cost?

## Dataset

**3ET+** (CVPR 2025 Event-based Eye Tracking Challenge): DVXplorer Mini events at 640x480 (downsampled 8x to 80x60 by the
challenge protocol), 13 subjects, labels `(x, y, blink)` at 100 Hz. It is hosted on Kaggle and is **not**
redistributed here; accepting the competition rules is up to you.

```bash
python scripts/download_data.py   # prints exact steps if you have no Kaggle token yet
```

## Quick start

```bash
conda env create -f environment.yml && conda activate snn-eye-tracker
pytest                                              # no dataset needed
python scripts/make_synthetic.py                    # tiny fake dataset in the 3ET+ layout
python scripts/train.py --config configs/smoke_snn.yaml
python scripts/evaluate.py --checkpoint runs/smoke_snn.pt --split heldout
python scripts/efficiency.py --checkpoint runs/smoke_snn.pt
python scripts/make_figures.py
```

Real runs: `configs/ann_baseline.yaml`, `configs/snn_base.yaml`; ablations: `scripts/run_ablations.py`.

## Project structure

```
src/snn_eye_tracker/   events, data (cache, splits, datasets), models, training, evaluation, metrics,
                       efficiency, synthetic data, config
scripts/               train, evaluate, efficiency, run_ablations, make_figures, make_demo_gif, download_data
configs/               YAML configs      tests/   unit/integration tests (no real data needed)
docs/LEARNING.md       plain-language explanations and interview questions
```

License: MIT. Author: Ramandeep Dewan.
