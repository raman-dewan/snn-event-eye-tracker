# C++ engine

A small C++17 engine that runs the spiking tracker of this repository without Python or PyTorch. It reads a stream of
event-camera events and returns the pupil position every 10 ms, and it only does work where a neuron spikes.

**The question behind it:** the spiking network needs about 100 times fewer operations than the CNN+GRU baseline, but
PyTorch runs it like any other network and multiplies all the zeros too. How much time is saved on an ordinary CPU when
the zeros are skipped?

## Short answer

Median time per 10 ms step, one thread of a 2.1 GHz Intel Xeon, at the activity the network has on real recordings
(5500 events per step, 7 % of the neurons spiking):

| | Time per step |
|---|---|
| PyTorch 2.16 | 7.3 ms |
| This engine, visiting every input | 4.2 ms |
| **This engine, spikes only** | **0.77 ms** |

* About **10 times faster than PyTorch**, and 5.5 times faster than the same C++ code without skipping.
* **Same predictions:** within 0.00002 pixels of PyTorch on 1500 steps.
* The saving in time (10x) is far smaller than the saving in operations (100x). Memory access and the leak of every
  neuron cost time on a CPU even when nothing spikes.

The input for this table is synthetic, with event and spike rates set to the values measured on real 3ET+ recordings,
because the dataset may not be redistributed. See [Use your own trained model](#use-your-own-trained-model) to measure
on a real recording.

## The busier the scene, the smaller the gain

Demo model with random events (`python cpp/tools/measure_speed.py`, all values in `cpp/results/speed.csv`):

| Events per step | Neurons spiking | Additions per step | Spikes only | Every input | Speed-up |
|---|---|---|---|---|---|
| 10 | 0.0 % | 0.00 M | 0.12 ms | 4.0 ms | 35x |
| 100 | 1.3 % | 0.28 M | 0.18 ms | 3.9 ms | 22x |
| 350 | 8.0 % | 1.73 M | 0.51 ms | 4.1 ms | 8.0x |
| 1000 | 18.9 % | 4.00 M | 1.02 ms | 3.8 ms | 3.7x |
| 5000 | 42.5 % | 7.66 M | 2.11 ms | 4.3 ms | 2.0x |
| 20000 | 61.5 % | 11.29 M | 3.17 ms | 4.3 ms | 1.4x |

Skipping silent neurons pays off as long as most neurons are silent. The 0.12 ms that remain without spikes are the leak
of all 34 048 neurons.

## Try it

You need CMake 3.16 and GCC or Clang. The first configuration downloads GoogleTest. Run this from the top folder of the
repository:

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
ctest --test-dir cpp/build
./cpp/build/snn_bench cpp/models/demo_synthetic.snnw cpp/models/demo_recording.evt
./cpp/build/snn_track cpp/models/demo_synthetic.snnw cpp/models/demo_recording.evt > predictions.csv
```

The demo model was trained for a few minutes on synthetic recordings. It is there to try the engine, not to track well:
its error is about 15 pixels on the 80 x 60 grid.

## Use your own trained model

After training (see the [main README](../README.md#reproduce)), in the same Python environment:

```bash
python cpp/tools/export_model.py --checkpoint runs/snn_base.pt --out snn_base.snnw
python cpp/tools/export_events.py --recording cache/3et_plus/train/8_4 --out 8_4.evt
./cpp/build/snn_bench snn_base.snnw 8_4.evt
./cpp/build/snn_track snn_base.snnw 8_4.evt > predictions.csv
python cpp/tools/compare_with_pytorch.py --checkpoint runs/snn_base.pt --events 8_4.evt --predictions predictions.csv
```

The last command checks every prediction against PyTorch and measures PyTorch's time on your computer.

## How it works

[docs/DESIGN.md](docs/DESIGN.md) explains the neuron model, the event-driven convolution with a worked example, the
memory layout and the file formats.

```
include/snn/, src/   events.cpp      reads recordings and cuts them into 10 ms steps
                     layers.cpp      convolution, linear layer and LIF neurons
                     model_file.cpp  reads the weights
                     tracker.cpp     the whole network, one step at a time
apps/                track.cpp (predictions as CSV) and bench.cpp (timing)
tests/               29 tests: layers, damaged files, and predictions against PyTorch
tools/               Python: export a model or a recording, compare with PyTorch, measure speed
```

The tests run on GitHub Actions with GCC, with Clang, and with the address and undefined-behaviour sanitizers.

## Limitations

* It runs this one architecture (three convolutions, one hidden layer, any width). The recurrent variant is not
  supported.
* The speed was measured on synthetic input and one CPU. Real recordings spread their activity differently.
* It uses one thread and 32-bit floats. Smaller number formats would need less memory and were not tried.
* It makes the network faster, not more accurate. For accuracy see the [main README](../README.md).
