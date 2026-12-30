# How the engine works

This page explains the ideas behind the code, in the order the data flows. Each part names the file to read next to it.

## 1. What goes in and what comes out

An event camera does not record frames. Each pixel reports on its own when it gets darker or brighter, as an event
`(time, x, y, polarity)`. The network cuts time into steps of 10 ms and predicts one pupil position per step.

Inside a step, time is cut again into 5 bins of 2 ms. In every bin the network does one pass:

```
events -> conv1 -> LIF -> conv2 -> LIF -> conv3 -> LIF -> fc1 -> LIF -> fc2 -> readout
```

The prediction is the average of the 5 readout values. The code for this is `Tracker::step` in `cpp/src/tracker.cpp`.

## 2. One neuron

A leaky integrate-and-fire (LIF) neuron holds one number, its membrane potential `v`. In every bin:

```
v = beta * v + input + bias - (threshold if the neuron spiked in the previous bin, else 0)
the neuron spikes if v > threshold
```

Example with `beta = 0.5`, `threshold = 1` and an input of 0.8, 0.8, then 0:

| Bin | v | Spike? |
|---|---|---|
| 1 | 0.5 x 0 + 0.8 = 0.8 | no |
| 2 | 0.5 x 0.8 + 0.8 = 1.2 | yes |
| 3 | 0.5 x 1.2 + 0 - 1 = -0.4 | no |

This table is the unit test `LifLayer.LeaksSpikesAndResets`. The subtraction comes one bin after the spike because
`snntorch.Leaky`, which trained the network, does it that way. The code is `LifLayer::step` in `cpp/src/layers.cpp`.

A spike is only a "yes". So a layer does not have to pass on a whole array of numbers: a list of the neurons that spiked
is enough. That list is the type `Spikes`.

## 3. Why silent neurons can be skipped

A normal convolution computes every output by visiting all its inputs and multiplying each with a weight. If an input is
0, the product is 0 and the work was wasted. In this network about nine out of ten inputs are 0.

The event-driven version turns the loop around. It goes through the spikes and asks: *which outputs see this input?* It
adds the matching weight to each of them. There is no multiplication left, because a spike counts as 1.

Both versions give the same sums. `ConvEquivalence` in `cpp/tests/test_layers.cpp` checks this for six layer shapes.

## 4. Which outputs see an input?

Take one dimension. Output `o` looks at the padded inputs `o * stride` to `o * stride + kernel - 1`. Turned around, the
padded input `y` is seen by the outputs from `ceil((y - kernel + 1) / stride)` to `floor(y / stride)`, cut to the outputs
that exist.

Example from the first layer (`kernel = 5`, `stride = 2`, `padding = 2`), input row 4:

- With padding this is row 6.
- First output: `ceil((6 - 5 + 1) / 2) = 1`. Last output: `floor(6 / 2) = 3`.
- Check: output 1 looks at rows 2 to 6, output 2 at 4 to 8, output 3 at 6 to 10. All contain row 6. Output 0 looks at 0
  to 4 and output 4 at 8 to 12, so they do not.

In the code (`Conv2d::add_spikes`) the `ceil` is written as `(y - kernel + stride) / stride` with whole numbers.

## 5. Memory layout

PyTorch stores a feature map channel by channel. Here all channels of one position are neighbours ("channel last"), and
so are the weights that one input has for all output channels. One spike then adds a short row of weights to a short row
of outputs. The CPU can add 8 or 16 of these numbers with one SIMD instruction.

The weights are re-ordered once, when the model is loaded.

## 6. Files

All numbers are little endian. The readers check every size and reject damaged files.

`.snnw` (weights), written by `cpp/tools/export_model.py`:

| Content | Type |
|---|---|
| `SNNW` | 4 characters |
| version (1), number of tensors | 2 x uint32 |
| for each tensor: name length, name | uint32, characters |
| for each tensor: number of dimensions, dimensions | uint32, uint32 each |
| for each tensor: values in PyTorch order | float32 each |

`.evt` (events), written by `cpp/tools/export_events.py`: the characters `EVT1`, then 8 bytes per event, which are the time in
microseconds (uint32), x, y, polarity and one unused byte.

## 7. How correctness is checked

1. The event-driven layers must equal the dense layers on random input.
2. A tiny random network and random events are stored in `cpp/tests/data` with the predictions PyTorch makes for them. The
   engine must reproduce them in both modes.
3. `cpp/tools/compare_with_pytorch.py` does the same for a full-size model and a whole recording.

One detail matters for step 3: the order of the additions. If a neuron hardly leaks (`beta` close to 1), its potential can
grow to several thousand. There, neighbouring float values are 0.0005 apart, so adding a small input and then a small bias
rounds twice. An early version did that. After 8.9 seconds of a recording, one neuron missed a spike and the prediction
was off by 0.26 pixels. `LifLayer::step` now adds the two small numbers first, as PyTorch does. The test
`LifLayer.KeepsSmallInputsWhenThePotentialIsLarge` guards this.

## 8. What limits the speed

Every neuron leaks in every bin, spike or not, so `LifLayer::step` still visits all 34 048 neurons. This part does not
get cheaper when the eye is still. Updating a neuron only when a spike reaches it would need the leak of the skipped bins
to be computed in one go, and the bias makes that harder because it can cause a spike without any input.
