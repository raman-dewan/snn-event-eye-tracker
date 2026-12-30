#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "snn/model_file.hpp"

namespace snn {

/// Size of a feature map.
///
/// Maps are stored "channel last": neuron (y, x, channel) has index
/// (y * width + x) * channels + channel. All channels of one position are then neighbours in
/// memory, and the compiler can update them together with SIMD instructions.
struct MapShape {
  int height = 0;
  int width = 0;
  int channels = 0;

  std::size_t size() const {
    return static_cast<std::size_t>(height) * static_cast<std::size_t>(width) *
           static_cast<std::size_t>(channels);
  }
};

/// The neurons that spiked in one time step, as indices into a feature map. This is all that
/// travels from one layer to the next.
using Spikes = std::vector<std::int32_t>;

/// 2-D convolution without bias (the bias is added by the LIF layer that follows).
///
/// `add_spikes` and `add_dense` compute the same sums. The first does work only for the spikes it
/// is given; the second visits every input value, as a normal deep learning framework does.
class Conv2d {
 public:
  /// `weight` has the PyTorch shape (out_channels, in_channels, kernel, kernel).
  Conv2d(const Tensor& weight, MapShape input, int stride, int padding);

  /// Adds the effect of every input spike to `current` and returns the number of additions made.
  std::size_t add_spikes(const Spikes& spikes, std::vector<float>& current) const;

  void add_dense(const std::vector<float>& input, std::vector<float>& current) const;

  const MapShape& input_shape() const { return input_; }
  const MapShape& output_shape() const { return output_; }

 private:
  const float* weights_at(int in_channel, int ky, int kx) const;

  MapShape input_;
  MapShape output_;
  int kernel_;
  int stride_;
  int padding_;
  std::vector<float> weight_;  // [in_channel][ky][kx][out_channel]
};

/// Fully connected layer without bias.
class Linear {
 public:
  /// `weight` has the PyTorch shape (outputs, inputs), where the inputs are a flattened
  /// (channels, height, width) map.
  Linear(const Tensor& weight, MapShape input);

  std::size_t add_spikes(const Spikes& spikes, std::vector<float>& current) const;
  void add_dense(const std::vector<float>& input, std::vector<float>& current) const;

  const MapShape& input_shape() const { return input_; }
  std::size_t outputs() const { return outputs_; }

 private:
  MapShape input_;
  std::size_t outputs_;
  std::vector<float> weight_;  // [input][output], inputs in channel-last order
};

/// A layer of leaky integrate-and-fire neurons.
///
/// Each neuron keeps a membrane potential. In every time step the potential leaks (is multiplied
/// by beta), the input current is added, and if the neuron spiked in the step before, the
/// threshold is subtracted. The neuron spikes when the potential is above the threshold. This is
/// the update rule of `snntorch.Leaky` with reset by subtraction.
class LifLayer {
 public:
  LifLayer(MapShape shape, const Tensor& bias, float beta, float threshold);

  /// Advances all neurons by one time step. Writes the neurons that spike to `spikes` and sets
  /// `current` back to zero for the next step.
  void step(std::vector<float>& current, Spikes& spikes);

  void reset();

  std::size_t size() const { return membrane_.size(); }
  const std::vector<float>& membrane() const { return membrane_; }

 private:
  std::vector<float> bias_;  // one per neuron
  float beta_;
  float threshold_;
  std::vector<float> membrane_;
};

}  // namespace snn
