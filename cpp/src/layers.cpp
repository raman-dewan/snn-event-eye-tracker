#include "snn/layers.hpp"

#include <algorithm>
#include <stdexcept>

namespace snn {
namespace {

int convolved_size(int input, int kernel, int stride, int padding) {
  return (input + 2 * padding - kernel) / stride + 1;
}

/// target[i] += source[i], the only arithmetic an input spike causes.
/// __restrict promises the compiler that the arrays do not overlap, so it can use SIMD.
inline void add_row(const float* __restrict source, float* __restrict target, std::size_t size) {
  for (std::size_t i = 0; i < size; ++i) {
    target[i] += source[i];
  }
}

}  // namespace

Conv2d::Conv2d(const Tensor& weight, MapShape input, int stride, int padding)
    : input_(input), stride_(stride), padding_(padding) {
  if (weight.shape.size() != 4 || weight.shape[2] != weight.shape[3] ||
      weight.shape[1] != static_cast<std::size_t>(input.channels)) {
    throw std::runtime_error("convolution weight does not fit its input");
  }
  const std::size_t outs = weight.shape[0];
  const std::size_t ins = weight.shape[1];
  const std::size_t k = weight.shape[2];
  kernel_ = static_cast<int>(k);
  output_ = {convolved_size(input.height, kernel_, stride, padding),
             convolved_size(input.width, kernel_, stride, padding), static_cast<int>(outs)};

  // PyTorch stores [out][in][ky][kx]. One input spike needs the weights of all output channels at
  // once, so they are moved next to each other.
  weight_.resize(weight.data.size());
  for (std::size_t o = 0; o < outs; ++o) {
    for (std::size_t i = 0; i < ins; ++i) {
      for (std::size_t p = 0; p < k * k; ++p) {
        weight_[(i * k * k + p) * outs + o] = weight.data[(o * ins + i) * k * k + p];
      }
    }
  }
}

const float* Conv2d::weights_at(int in_channel, int ky, int kx) const {
  return weight_.data() + static_cast<std::size_t>((in_channel * kernel_ + ky) * kernel_ + kx) *
                              static_cast<std::size_t>(output_.channels);
}

std::size_t Conv2d::add_spikes(const Spikes& spikes, std::vector<float>& current) const {
  const auto outs = static_cast<std::size_t>(output_.channels);
  std::size_t positions = 0;
  for (const std::int32_t index : spikes) {
    const int channel = index % input_.channels;
    const int place = index / input_.channels;
    const int y = place / input_.width + padding_;
    const int x = place % input_.width + padding_;

    // Output row `oy` looks at input rows oy * stride .. oy * stride + kernel - 1 (counted with
    // padding). Turned around, input row y is seen by the rows first_y .. last_y. Same for x.
    const int first_y = y < kernel_ ? 0 : (y - kernel_ + stride_) / stride_;
    const int first_x = x < kernel_ ? 0 : (x - kernel_ + stride_) / stride_;
    const int last_y = std::min(y / stride_, output_.height - 1);
    const int last_x = std::min(x / stride_, output_.width - 1);

    for (int oy = first_y; oy <= last_y; ++oy) {
      for (int ox = first_x; ox <= last_x; ++ox) {
        const float* w = weights_at(channel, y - oy * stride_, x - ox * stride_);
        add_row(w, current.data() + static_cast<std::size_t>(oy * output_.width + ox) * outs, outs);
        ++positions;
      }
    }
  }
  return positions * outs;
}

void Conv2d::add_dense(const std::vector<float>& input, std::vector<float>& current) const {
  const auto outs = static_cast<std::size_t>(output_.channels);
  for (int oy = 0; oy < output_.height; ++oy) {
    for (int ox = 0; ox < output_.width; ++ox) {
      float* target = current.data() + static_cast<std::size_t>(oy * output_.width + ox) * outs;
      for (int ky = 0; ky < kernel_; ++ky) {
        const int y = oy * stride_ + ky - padding_;
        if (y < 0 || y >= input_.height) {
          continue;
        }
        for (int kx = 0; kx < kernel_; ++kx) {
          const int x = ox * stride_ + kx - padding_;
          if (x < 0 || x >= input_.width) {
            continue;
          }
          const float* values =
              input.data() + static_cast<std::size_t>((y * input_.width + x) * input_.channels);
          for (int c = 0; c < input_.channels; ++c) {
            const float value = values[c];
            const float* w = weights_at(c, ky, kx);
            for (std::size_t o = 0; o < outs; ++o) {
              target[o] += value * w[o];
            }
          }
        }
      }
    }
  }
}

Linear::Linear(const Tensor& weight, MapShape input) : input_(input), outputs_(0) {
  if (weight.shape.size() != 2 || weight.shape[1] != input.size()) {
    throw std::runtime_error("linear weight does not fit its input");
  }
  outputs_ = weight.shape[0];
  weight_.resize(weight.data.size());
  const auto channels = static_cast<std::size_t>(input.channels);
  const std::size_t places = input.size() / channels;
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t place = 0; place < places; ++place) {
      const std::size_t from = c * places + place;  // PyTorch: channel first
      const std::size_t to = place * channels + c;  // here: channel last
      for (std::size_t o = 0; o < outputs_; ++o) {
        weight_[to * outputs_ + o] = weight.data[o * input.size() + from];
      }
    }
  }
}

std::size_t Linear::add_spikes(const Spikes& spikes, std::vector<float>& current) const {
  for (const std::int32_t index : spikes) {
    add_row(weight_.data() + static_cast<std::size_t>(index) * outputs_, current.data(), outputs_);
  }
  return spikes.size() * outputs_;
}

void Linear::add_dense(const std::vector<float>& input, std::vector<float>& current) const {
  for (std::size_t i = 0; i < input.size(); ++i) {
    const float* w = weight_.data() + i * outputs_;
    for (std::size_t o = 0; o < outputs_; ++o) {
      current[o] += input[i] * w[o];
    }
  }
}

LifLayer::LifLayer(MapShape shape, const Tensor& bias, float beta, float threshold)
    : beta_(std::clamp(beta, 0.0F, 1.0F)), threshold_(threshold), membrane_(shape.size(), 0.0F) {
  const auto channels = static_cast<std::size_t>(shape.channels);
  if (bias.data.size() != channels) {
    throw std::runtime_error("bias does not fit its layer");
  }
  // One copy per neuron: a little more memory, but `step` becomes a single plain loop.
  bias_.resize(shape.size());
  for (std::size_t i = 0; i < bias_.size(); ++i) {
    bias_[i] = bias.data[i % channels];
  }
}

void LifLayer::step(std::vector<float>& current, Spikes& spikes) {
  // Local copies and __restrict let the compiler keep the loop in SIMD registers.
  const float beta = beta_;
  const float threshold = threshold_;
  const float* __restrict bias = bias_.data();
  float* __restrict v = membrane_.data();
  float* __restrict in = current.data();
  const std::size_t neurons = membrane_.size();

  for (std::size_t i = 0; i < neurons; ++i) {
    // A potential still above the threshold means the neuron spiked in the previous step.
    const float reset = v[i] > threshold ? threshold : 0.0F;
    // The two small numbers are added first. A potential can be large (thousands, if a neuron
    // hardly leaks), and every sum with it rounds away the last digits of the small number.
    v[i] = beta * v[i] + (in[i] + bias[i]) - reset;
    in[i] = 0.0F;
  }

  spikes.clear();
  for (std::size_t i = 0; i < neurons; ++i) {
    if (v[i] > threshold) {
      spikes.push_back(static_cast<std::int32_t>(i));
    }
  }
}

void LifLayer::reset() { std::fill(membrane_.begin(), membrane_.end(), 0.0F); }

}  // namespace snn
