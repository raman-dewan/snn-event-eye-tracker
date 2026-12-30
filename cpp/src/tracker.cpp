#include "snn/tracker.hpp"

#include <algorithm>
#include <stdexcept>

namespace snn {
namespace {

constexpr float kReadoutStart = 0.5F;  // the middle of the image

std::uint32_t read_bins(const ModelFile& model) {
  const float bins = model.scalar("meta.n_bins");
  if (!(bins >= 1.0F && bins <= 1000.0F)) {
    throw std::runtime_error("model file has an implausible number of time bins");
  }
  return static_cast<std::uint32_t>(bins);
}

MapShape flat(std::size_t size) { return {1, 1, static_cast<int>(size)}; }

LifLayer make_lif(const ModelFile& model, const std::string& lif, const std::string& layer,
                  MapShape shape) {
  return LifLayer(shape, model.get(layer + ".bias"), model.scalar(lif + ".beta"),
                  model.scalar(lif + ".threshold"));
}

}  // namespace

Tracker::Tracker(const ModelFile& model, Mode mode)
    : mode_(mode),
      bins_(read_bins(model)),
      conv1_(model.get("conv1.weight"), {kHeight, kWidth, 2}, 2, 2),
      conv2_(model.get("conv2.weight"), conv1_.output_shape(), 2, 1),
      conv3_(model.get("conv3.weight"), conv2_.output_shape(), 2, 1),
      fc1_(model.get("fc1.weight"), conv3_.output_shape()),
      fc2_(model.get("fc2.weight", {2, fc1_.outputs()}), flat(fc1_.outputs())),
      lif1_(make_lif(model, "lif1", "conv1", conv1_.output_shape())),
      lif2_(make_lif(model, "lif2", "conv2", conv2_.output_shape())),
      lif3_(make_lif(model, "lif3", "conv3", conv3_.output_shape())),
      lif4_(make_lif(model, "lif4", "fc1", flat(fc1_.outputs()))),
      readout_beta_(model.scalar("readout.beta")),
      current1_(lif1_.size()),
      current2_(lif2_.size()),
      current3_(lif3_.size()),
      current4_(lif4_.size()),
      output_(2) {
  const Tensor& bias = model.get("fc2.bias", {2});
  readout_bias_ = {bias.data[0], bias.data[1]};
  spikes1_.reserve(lif1_.size());
  spikes2_.reserve(lif2_.size());
  spikes3_.reserve(lif3_.size());
  spikes4_.reserve(lif4_.size());
  reset();
}

template <typename Layer>
void Tracker::propagate(const Layer& layer, const Spikes& spikes, std::vector<float>& current) {
  if (mode_ == Mode::kEventDriven) {
    stats_.additions += layer.add_spikes(spikes, current);
    return;
  }
  dense_input_.assign(layer.input_shape().size(), 0.0F);
  for (const std::int32_t index : spikes) {
    dense_input_[static_cast<std::size_t>(index)] += 1.0F;
  }
  layer.add_dense(dense_input_, current);
}

Prediction Tracker::step(const Event* begin, const Event* end, std::uint32_t start_us) {
  std::array<float, 2> sum{};
  const Event* event = begin;
  for (std::uint32_t bin = 0; bin < bins_; ++bin) {
    // Collect the events of this time bin.
    input_.clear();
    while (event != end && event->t_us >= start_us &&
           (event->t_us - start_us) * std::uint64_t{bins_} / kStepUs == bin) {
      if (event->x >= kWidth || event->y >= kHeight || event->polarity > 1) {
        throw std::invalid_argument("event outside the 80 x 60 grid");
      }
      input_.push_back((event->y * kWidth + event->x) * 2 + event->polarity);
      ++event;
    }

    propagate(conv1_, input_, current1_);
    lif1_.step(current1_, spikes1_);
    propagate(conv2_, spikes1_, current2_);
    lif2_.step(current2_, spikes2_);
    propagate(conv3_, spikes2_, current3_);
    lif3_.step(current3_, spikes3_);
    propagate(fc1_, spikes3_, current4_);
    lif4_.step(current4_, spikes4_);

    // The last layer does not spike: it averages its input over time and holds the coordinates.
    std::fill(output_.begin(), output_.end(), 0.0F);
    propagate(fc2_, spikes4_, output_);
    for (std::size_t i = 0; i < 2; ++i) {
      const float value = output_[i] + readout_bias_[i];
      readout_[i] = readout_beta_ * readout_[i] + (1.0F - readout_beta_) * value;
      sum[i] += readout_[i];
    }
    stats_.spikes += spikes1_.size() + spikes2_.size() + spikes3_.size() + spikes4_.size();
  }
  if (event != end) {
    throw std::invalid_argument("events are unsorted or outside the 10 ms step");
  }

  stats_.steps += 1;
  stats_.events += static_cast<std::uint64_t>(end - begin);
  stats_.neuron_updates +=
      bins_ * std::uint64_t{lif1_.size() + lif2_.size() + lif3_.size() + lif4_.size()};
  const float bins = static_cast<float>(bins_);
  return {sum[0] / bins * static_cast<float>(kWidth), sum[1] / bins * static_cast<float>(kHeight)};
}

void Tracker::reset() {
  for (LifLayer* layer : {&lif1_, &lif2_, &lif3_, &lif4_}) {
    layer->reset();
  }
  readout_ = {kReadoutStart, kReadoutStart};
  stats_ = {};
}

}  // namespace snn
