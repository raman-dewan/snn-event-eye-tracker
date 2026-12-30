#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "snn/events.hpp"
#include "snn/layers.hpp"
#include "snn/model_file.hpp"

namespace snn {

/// How the layers compute their sums. Both give the same prediction.
enum class Mode {
  kEventDriven,  ///< work only where a spike arrives
  kDense,        ///< visit every input, zero or not (the baseline for speed comparisons)
};

/// Pupil centre in pixels of the 80 x 60 grid.
struct Prediction {
  float x = 0.0F;
  float y = 0.0F;
};

/// Running totals since the last reset.
struct Stats {
  std::uint64_t steps = 0;
  std::uint64_t events = 0;
  std::uint64_t spikes = 0;          ///< spikes of all hidden layers
  std::uint64_t neuron_updates = 0;  ///< neurons x time bins
  std::uint64_t additions = 0;       ///< caused by spikes (event-driven mode only)
};

/// Runs the spiking eye tracker on a stream of events, one 10 ms step at a time.
///
///   events -> conv -> LIF -> conv -> LIF -> conv -> LIF -> linear -> LIF -> linear -> readout
///
/// The membrane potentials are kept between calls, so steps must be given in order.
class Tracker {
 public:
  explicit Tracker(const ModelFile& model, Mode mode = Mode::kEventDriven);

  /// Processes the events in [begin, end), which must lie inside the 10 ms that start at
  /// `start_us` and be sorted by time. An empty range is fine: time still passes.
  /// Throws std::invalid_argument for events that break these rules; call reset() afterwards.
  Prediction step(const Event* begin, const Event* end, std::uint32_t start_us);

  /// Forgets everything seen so far.
  void reset();

  const Stats& stats() const { return stats_; }

 private:
  template <typename Layer>
  void propagate(const Layer& layer, const Spikes& spikes, std::vector<float>& current);

  Mode mode_;
  std::uint32_t bins_;  // time bins per step
  Conv2d conv1_, conv2_, conv3_;
  Linear fc1_, fc2_;
  LifLayer lif1_, lif2_, lif3_, lif4_;
  std::array<float, 2> readout_bias_{};
  float readout_beta_;
  std::array<float, 2> readout_{};

  // Buffers that are reused in every time bin, so that no memory is allocated while tracking.
  Spikes input_, spikes1_, spikes2_, spikes3_, spikes4_;
  std::vector<float> current1_, current2_, current3_, current4_, output_;
  std::vector<float> dense_input_;
  Stats stats_;
};

}  // namespace snn
