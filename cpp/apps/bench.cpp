// Measures how long one 10 ms step takes, with and without skipping silent neurons.
//
//   snn_bench MODEL.snnw RECORDING.evt [REPEATS]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include "snn/tracker.hpp"

namespace {

struct Result {
  double median_ms = 0.0;
  double p95_ms = 0.0;
  snn::Stats stats;
};

Result measure(const snn::ModelFile& model, const std::vector<snn::Event>& events,
               const std::vector<std::size_t>& first, int repeats, snn::Mode mode) {
  using Clock = std::chrono::steady_clock;
  snn::Tracker tracker(model, mode);
  std::vector<double> times;
  volatile float sink = 0.0F;  // keeps the compiler from removing the work
  for (int r = 0; r < repeats; ++r) {
    tracker.reset();
    for (std::size_t i = 0; i + 1 < first.size(); ++i) {
      const auto begin = Clock::now();
      const snn::Prediction p = tracker.step(events.data() + first[i], events.data() + first[i + 1],
                                             static_cast<std::uint32_t>(i) * snn::kStepUs);
      const auto end = Clock::now();
      sink = p.x;
      times.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
  }
  (void)sink;
  std::sort(times.begin(), times.end());
  return {times[times.size() / 2], times[times.size() * 95 / 100], tracker.stats()};
}

}  // namespace

int main(int argc, char** argv) {
  const int repeats = argc == 4 ? std::atoi(argv[3]) : 3;
  if (argc < 3 || argc > 4 || repeats < 1) {
    std::fprintf(stderr, "usage: %s MODEL.snnw RECORDING.evt [REPEATS]\n", argv[0]);
    return 2;
  }
  try {
    const snn::ModelFile model = snn::ModelFile::load(argv[1]);
    const std::vector<snn::Event> events = snn::load_events(argv[2]);
    const std::vector<std::size_t> first = snn::split_into_steps(events);
    if (first.size() < 2) {
      std::fprintf(stderr, "error: the recording has no events\n");
      return 1;
    }
    const Result fast = measure(model, events, first, repeats, snn::Mode::kEventDriven);
    const Result dense = measure(model, events, first, repeats, snn::Mode::kDense);

    const auto steps = static_cast<double>(fast.stats.steps);
    std::printf("steps                     %.0f\n", steps);
    std::printf("events per step           %.0f\n", static_cast<double>(fast.stats.events) / steps);
    std::printf("spike rate                %.1f %%\n",
                100.0 * static_cast<double>(fast.stats.spikes) /
                    static_cast<double>(fast.stats.neuron_updates));
    std::printf("additions per step        %.2f M\n",
                static_cast<double>(fast.stats.additions) / steps / 1e6);
    std::printf("event-driven, median      %.3f ms (95th percentile %.3f ms)\n", fast.median_ms,
                fast.p95_ms);
    std::printf("dense, median             %.3f ms (95th percentile %.3f ms)\n", dense.median_ms,
                dense.p95_ms);
    std::printf("event-driven speed-up     %.1fx\n", dense.median_ms / fast.median_ms);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  return 0;
}
