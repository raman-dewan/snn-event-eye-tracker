// Tracks the pupil in one recording and prints a CSV with one line per 10 ms step.
//
//   snn_track MODEL.snnw RECORDING.evt [--dense] > predictions.csv

#include <cstdio>
#include <exception>
#include <string>

#include "snn/tracker.hpp"

int main(int argc, char** argv) {
  const bool dense = argc == 4 && std::string(argv[3]) == "--dense";
  if (argc != 3 && !dense) {
    std::fprintf(stderr, "usage: %s MODEL.snnw RECORDING.evt [--dense]\n", argv[0]);
    return 2;
  }
  try {
    snn::Tracker tracker(snn::ModelFile::load(argv[1]),
                         dense ? snn::Mode::kDense : snn::Mode::kEventDriven);
    const std::vector<snn::Event> events = snn::load_events(argv[2]);
    const std::vector<std::size_t> first = snn::split_into_steps(events);

    std::printf("step,x,y\n");
    for (std::size_t i = 0; i + 1 < first.size(); ++i) {
      const snn::Prediction p = tracker.step(events.data() + first[i], events.data() + first[i + 1],
                                             static_cast<std::uint32_t>(i) * snn::kStepUs);
      std::printf("%zu,%.6f,%.6f\n", i, static_cast<double>(p.x), static_cast<double>(p.y));
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  return 0;
}
