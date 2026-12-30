#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace snn {

/// The network predicts one pupil position per 10 ms step.
constexpr std::uint32_t kStepUs = 10'000;

/// The sensor's 640 x 480 pixels are reduced 8 times before the network sees them.
constexpr int kWidth = 80;
constexpr int kHeight = 60;

/// One event of the camera: the brightness at (x, y) changed at time t.
struct Event {
  std::uint32_t t_us = 0;     ///< microseconds since the first event of the recording
  std::uint8_t x = 0;         ///< 0..79
  std::uint8_t y = 0;         ///< 0..59
  std::uint8_t polarity = 0;  ///< 0 = darker, 1 = brighter
};

/// Reads an `.evt` file written by `tools/export_events.py`.
/// Throws if the file is damaged, an event is off the grid, or the times are not sorted.
std::vector<Event> load_events(const std::string& path);
std::vector<Event> parse_events(std::istream& in);

/// Position of the first event of every 10 ms step, plus one past the last event, so the events
/// of step i are [result[i], result[i + 1]).
std::vector<std::size_t> split_into_steps(const std::vector<Event>& events);

}  // namespace snn
