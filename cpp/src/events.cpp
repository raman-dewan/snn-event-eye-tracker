#include "snn/events.hpp"

#include <fstream>
#include <stdexcept>

namespace snn {
namespace {

// One event on disk: time (4 bytes), x, y, polarity, and one unused byte.
constexpr std::size_t kRecordSize = 8;

}  // namespace

std::vector<Event> load_events(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open event file: " + path);
  }
  return parse_events(in);
}

std::vector<Event> parse_events(std::istream& in) {
  char magic[4] = {};
  in.read(magic, sizeof(magic));
  if (!in || std::string(magic, sizeof(magic)) != "EVT1") {
    throw std::runtime_error("not an .evt event file");
  }

  std::vector<Event> events;
  unsigned char record[kRecordSize];
  while (in.read(reinterpret_cast<char*>(record), kRecordSize)) {
    Event event;
    event.t_us =
        static_cast<std::uint32_t>(record[0]) | static_cast<std::uint32_t>(record[1]) << 8 |
        static_cast<std::uint32_t>(record[2]) << 16 | static_cast<std::uint32_t>(record[3]) << 24;
    event.x = record[4];
    event.y = record[5];
    event.polarity = record[6];
    if (event.x >= kWidth || event.y >= kHeight || event.polarity > 1) {
      throw std::runtime_error("event file has an event outside the 80 x 60 grid");
    }
    if (!events.empty() && event.t_us < events.back().t_us) {
      throw std::runtime_error("event file is not sorted by time");
    }
    events.push_back(event);
  }
  if (in.gcount() != 0) {
    throw std::runtime_error("event file ends in the middle of an event");
  }
  return events;
}

std::vector<std::size_t> split_into_steps(const std::vector<Event>& events) {
  std::vector<std::size_t> first{0};
  if (events.empty()) {
    return first;
  }
  const std::size_t steps = events.back().t_us / kStepUs + 1;
  std::size_t i = 0;
  for (std::size_t step = 1; step <= steps; ++step) {
    while (i < events.size() && events[i].t_us / kStepUs < step) {
      ++i;
    }
    first.push_back(i);
  }
  return first;
}

}  // namespace snn
