#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "snn/events.hpp"

namespace {

std::string record(std::uint32_t t, int x, int y, int polarity) {
  std::string out;
  for (int shift = 0; shift < 32; shift += 8) {
    out += static_cast<char>((t >> shift) & 0xFF);
  }
  out += static_cast<char>(x);
  out += static_cast<char>(y);
  out += static_cast<char>(polarity);
  out += '\0';
  return out;
}

std::vector<snn::Event> parse(const std::string& bytes) {
  std::istringstream in(bytes);
  return snn::parse_events(in);
}

TEST(Events, ReadsRecords) {
  const auto events = parse("EVT1" + record(70'000, 79, 59, 1));
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].t_us, 70'000U);
  EXPECT_EQ(events[0].x, 79);
  EXPECT_EQ(events[0].y, 59);
  EXPECT_EQ(events[0].polarity, 1);
}

TEST(Events, RejectsDamagedFiles) {
  EXPECT_THROW(parse(""), std::runtime_error);
  EXPECT_THROW(parse("EVT2"), std::runtime_error);
  EXPECT_THROW(parse("EVT1" + record(0, 1, 1, 1).substr(0, 5)), std::runtime_error);
  EXPECT_THROW(parse("EVT1" + record(0, 80, 0, 0)), std::runtime_error);
  EXPECT_THROW(parse("EVT1" + record(0, 0, 60, 0)), std::runtime_error);
  EXPECT_THROW(parse("EVT1" + record(0, 0, 0, 2)), std::runtime_error);
  EXPECT_THROW(parse("EVT1" + record(5, 0, 0, 0) + record(4, 0, 0, 0)), std::runtime_error);
}

TEST(Events, SplitsIntoSteps) {
  std::vector<snn::Event> events(4);
  events[0].t_us = 0;
  events[1].t_us = 9'999;   // last microsecond of step 0
  events[2].t_us = 10'000;  // first microsecond of step 1
  events[3].t_us = 35'000;  // step 3; step 2 is empty
  const std::vector<std::size_t> expected{0, 2, 3, 3, 4};
  EXPECT_EQ(snn::split_into_steps(events), expected);
  EXPECT_EQ(snn::split_into_steps({}).size(), 1U);
}

}  // namespace
