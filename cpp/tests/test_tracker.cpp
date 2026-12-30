#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "snn/tracker.hpp"

namespace {

const std::string kData = SNN_TEST_DATA;

std::vector<snn::Prediction> track(snn::Tracker& tracker, const std::vector<snn::Event>& events) {
  const std::vector<std::size_t> first = snn::split_into_steps(events);
  std::vector<snn::Prediction> out;
  for (std::size_t i = 0; i + 1 < first.size(); ++i) {
    out.push_back(tracker.step(events.data() + first[i], events.data() + first[i + 1],
                               static_cast<std::uint32_t>(i) * snn::kStepUs));
  }
  return out;
}

std::vector<snn::Prediction> read_expected(const std::string& path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);  // header
  std::vector<snn::Prediction> out;
  while (std::getline(in, line)) {
    std::istringstream fields(line);
    std::string step, x, y;
    std::getline(fields, step, ',');
    std::getline(fields, x, ',');
    std::getline(fields, y, ',');
    out.push_back({std::stof(x), std::stof(y)});
  }
  return out;
}

class Tracker : public testing::TestWithParam<snn::Mode> {
 protected:
  snn::ModelFile model_ = snn::ModelFile::load(kData + "/small.snnw");
  std::vector<snn::Event> events_ = snn::load_events(kData + "/small.evt");
};

TEST_P(Tracker, MatchesPyTorch) {
  snn::Tracker tracker(model_, GetParam());
  const auto ours = track(tracker, events_);
  const auto expected = read_expected(kData + "/small_expected.csv");
  ASSERT_EQ(ours.size(), expected.size());
  ASSERT_GT(ours.size(), 10U);
  for (std::size_t i = 0; i < ours.size(); ++i) {
    EXPECT_NEAR(ours[i].x, expected[i].x, 1e-3F) << "step " << i;
    EXPECT_NEAR(ours[i].y, expected[i].y, 1e-3F) << "step " << i;
  }
}

TEST_P(Tracker, GivesTheSameAnswerAfterReset) {
  snn::Tracker tracker(model_, GetParam());
  const auto once = track(tracker, events_);
  tracker.reset();
  const auto again = track(tracker, events_);
  for (std::size_t i = 0; i < once.size(); ++i) {
    EXPECT_EQ(once[i].x, again[i].x);
    EXPECT_EQ(once[i].y, again[i].y);
  }
}

INSTANTIATE_TEST_SUITE_P(Modes, Tracker,
                         testing::Values(snn::Mode::kEventDriven, snn::Mode::kDense),
                         [](const auto& test) {
                           return test.param == snn::Mode::kDense ? "Dense" : "EventDriven";
                         });

TEST_F(Tracker, AcceptsStepsWithoutEvents) {
  snn::Tracker tracker(model_);
  const snn::Prediction p = tracker.step(nullptr, nullptr, 0);
  EXPECT_GT(p.x, 0.0F);
  EXPECT_EQ(tracker.stats().steps, 1U);
  EXPECT_EQ(tracker.stats().events, 0U);
}

TEST_F(Tracker, RejectsEventsOutsideTheStepOrTheGrid) {
  snn::Tracker tracker(model_);
  std::vector<snn::Event> events(1);
  events[0].t_us = snn::kStepUs;  // belongs to the next step
  EXPECT_THROW(tracker.step(events.data(), events.data() + 1, 0), std::invalid_argument);
  events[0] = {0, 80, 0, 0};
  EXPECT_THROW(tracker.step(events.data(), events.data() + 1, 0), std::invalid_argument);
}

TEST_F(Tracker, CountsWork) {
  snn::Tracker tracker(model_);
  track(tracker, events_);
  EXPECT_EQ(tracker.stats().events, events_.size());
  EXPECT_GT(tracker.stats().spikes, 0U);
  EXPECT_GT(tracker.stats().additions, tracker.stats().spikes);
}

}  // namespace
