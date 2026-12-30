#include <gtest/gtest.h>

#include <random>
#include <string>
#include <utility>
#include <vector>

#include "snn/layers.hpp"

namespace {

snn::Tensor random_tensor(std::vector<std::size_t> shape, std::mt19937& rng) {
  std::size_t size = 1;
  for (const std::size_t extent : shape) {
    size *= extent;
  }
  std::normal_distribution<float> normal(0.0F, 1.0F);
  snn::Tensor tensor{std::move(shape), std::vector<float>(size)};
  for (float& value : tensor.data) {
    value = normal(rng);
  }
  return tensor;
}

/// Random spikes, and the same spikes as a dense map. A neuron may appear more than once, as in
/// the first layer, where several events can hit the same pixel.
std::pair<snn::Spikes, std::vector<float>> random_spikes(std::size_t neurons, int count,
                                                         std::mt19937& rng) {
  std::uniform_int_distribution<std::int32_t> pick(0, static_cast<std::int32_t>(neurons) - 1);
  snn::Spikes spikes;
  std::vector<float> map(neurons, 0.0F);
  for (int i = 0; i < count; ++i) {
    spikes.push_back(pick(rng));
    map[static_cast<std::size_t>(spikes.back())] += 1.0F;
  }
  return {spikes, map};
}

TEST(Conv2d, MatchesHandComputedExample) {
  // One channel, 3 x 3 input, 2 x 2 kernel [[1, 2], [3, 4]], stride 1, no padding.
  const snn::Tensor weight{{1, 1, 2, 2}, {1, 2, 3, 4}};
  const snn::Conv2d conv(weight, {3, 3, 1}, 1, 0);
  std::vector<float> current(conv.output_shape().size(), 0.0F);
  // A spike in the centre is seen by all four outputs, each through a different weight.
  EXPECT_EQ(conv.add_spikes({4}, current), 4U);
  EXPECT_EQ(current, (std::vector<float>{4, 3, 2, 1}));
}

struct ConvCase {
  std::string name;
  int height, width, in, out, kernel, stride, padding;
};

class ConvEquivalence : public testing::TestWithParam<ConvCase> {};

TEST_P(ConvEquivalence, EventDrivenEqualsDense) {
  const ConvCase c = GetParam();
  std::mt19937 rng(7);
  const auto size = [](int v) { return static_cast<std::size_t>(v); };
  const snn::MapShape input{c.height, c.width, c.in};
  const snn::Tensor weight =
      random_tensor({size(c.out), size(c.in), size(c.kernel), size(c.kernel)}, rng);
  const snn::Conv2d conv(weight, input, c.stride, c.padding);

  const auto [spikes, map] = random_spikes(input.size(), 300, rng);
  std::vector<float> by_events(conv.output_shape().size(), 0.0F);
  std::vector<float> by_dense(conv.output_shape().size(), 0.0F);
  conv.add_spikes(spikes, by_events);
  conv.add_dense(map, by_dense);
  for (std::size_t i = 0; i < by_dense.size(); ++i) {
    ASSERT_NEAR(by_events[i], by_dense[i], 1e-4F) << "output " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, ConvEquivalence,
                         testing::Values(ConvCase{"TrackerConv1", 60, 80, 2, 16, 5, 2, 2},
                                         ConvCase{"TrackerConv2", 30, 40, 16, 32, 3, 2, 1},
                                         ConvCase{"TrackerConv3", 15, 20, 32, 64, 3, 2, 1},
                                         ConvCase{"NoPadding", 9, 7, 3, 5, 3, 1, 0},
                                         ConvCase{"EvenKernel", 9, 7, 3, 5, 4, 3, 1},
                                         ConvCase{"StrideSkipsInputs", 8, 8, 2, 3, 2, 3, 0}),
                         [](const auto& test) { return test.param.name; });

TEST(Conv2d, RejectsWeightsThatDoNotFit) {
  std::mt19937 rng(1);
  EXPECT_THROW(snn::Conv2d(random_tensor({4, 3, 3, 3}, rng), {8, 8, 2}, 1, 1), std::runtime_error);
}

TEST(Linear, EventDrivenEqualsDense) {
  std::mt19937 rng(3);
  const snn::MapShape input{8, 10, 16};
  const snn::Linear linear(random_tensor({32, input.size()}, rng), input);
  const auto [spikes, map] = random_spikes(input.size(), 200, rng);
  std::vector<float> by_events(32, 0.0F);
  std::vector<float> by_dense(32, 0.0F);
  EXPECT_EQ(linear.add_spikes(spikes, by_events), 200U * 32U);
  linear.add_dense(map, by_dense);
  for (std::size_t i = 0; i < 32; ++i) {
    ASSERT_NEAR(by_events[i], by_dense[i], 1e-4F);
  }
}

TEST(Linear, ReadsPyTorchInputOrder) {
  // Input map of 1 x 2 positions and 2 channels. PyTorch flattens it channel by channel, so its
  // weights [10, 20, 30, 40] belong to (c0, x0), (c0, x1), (c1, x0), (c1, x1).
  const snn::Linear linear({{1, 4}, {10, 20, 30, 40}}, {1, 2, 2});
  std::vector<float> current(1, 0.0F);
  linear.add_spikes({1}, current);  // channel last: index 1 is (x0, c1)
  EXPECT_FLOAT_EQ(current[0], 30.0F);
}

TEST(LifLayer, LeaksSpikesAndResets) {
  snn::LifLayer lif({1, 1, 1}, {{1}, {0.0F}}, 0.5F, 1.0F);
  std::vector<float> current(1);
  snn::Spikes spikes;

  current[0] = 0.8F;
  lif.step(current, spikes);  // 0.8: below the threshold
  EXPECT_TRUE(spikes.empty());
  EXPECT_FLOAT_EQ(current[0], 0.0F);  // ready for the next step

  current[0] = 0.8F;
  lif.step(current, spikes);  // 0.5 * 0.8 + 0.8 = 1.2: spike
  EXPECT_EQ(spikes, snn::Spikes{0});
  EXPECT_FLOAT_EQ(lif.membrane()[0], 1.2F);

  lif.step(current, spikes);  // 0.5 * 1.2 - 1 = -0.4: the reset comes one step after the spike
  EXPECT_TRUE(spikes.empty());
  EXPECT_FLOAT_EQ(lif.membrane()[0], -0.4F);
}

TEST(LifLayer, KeepsSmallInputsWhenThePotentialIsLarge) {
  // Without a leak (beta = 1) a potential can reach thousands. Near 6000, float values are 0.0005
  // apart: adding 0.0002 twice changes nothing, adding 0.0004 once does.
  snn::LifLayer lif({1, 1, 1}, {{1}, {0.0002F}}, 1.0F, 1.0F);
  std::vector<float> current{-6000.0F};
  snn::Spikes spikes;
  lif.step(current, spikes);
  for (int i = 0; i < 1000; ++i) {
    current[0] = 0.0002F;
    lif.step(current, spikes);
  }
  EXPECT_NEAR(lif.membrane()[0], -5999.6F, 0.15F);
}

TEST(LifLayer, AddsTheBiasOfEachChannel) {
  snn::LifLayer lif({1, 2, 2}, {{2}, {0.25F, 2.0F}}, 0.9F, 1.0F);
  std::vector<float> current(4, 0.0F);
  snn::Spikes spikes;
  lif.step(current, spikes);
  EXPECT_EQ(spikes, (snn::Spikes{1, 3}));  // channel 1 at both positions
  lif.reset();
  EXPECT_FLOAT_EQ(lif.membrane()[1], 0.0F);
}

}  // namespace
