#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>

#include "snn/model_file.hpp"

namespace {

void put_u32(std::string& out, std::uint32_t value) {
  out.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

/// A valid file with one 2 x 3 tensor called "w" holding 0, 1, ..., 5.
std::string valid_file() {
  std::string out = "SNNW";
  put_u32(out, 1);  // version
  put_u32(out, 1);  // number of tensors
  put_u32(out, 1);  // name length
  out += "w";
  put_u32(out, 2);  // dimensions
  put_u32(out, 2);
  put_u32(out, 3);
  for (int i = 0; i < 6; ++i) {
    const auto value = static_cast<float>(i);
    out.append(reinterpret_cast<const char*>(&value), sizeof(value));
  }
  return out;
}

snn::ModelFile parse(const std::string& bytes) {
  std::istringstream in(bytes);
  return snn::ModelFile::parse(in);
}

TEST(ModelFile, ReadsNamedTensors) {
  const snn::ModelFile model = parse(valid_file());
  const snn::Tensor& w = model.get("w", {2, 3});
  EXPECT_FLOAT_EQ(w.data[5], 5.0F);
}

TEST(ModelFile, RejectsMissingTensorsAndWrongShapes) {
  const snn::ModelFile model = parse(valid_file());
  EXPECT_THROW(model.get("other"), std::runtime_error);
  EXPECT_THROW(model.get("w", {3, 2}), std::runtime_error);
  EXPECT_THROW(model.scalar("w"), std::runtime_error);
}

TEST(ModelFile, RejectsEveryTruncatedFile) {
  const std::string whole = valid_file();
  for (std::size_t size = 0; size < whole.size(); ++size) {
    EXPECT_THROW(parse(whole.substr(0, size)), std::runtime_error) << "size " << size;
  }
}

TEST(ModelFile, RejectsWrongMagicAndVersion) {
  std::string bytes = valid_file();
  bytes[0] = 'X';
  EXPECT_THROW(parse(bytes), std::runtime_error);
  bytes = valid_file();
  bytes[4] = 2;
  EXPECT_THROW(parse(bytes), std::runtime_error);
}

TEST(ModelFile, RejectsImplausibleSizesBeforeAllocating) {
  std::string bytes = "SNNW";
  put_u32(bytes, 1);
  put_u32(bytes, 1);
  put_u32(bytes, 1);
  bytes += "w";
  put_u32(bytes, 2);
  put_u32(bytes, 0xFFFFFFFF);
  put_u32(bytes, 0xFFFFFFFF);
  EXPECT_THROW(parse(bytes), std::runtime_error);
}

TEST(ModelFile, ReportsMissingFile) {
  EXPECT_THROW(snn::ModelFile::load("does/not/exist.snnw"), std::runtime_error);
}

}  // namespace
