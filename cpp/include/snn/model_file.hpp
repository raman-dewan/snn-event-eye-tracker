#pragma once

#include <cstddef>
#include <istream>
#include <map>
#include <string>
#include <vector>

namespace snn {

/// A named array of floats, in the same (row-major) order as the PyTorch tensor it came from.
struct Tensor {
  std::vector<std::size_t> shape;
  std::vector<float> data;
};

/// The weights of a trained network, read from a `.snnw` file.
///
/// The file is written by `tools/export_model.py`; the byte layout is described in
/// `docs/DESIGN.md`. Every malformed file ends in an exception, never in a half-loaded model.
class ModelFile {
 public:
  static ModelFile load(const std::string& path);
  static ModelFile parse(std::istream& in);

  /// The tensor called `name`; throws if it is missing.
  const Tensor& get(const std::string& name) const;

  /// Same, and also throws if the shape is not the expected one.
  const Tensor& get(const std::string& name, const std::vector<std::size_t>& shape) const;

  /// A tensor that holds exactly one number.
  float scalar(const std::string& name) const;

 private:
  std::map<std::string, Tensor> tensors_;
};

}  // namespace snn
