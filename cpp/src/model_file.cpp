#include "snn/model_file.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace snn {
namespace {

// Upper limits that no real model reaches. They stop a corrupt header from asking for
// gigabytes of memory.
constexpr std::uint32_t kMaxTensors = 1024;
constexpr std::uint32_t kMaxNameLength = 256;
constexpr std::uint32_t kMaxDims = 8;
constexpr std::size_t kMaxElements = std::size_t{1} << 28;

void read_bytes(std::istream& in, void* target, std::size_t size) {
  in.read(static_cast<char*>(target), static_cast<std::streamsize>(size));
  if (in.gcount() != static_cast<std::streamsize>(size)) {
    throw std::runtime_error("model file ends too early");
  }
}

std::uint32_t read_u32(std::istream& in) {
  std::uint32_t value = 0;
  read_bytes(in, &value, sizeof(value));
  return value;
}

std::uint32_t read_limited(std::istream& in, std::uint32_t limit, const char* what) {
  const std::uint32_t value = read_u32(in);
  if (value > limit) {
    throw std::runtime_error(std::string("model file has an implausible ") + what);
  }
  return value;
}

}  // namespace

ModelFile ModelFile::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open model file: " + path);
  }
  return parse(in);
}

ModelFile ModelFile::parse(std::istream& in) {
  char magic[4] = {};
  read_bytes(in, magic, sizeof(magic));
  if (std::string(magic, sizeof(magic)) != "SNNW") {
    throw std::runtime_error("not a .snnw model file");
  }
  if (read_u32(in) != 1) {
    throw std::runtime_error("unsupported model file version");
  }

  ModelFile model;
  const std::uint32_t count = read_limited(in, kMaxTensors, "number of tensors");
  for (std::uint32_t i = 0; i < count; ++i) {
    std::string name(read_limited(in, kMaxNameLength, "name length"), '\0');
    read_bytes(in, name.data(), name.size());

    Tensor tensor;
    std::size_t elements = 1;
    const std::uint32_t dims = read_limited(in, kMaxDims, "number of dimensions");
    for (std::uint32_t d = 0; d < dims; ++d) {
      const std::size_t extent = read_u32(in);
      if (extent == 0 || extent > kMaxElements / elements) {
        throw std::runtime_error("model file has an implausible tensor size");
      }
      tensor.shape.push_back(extent);
      elements *= extent;
    }
    tensor.data.resize(elements);
    read_bytes(in, tensor.data.data(), elements * sizeof(float));
    model.tensors_[name] = std::move(tensor);
  }
  return model;
}

const Tensor& ModelFile::get(const std::string& name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("model file has no tensor called " + name);
  }
  return it->second;
}

const Tensor& ModelFile::get(const std::string& name, const std::vector<std::size_t>& shape) const {
  const Tensor& tensor = get(name);
  if (tensor.shape != shape) {
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  }
  return tensor;
}

float ModelFile::scalar(const std::string& name) const {
  const Tensor& tensor = get(name);
  if (tensor.data.size() != 1) {
    throw std::runtime_error("tensor " + name + " is not a single number");
  }
  return tensor.data[0];
}

}  // namespace snn
