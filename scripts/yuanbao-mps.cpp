// Little-endian frames. A zero row count replaces the query prefix. Other
// frames contain right-padded row lengths followed by only the valid token IDs.
#include <torch/script.h>
#include <ATen/Context.h>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void read_exact(void* data, size_t bytes) {
  if (!std::cin.read(static_cast<char*>(data), bytes))
    throw std::runtime_error("incomplete Yuanbao frame");
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 2 || !at::hasMPS()) throw std::runtime_error("expected a model and Metal GPU");
    c10::InferenceMode inference;
    const torch::Device gpu(torch::kMPS);
    auto model = torch::jit::load(argv[1]);
    model.to(gpu);
    model.eval();
    auto prefill = model.get_method("prefill");
    auto score = model.get_method("score_suffix");
    for (const auto& p : model.parameters()) {
      if (!p.is_mps()) throw std::runtime_error("model parameter outside MPS");
    }
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout.write("MPS2", 4).flush();
    torch::jit::IValue prefix;
    uint32_t prefix_width = 0;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
      uint32_t header[2];
      read_exact(header, sizeof(header));
      const auto rows = header[0], width = header[1];
      if (rows > 32 || !width || width > 512) throw std::runtime_error("invalid batch shape");
      if (!rows) {
        auto ids = torch::empty({1, width}, torch::kInt32);
        read_exact(ids.data_ptr(), width * 4);
        prefix = prefill({ids.to(gpu, torch::kLong)});
        prefix_width = width;
        continue;
      }
      if (!prefix_width || width + prefix_width > 512) throw std::runtime_error("invalid prefix");
      auto lengths = torch::empty({rows}, torch::kInt32);
      read_exact(lengths.data_ptr(), rows * 4);
      auto ids = torch::zeros({rows, width}, torch::kInt32);
      for (uint32_t row = 0; row < rows; ++row) {
        const auto len = lengths.data_ptr<int32_t>()[row];
        if (len <= 0 || static_cast<uint32_t>(len) > width) throw std::runtime_error("invalid row length");
        read_exact(ids.data_ptr<int32_t>() + row * width, len * 4);
      }
      auto logits = score({ids.to(gpu, torch::kLong), lengths.to(gpu, torch::kLong), prefix}).toTensor();
      if (!logits.is_mps() || logits.scalar_type() != torch::kFloat32 ||
          logits.dim() != 2 || logits.size(0) != rows || logits.size(1) != 2)
        throw std::runtime_error("expected MPS float32 [rows, 2] output");
      auto result = logits.cpu().contiguous();
      std::cout.write(reinterpret_cast<const char*>(result.const_data_ptr<float>()), rows * 8).flush();
      if (!std::cout) return 1;
    }
    return std::cin.eof() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "Yuanbao MPS: " << e.what() << '\n';
    return 1;
  }
}
